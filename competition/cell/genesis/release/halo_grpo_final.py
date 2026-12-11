"""Run one 79-minute H200 job for training and the frozen paired evaluation."""
import argparse
from base64 import b64encode
import gc
from hashlib import sha256 as hash_bytes
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4
from zipfile import ZipFile

from huggingface_hub import CommitOperationAdd, HfApi, get_token, hf_hub_download

from bundle import read_json, sha256
from evaluate import native_generate, write
from halo_grpo_panel import extractor_sha256
from halo_grpo_train import PROFILE, TrainingBudgetExhausted, build_training_plan, train
from policy import HALO_LOW_GENERATION, HALO_LOW_SEEDS, NATIVE_BASE, checkpoint, digest

HERE = Path(__file__).resolve().parent
CELL = "Cell-Genesis-35B-Hereditary"
CANDIDATE = "halo-grpo"
TIMEOUT = 79
TRAIN_SECONDS = 24 * 60
STARTUP_MARGIN = 45
ATTESTATION = "CELL_FINAL_GRPO_RECORD "
ATTEMPT = "CELL_FINAL_GRPO_ATTEMPT "
CHECKPOINT = "CELL_FINAL_GRPO_CHECKPOINT "


def build_plan(bundle, data, panel):
    evaluation = read_json(panel / "panel.json")
    qualification = read_json(panel / "qualification.json")
    dry_run = read_json(panel / "cpu-dry-run-scores.json")
    if (qualification["panel_digest"] != digest(evaluation)
            or sha256(panel / "fixtures.zip") != evaluation["fixture_sha256"]
            or extractor_sha256() != evaluation["extractor_sha256"]
            or dry_run["scored"] != 36 or dry_run["passed"] != {"base": 0, "cell": 18}):
        raise ValueError("The independent Daytona panel did not pass its frozen CPU controls")
    if len(evaluation["tasks"]) != len({r["id"] for r in evaluation["tasks"]}) or len(evaluation["tasks"]) != 6:
        raise ValueError("The evaluation requires exactly six independent repairs")
    lineage = read_json(bundle / "lineage.json")
    _, parent = checkpoint(bundle, CELL, PROFILE)
    _, base = checkpoint(bundle, NATIVE_BASE, "base")
    return dict(format=1, panel=evaluation, training=build_training_plan(data),
                qualification_sha256=sha256(panel / "qualification.json"), cpu_dry_run_sha256=sha256(panel / "cpu-dry-run-scores.json"),
                repo=lineage["artifacts"]["experts-psd"]["repo"], parent_checkpoint=parent, base_checkpoint=base,
                policy=HALO_LOW_GENERATION, seeds=list(HALO_LOW_SEEDS), timeout_minutes=TIMEOUT, training_seconds=TRAIN_SECONDS)


def upload_json(api, repo, path, data):
    payload = json.dumps(data, ensure_ascii=True, sort_keys=True).encode()
    commit = api.upload_file(path_or_fileobj=payload, path_in_repo=path, repo_id=repo, repo_type="dataset",
                             commit_message="Record Cell Halo GRPO evidence")
    return dict(path=path, sha256=hash_bytes(payload).hexdigest(), revision=commit.oid)


def publish_candidate(root, api, plan, measurement, delta):
    lineage = read_json(root / "lineage.json")
    manifest = read_json(root / "models" / CELL / "manifest.json")
    parent_profile = manifest["profiles"][PROFILE]
    old = parent_profile["experts"]
    artifacts = lineage["artifacts"]
    weights = {k: artifacts[k]["sha256"] for k in parent_profile["active_artifacts"] if k != old}
    weights["experts-halo-grpo"] = measurement["delta_sha256"]
    delta_path = plan["prefix"] + "/halo-grpo-delta.safetensors"
    identity = digest(dict(base=plan["base_checkpoint"], weights=weights))
    candidate = dict(model=CELL, profile=CANDIDATE, checkpoint=identity, base=lineage["base"], weights=weights,
                     delta=dict(path=delta_path, sha256=measurement["delta_sha256"], bytes=delta.stat().st_size),
                     parent_checkpoint=plan["parent_checkpoint"], training=measurement,
                     plan_digest=plan["sealed_digest"])
    payload = json.dumps(candidate, ensure_ascii=True, sort_keys=True).encode()
    path = plan["prefix"] + "/candidate.json"
    commit = api.create_commit(repo_id=plan["repo"], repo_type="dataset", commit_message="Freeze Cell Halo GRPO weights",
        operations=[CommitOperationAdd(path_in_repo=delta_path, path_or_fileobj=delta),
                    CommitOperationAdd(path_in_repo=path, path_or_fileobj=payload)])
    artifact = dict(path=path, delta_path=delta_path, sha256=hash_bytes(payload).hexdigest(), revision=commit.oid,
                    identity=identity)
    print(CHECKPOINT + json.dumps(artifact), flush=True)
    return artifact


def generate(api, plan, model, name, profile, ident):
    model.model.config.use_cache = True
    model.model.generation_config.use_cache = True
    cap, = plan["policy"]["budgets"]
    records = []
    for seed in plan["seeds"]:
        for row in plan["panel"]["tasks"]:
            started = time.monotonic()
            task = row["id"]
            actual_seed = seed + int(task[:6], 16)
            raw, thinking, receipt = native_generate(model, row["prompt"], cap, actual_seed, generation=plan["policy"])
            receipt.update(seconds=round(time.monotonic() - started, 3), effort="low")
            response = dict(id=task, model=name, profile=profile, checkpoint=ident, root_seed=seed,
                            raw_response=raw, reasoning=thinking, stopped=receipt["finish"] == "stop",
                            policy_sha256=digest(plan["policy"]),
                            prompt_sha256=hash_bytes(row["prompt"].encode()).hexdigest(), receipt=[receipt])
            path = f'{plan["prefix"]}/attempts/{name}/{seed}/{task}.json'
            record = upload_json(api, plan["repo"], path, response)
            print(ATTEMPT + json.dumps(dict(model=name, task=task, root_seed=seed, **record, **receipt)), flush=True)
            records.append(record)
    return records


def gpu_worker(root):
    import torch
    from cell_genesis import load

    started = float(os.environ["CELL_FINAL_GPU_STARTED"])
    training_seconds = int(os.environ.get("CELL_FINAL_TRAIN_SECONDS", TRAIN_SECONDS))
    if not 0 < training_seconds <= TRAIN_SECONDS:
        raise ValueError("The requested training cutoff exceeds the sealed plan")
    deadline = started + training_seconds - STARTUP_MARGIN
    plan = read_json(root / "halo-grpo-final-plan.json")
    staged_keys = {"prefix", "input_file", "input_revision", "sealed_digest"}
    sealed = {k: v for k, v in plan.items() if k not in staged_keys}
    if (digest(sealed) != plan["sealed_digest"] or plan["timeout_minutes"] != TIMEOUT
            or plan["training_seconds"] != TRAIN_SECONDS or plan["policy"] != HALO_LOW_GENERATION
            or plan["seeds"] != list(HALO_LOW_SEEDS) or plan["panel"]["extractor_sha256"] != extractor_sha256()):
        raise ValueError("The sealed experiment changed after CPU qualification")
    token = os.environ.pop("CELL_FINAL_GRPO_TOKEN")
    api = HfApi(token=token)
    if not api.dataset_info(plan["repo"]).private:
        raise ValueError("Private evidence storage is required")
    corpus = Path(hf_hub_download(plan["repo"], plan["input_file"], repo_type="dataset",
                                  revision=plan["input_revision"], token=token))
    try:
        cell, delta, measurement = train(root, corpus, plan["training"], deadline)
    except TrainingBudgetExhausted as error:
        print(ATTESTATION + json.dumps(dict(status="training_budget_exhausted", explanation=str(error),
              plan_digest=plan["sealed_digest"], elapsed=time.monotonic() - started)), flush=True)
        return
    if measurement["parent_checkpoint"] != plan["parent_checkpoint"] or sha256(delta) != measurement["delta_sha256"]:
        raise RuntimeError("The verified checkpoint differs from the sealed parent or measured delta")
    candidate = publish_candidate(root, api, plan, measurement, delta)
    train_seconds = time.monotonic() - started
    if train_seconds > training_seconds:
        raise RuntimeError(f"Training and checkpoint validation exceeded its reserved time: {train_seconds:.3f}s")
    records = generate(api, plan, cell, CELL, CANDIDATE, candidate["identity"])
    del cell
    gc.collect()
    torch.cuda.empty_cache()
    if checkpoint(root, NATIVE_BASE, "base")[1] != plan["base_checkpoint"]:
        raise RuntimeError("Base revision differs from the sealed Qwen4 revision")
    qwen = load(root, NATIVE_BASE, "base", offline=True)
    if qwen.profile != "base" or any(x is not None for x in (qwen.adapter, qwen.families, qwen.decoder)):
        raise RuntimeError("Qwen4 did not load as a pristine ancestor")
    records.extend(generate(api, plan, qwen, NATIVE_BASE, "base", plan["base_checkpoint"]))
    final = dict(status="complete", plan_digest=plan["sealed_digest"], candidate=candidate, attempts=records,
                 train_seconds=train_seconds, elapsed=time.monotonic() - started)
    if len(records) != 36 or len({r["path"] for r in records}) != 36:
        raise RuntimeError("Unexpected trajectory inventory")
    final_record = upload_json(api, plan["repo"], plan["prefix"] + "/complete.json", final)
    print(ATTESTATION + json.dumps(dict(status="complete", manifest=final_record)), flush=True)


def launcher(bundle, data, panel, plan_path, out, *, prior=None):
    from qualify_h100 import IMAGE, SCRIPT, archive
    from qualify_h200_hf import ENTRYPOINT, FLAVOR, PRICE, monitor

    token = get_token()
    if not token:
        raise RuntimeError("Private Hugging Face job requires authentication")
    api = HfApi(token=token)
    freeze = read_json(plan_path)
    if build_plan(bundle, data, panel) != freeze:
        raise ValueError("Frozen training or evaluation plan no longer matches the current artifacts")
    h200 = next(h for h in api.list_jobs_hardware() if h.name == FLAVOR)
    if h200.unit_label != "minute" or not 0 < h200.unit_cost_usd * 60 <= PRICE or not api.dataset_info(freeze["repo"]).private:
        raise ValueError("The H200 price or artifact visibility differs from the approved setup")
    minutes, training_seconds = TIMEOUT, TRAIN_SECONDS
    previous_cost = 0.
    if prior is not None:
        earlier = read_json(prior / "hf-receipt.json")
        state = api.inspect_job(job_id=earlier["job_id"])
        if (state.status.stage != "ERROR" or earlier["plan_digest"] != digest(freeze)
                or not state.started_at or not state.finished_at):
            raise ValueError("The original pre-training startup failure has no verified receipt")
        elapsed = (state.finished_at - state.started_at).total_seconds()
        log = (prior / "probe.log").read_text(encoding="utf8")
        if not 0 < elapsed <= 60 or "ModuleNotFoundError: No module named 'qualify_h100'" not in log:
            raise ValueError("Recovery applies only to the known pre-training packaging failure")
        minutes, training_seconds = TIMEOUT - 1, TRAIN_SECONDS - 60
        previous_cost = elapsed * PRICE / 3600
        IMAGE = earlier["image"]
    out.mkdir(parents=True, exist_ok=False)
    prefix = f"halo-grpo-final/{digest(freeze)[:12]}-{uuid4().hex[:6]}"
    input_file = prefix + "/ramda.zip"
    inputs = api.upload_file(path_or_fileobj=data, path_in_repo=input_file, repo_id=freeze["repo"], repo_type="dataset",
                             commit_message="Stage frozen private Halo Offline GRPO groups")
    plan = dict(freeze, prefix=prefix, input_file=input_file, input_revision=inputs.oid, sealed_digest=digest(freeze))
    shell, _, _ = SCRIPT.rpartition("unset HF_TOKEN")
    shell += 'export CELL_FINAL_GRPO_TOKEN="$HF_TOKEN"\nunset HF_TOKEN\nexec python -u runtime/halo_grpo_final.py worker\n'
    extras = {"halo-grpo-final-plan.json": json.dumps(plan)}
    for file in ("halo_grpo_final.py", "halo_grpo_probe.py", "halo_grpo_train.py", "halo_grpo_panel.py", "halo_sft_smoke.py",
                 "evaluate.py", "policy.py", "span_extract.py"):
        copied = bundle / "runtime" / file
        current = HERE / file
        if not copied.exists():
            extras["runtime/" + file] = current.read_bytes()
        elif copied.read_text(encoding="utf8") != current.read_text(encoding="utf8"):
            raise ValueError(f"Bundled runtime differs from the qualified worker for {file}")
    packed = archive(bundle, extra_files=extras, run_script=shell)
    # Check the actual packed worker with the project checkout absent from the import path.
    with TemporaryDirectory() as scratch, ZipFile(BytesIO(packed)) as package:
        names = package.namelist()
        if len(names) != len(set(names)):
            raise ValueError("The job archive contains duplicate paths")
        package.extractall(scratch)
        subprocess.run([sys.executable, "-P", "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); import halo_grpo_final",
            str(Path(scratch) / "runtime")], cwd=scratch, check=True)
    write(out / "private/plan.json", plan)
    receipt = dict(repo=plan["repo"], prefix=plan["prefix"], archive_sha256=hash_bytes(packed).hexdigest(),
                   plan_digest=plan["sealed_digest"], timeout_minutes=minutes, image=IMAGE,
                   training_seconds=training_seconds, prior_gpu_cost_usd=previous_cost,
                   maximum_gpu_usd=minutes * PRICE / 60 + previous_cost,
                   attempts=1, price_usd_per_hour=PRICE)
    write(out / "hf-receipt.json", receipt)
    entry = ENTRYPOINT.replace("import os, subprocess, sys", "import os, subprocess, sys, time\n"
        'os.environ["CELL_FINAL_GPU_STARTED"] = str(time.monotonic())\n'
        'if __import__("shutil").disk_usage("/tmp").free < 105 * 1024**3:\n'
        '    raise RuntimeError("Insufficient scratch space for Qwen4")')
    job = api.run_job(image=IMAGE, command=["python", "-u", "-c", entry, b64encode(packed).decode("ascii")],
        flavor=FLAVOR, timeout=f"{minutes}m", attempts=1, scheduling_timeout="3m", name="cell-genesis-halo-grpo-final",
        env={"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
             "CELL_FINAL_TRAIN_SECONDS": str(training_seconds),
             "CELL_STAGE_PROFILES": json.dumps({CELL: PROFILE})},
        labels={"cell-phase": "halo-grpo-final"}, secrets={"HF_TOKEN": token})
    receipt.update(job_id=job.id, url=job.url)
    write(out / "hf-receipt.json", receipt)
    print(job.url, flush=True)
    monitor(api, out, receipt, ATTESTATION)


def collect(out):
    plan = read_json(out / "private/plan.json")
    receipt = read_json(out / "hf-receipt.json")
    token = get_token()
    api = HfApi(token=token)
    if not api.dataset_info(plan["repo"]).private or receipt["plan_digest"] != plan["sealed_digest"]:
        raise RuntimeError("Result scope or storage visibility changed")
    def fetch(spec, file=None):
        path = Path(hf_hub_download(plan["repo"], file or spec["path"], revision=spec["revision"],
                                    repo_type="dataset", token=token))
        if file is None and sha256(path) != spec["sha256"]:
            raise ValueError(f'Artifact hash mismatch for {spec["path"]}')
        return path

    result_file = out / "result.json"
    result = read_json(result_file) if result_file.exists() else {}
    if result.get("status") == "complete":
        final = read_json(fetch(result["manifest"]))
    else:
        log = (out / "probe.log").read_text(encoding="utf8").splitlines()
        attempts = [json.loads(line.removeprefix(ATTEMPT)) for line in log if line.startswith(ATTEMPT)]
        checkpoints = [json.loads(line.removeprefix(CHECKPOINT)) for line in log if line.startswith(CHECKPOINT)]
        if len(attempts) != 36 or len(checkpoints) != 1:
            raise RuntimeError(f"Complete benchmark unavailable. Preserved generation receipts: {len(attempts)}/36.")
        final = dict(plan_digest=plan["sealed_digest"], candidate=checkpoints[0], attempts=attempts)
    if final["plan_digest"] != plan["sealed_digest"]:
        raise ValueError("Remote result does not match the frozen plan")
    candidate = read_json(fetch(final["candidate"]))
    delta = fetch(final["candidate"], candidate["delta"]["path"])
    if sha256(delta) != candidate["delta"]["sha256"] or candidate["checkpoint"] != final["candidate"]["identity"]:
        raise ValueError("The privately stored checkpoint did not pass SHA-256 verification")
    shutil.copyfile(delta, out / "private/halo-grpo-delta.safetensors")
    write(out / "candidate.json", dict(candidate, private_repo=plan["repo"], private_revision=final["candidate"]["revision"]))
    profiles = {CELL: (CANDIDATE, candidate["checkpoint"]), NATIVE_BASE: ("base", plan["base_checkpoint"])}
    tasks = {r["id"]: r["prompt"] for r in plan["panel"]["tasks"]}
    inventory = {(m, s, task) for m in profiles for s in HALO_LOW_SEEDS for task in tasks}
    accepted = []
    for spec in final["attempts"]:
        a = read_json(fetch(spec))
        task, name, seed = a["id"], a["model"], a["root_seed"]
        inventory.remove((name, seed, task))
        generation, = a["receipt"]
        expected_path = f'{plan["prefix"]}/attempts/{name}/{seed}/{task}.json'
        if (spec["path"] != expected_path or (a["profile"], a["checkpoint"]) != profiles[name]
                or generation["seed"] != seed + int(task[:6], 16) or generation["effort"] != "low"
                or generation["cap"] != 3072 or not 0 <= generation["tokens"] <= 3072
                or a["stopped"] != (generation["finish"] == "stop")
                or generation["finish"] not in ("stop", "length", "missing_reasoning_close")
                or a["policy_sha256"] != digest(HALO_LOW_GENERATION)
                or a["prompt_sha256"] != hash_bytes(tasks[task].encode()).hexdigest()):
            raise ValueError(f"Trajectory does not match the frozen plan for {expected_path}")
        accepted.append(a)
    if inventory or len(accepted) != 36:
        raise ValueError("Missing trajectories in the result inventory")
    write(out / "private/generations.json", accepted)
    print("Verified private checkpoint and all 36 generation receipts.", flush=True)


def materialize(bundle, out, destination):
    from bundle import verify

    candidate = read_json(out / "candidate.json")
    delta = out / "private/halo-grpo-delta.safetensors"
    lineage = read_json(bundle / "lineage.json")
    if (candidate["parent_checkpoint"] != checkpoint(bundle, CELL, PROFILE)[1]
            or candidate["base"] != lineage["base"] or sha256(delta) != candidate["delta"]["sha256"]
            or candidate["delta"]["bytes"] != delta.stat().st_size):
        raise ValueError("The candidate delta and verified parent bundle do not match")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        staged = Path(scratch) / "bundle"
        shutil.copytree(bundle, staged)
        key = "experts-halo-grpo"
        file = "weights/" + key + ".safetensors"
        shutil.copyfile(delta, staged / file)
        parent_experts = lineage["artifacts"]["experts-psd"]
        lineage["artifacts"][key] = dict(candidate["delta"], file=file, values=parent_experts["values"],
            state_prefix=parent_experts["state_prefix"], repo=candidate["private_repo"],
            revision=candidate["private_revision"])
        lineage["growth_edges"][key] = "experts-psd"
        write(staged / "lineage.json", lineage)
        lineage_hash = sha256(staged / "lineage.json")
        for name in lineage["models"]:
            path = staged / "models" / name / "manifest.json"
            model = read_json(path)
            if name == CELL:
                profile = dict(model["profiles"][PROFILE])
                profile["active_artifacts"] = [key if k == profile["experts"] else k for k in profile["active_artifacts"]]
                profile["experts"] = key
                model["profiles"][CANDIDATE] = profile
            model["lineage_sha256"] = lineage_hash
            write(path, model)
        if checkpoint(staged, CELL, CANDIDATE)[1] != candidate["checkpoint"]:
            raise RuntimeError("The loader computed a different Cell Halo GRPO identity")
        verify(staged)
        write(staged / "halo-grpo-candidate.json", candidate)
        staged.rename(destination)
    print(f"Verified private Cell Halo GRPO bundle at {destination}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "launch", "monitor", "collect", "materialize", "worker"))
    p.add_argument("paths", nargs="*", type=Path)
    p.add_argument("--recover-bootstrap", type=Path)
    a = p.parse_intermixed_args()
    if a.action == "worker":
        gpu_worker(Path("/tmp/cell-cg01"))
    elif a.action == "freeze":
        bundle, data, panel, target = a.paths
        if target.exists():
            raise ValueError("A frozen experiment is immutable")
        write(target, build_plan(bundle, data, panel))
    elif a.action == "launch":
        launcher(*a.paths, prior=a.recover_bootstrap)
    elif a.action == "monitor":
        from qualify_h200_hf import monitor

        out, = a.paths
        monitor(HfApi(), out, read_json(out / "hf-receipt.json"), ATTESTATION)
    elif a.action == "collect":
        collect(*a.paths)
    else:
        materialize(*a.paths)


if __name__ == "__main__":
    main()
