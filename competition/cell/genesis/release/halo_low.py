"""Run and score the two-model, three-seed Halo comparison on one H200."""

import argparse
from base64 import b64encode
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4

from bundle import read_json
from evaluate import count_scores, extract, native_generate, panel, validate_attempts, write
from policy import HALO_LOW_GENERATION, HALO_LOW_SEEDS, NATIVE_BASE, checkpoint, digest
from span_extract import extract_span


HERE = Path(__file__).resolve().parent
CANDIDATE = "Cell-Genesis-35B-Hereditary"
PROFILE = "halo-sft"
TIMEOUT_MINUTES = 220
MARKER = "HALO_LOW_ATTEMPT "


def extractor_sha256():
    # Text mode gives the same digest in Windows and Linux checkouts.
    return sha256((HERE / "span_extract.py").read_text(encoding="utf8").encode()).hexdigest()


def make_plan(root, prefix, reserve=False):
    _, rows = panel(root, reserve)
    training = read_json(root / "halo-repair-sft-results.json")
    models = {}
    for model, profile in ((NATIVE_BASE, "base"), (CANDIDATE, PROFILE)):
        profile, identity = checkpoint(root, model, profile)
        models[model] = dict(profile=profile, checkpoint=identity)
    if models[CANDIDATE]["checkpoint"] != training["candidate"]["fingerprint"]:
        raise ValueError("The candidate does not match the verified Halo training receipt")
    plan = dict(
        prefix=prefix, repo=training["measurement"]["private_repo"], models=models,
        seeds=list(HALO_LOW_SEEDS), policy=HALO_LOW_GENERATION, policy_sha256=digest(HALO_LOW_GENERATION),
        tasks=[{key: row[key] for key in ("id", "prompt")} for row in rows],
        panel="reserve" if reserve else "primary",
        extractor_sha256=extractor_sha256() if reserve else None,
    )
    if reserve:
        dataset = root / "dataset"
        plan["judge_data_sha256"] = {
            name: sha256((dataset / name).read_bytes()).hexdigest()
            for name in ("evaluation/simple_statistics_candidates.json", "reproduction-repositories.json",
                         "provenance/genesis_seal.json")
        }
    return plan


def plan_receipt(plan):
    receipt = {k: v for k, v in plan.items() if k not in ("prefix", "tasks")}
    receipt["tasks"] = [dict(id=r["id"], prompt_sha256=sha256(r["prompt"].encode()).hexdigest()) for r in plan["tasks"]]
    return receipt


def gpu_worker(root):
    import torch
    from huggingface_hub import HfApi
    from cell_genesis import load

    plan = read_json(root / "halo-low-plan.json")
    if plan["policy"] != HALO_LOW_GENERATION or plan["seeds"] != list(HALO_LOW_SEEDS):
        raise ValueError("The Low run does not match the frozen generation plan")
    if plan["panel"] == "reserve" and plan["extractor_sha256"] != extractor_sha256():
        raise ValueError("The worker does not match the frozen extractor")
    api = HfApi(token=os.environ.pop("CELL_LOW_TOKEN"))
    if not api.dataset_info(plan["repo"]).private:
        raise RuntimeError("Low trajectories require the private project dataset")
    seen = {f.rfilename for f in api.dataset_info(plan["repo"]).siblings
            if f.rfilename.startswith(plan["prefix"] + "/")}
    cap, = HALO_LOW_GENERATION["budgets"]
    for name, identity in plan["models"].items():
        profile = identity["profile"]
        if checkpoint(root, name, profile) != (profile, identity["checkpoint"]):
            raise ValueError(f"Checkpoint mismatch for {name}")
        pending = [(root_seed, row, f'{plan["prefix"]}/{name}/{root_seed}/{row["id"]}.json')
                   for root_seed in HALO_LOW_SEEDS for row in plan["tasks"]
                   if f'{plan["prefix"]}/{name}/{root_seed}/{row["id"]}.json' not in seen]
        if not pending:
            continue
        print("HALO_LOW_LOAD", name, profile, len(pending), flush=True)
        model = load(root, name, profile, offline=True)
        for root_seed, row, path in pending:
            started = time.monotonic()
            seed = root_seed + int(row["id"][:6], 16)
            raw, thinking, info = native_generate(model, row["prompt"], cap, seed, generation=HALO_LOW_GENERATION)
            info.update(effort="low", seconds=round(time.monotonic() - started, 3))
            stopped = info["finish"] == "stop"
            record = dict(
                id=row["id"], variant=f"{name}-{profile}-seed{root_seed}", stopped=stopped,
                rep=0, source=extract(raw) if stopped else "", reasoning=thinking, receipt=[info],
                model=name, profile=profile, checkpoint=identity["checkpoint"], root_seed=root_seed,
                panel=plan["panel"], policy_sha256=plan["policy_sha256"],
                prompt_sha256=sha256(row["prompt"].encode()).hexdigest(),
            )
            if plan["panel"] == "reserve":
                record["raw_response"] = raw
            payload = json.dumps(record, ensure_ascii=True, sort_keys=True).encode()
            commit = api.upload_file(
                path_or_fileobj=payload, path_in_repo=path, repo_id=plan["repo"], repo_type="dataset",
                commit_message=f"Record Halo Low {profile}, seed {root_seed}, task {row['id'][:8]}",
            )
            event = dict(model=name, root_seed=root_seed, task=row["id"], path=path, revision=commit.oid,
                         sha256=sha256(payload).hexdigest(), **info)
            print(MARKER + json.dumps(event), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_job(root, out, api, token, minutes=TIMEOUT_MINUTES, *, freeze=None):
    from qualify_h100 import IMAGE, SCRIPT, archive
    from qualify_h200_hf import ENTRYPOINT, FLAVOR, PRICE, TERMINAL

    record_file = out / "hf-receipt.json"
    reserve = freeze is not None
    prefix = f"halo-low{'-reserve' if reserve else ''}/{uuid4().hex[:10]}"
    plan = make_plan(root, prefix, reserve)
    planned = plan_receipt(plan)
    if reserve and read_json(freeze) != planned:
        raise ValueError("Reserve launch does not match the frozen evaluation plan")
    if record_file.is_file():
        record = read_json(record_file)
        if not record["runs"] or record["runs"][-1].get("status") not in TERMINAL:
            raise RuntimeError("Collect the previous job before resuming the run")
        if any(record.get(k, "primary" if k == "panel" else None) != v for k, v in planned.items()):
            raise ValueError("Cannot resume with a different evaluation plan")
        expected = len(plan["tasks"]) * len(plan["models"]) * len(plan["seeds"])
        if record.get("downloaded") == expected:
            raise RuntimeError("All planned attempts are already recorded")
        spent = sum(r.get("runtime_seconds", 0) for r in record["runs"])
        if spent + minutes * 60 > TIMEOUT_MINUTES * 60:
            raise ValueError("The resume exceeds the cumulative GPU time budget")
        plan["prefix"] = record["prefix"]
    else:
        out.mkdir(parents=True, exist_ok=False)
        record = dict(prefix=plan["prefix"], runs=[])
    if not api.dataset_info(plan["repo"]).private:
        raise ValueError("The report dataset must stay private")
    shell, _, _ = SCRIPT.rpartition("unset HF_TOKEN")
    shell += 'export CELL_LOW_TOKEN="$HF_TOKEN"\nunset HF_TOKEN\nexec python -u runtime/halo_low.py worker\n'
    files = {
        "runtime/halo_low.py": (HERE / "halo_low.py").read_bytes(),
        "runtime/span_extract.py": (HERE / "span_extract.py").read_bytes(),
        "halo-low-plan.json": json.dumps(plan),
    }
    packed = archive(root, extra_files=files, run_script=shell)
    encoded = b64encode(packed).decode("ascii")
    record.update(planned)
    run = dict(timeout_minutes=minutes, started=datetime.now(timezone.utc).isoformat(),
               hourly_usd=PRICE, archive_sha256=sha256(packed).hexdigest())
    record["runs"].append(run)
    write(record_file, record)
    job = api.run_job(
        image=IMAGE, command=["python", "-u", "-c", ENTRYPOINT, encoded], flavor=FLAVOR,
        timeout=f"{minutes}m", scheduling_timeout="5m", attempts=1,
        env={"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
             "CELL_STAGE_PROFILES": json.dumps({CANDIDATE: PROFILE})},
        secrets={"HF_TOKEN": token}, name="cell-genesis-halo-low",
        labels={"cell-phase": "halo-low", "cell-profile": PROFILE},
    )
    run.update(id=job.id, url=job.url)
    write(record_file, record)
    print(job.url, flush=True)


def collect(out, api, token):
    from huggingface_hub import snapshot_download
    from qualify_h200_hf import PRICE, TERMINAL

    record = read_json(out / "hf-receipt.json")
    run = record["runs"][-1]
    while True:
        job = api.inspect_job(job_id=run["id"])
        if job.status.stage != run.get("status"):
            run["status"] = job.status.stage
            write(out / "hf-receipt.json", record)
            print(job.status.stage, flush=True)
        if run["status"] in TERMINAL:
            break
        time.sleep(25)
    logs = list(api.fetch_job_logs(job_id=job.id))
    (out / f'{job.id}.log').write_text("\n".join(logs) + "\n", encoding="utf8")
    events = [json.loads(line.removeprefix(MARKER)) for line in logs if line.startswith(MARKER)]
    remote = api.dataset_info(record["repo"])
    paths = [x.rfilename for x in remote.siblings if x.rfilename.startswith(record["prefix"] + "/")
             and x.rfilename.endswith(".json")]
    if not remote.private or any(e["path"] not in paths for e in events):
        raise RuntimeError("Private trajectory inventory differs from the generation logs")
    if paths:
        snapshot_download(record["repo"], repo_type="dataset", revision=remote.sha, token=token,
                          allow_patterns=[record["prefix"] + "/**"], local_dir=out / "private")
    for path in paths:
        if not (out / "private" / path).is_file():
            raise RuntimeError(f"Private trajectory download missing: {path}")
    if any(sha256((out / "private" / e["path"]).read_bytes()).hexdigest() != e["sha256"] for e in events):
        raise RuntimeError("Downloaded trajectory digest differs from the generation log")
    run.update(message=job.status.message, finished=job.finished_at.isoformat() if job.finished_at else None)
    if job.started_at and job.finished_at:
        seconds = (job.finished_at - job.started_at).total_seconds()
        run.update(runtime_seconds=seconds, estimated_usd=round(seconds * PRICE / 3600, 4))
    record.update(data_revision=remote.sha, downloaded=len(paths))
    write(out / "hf-receipt.json", record)
    write(out / f'{job.id}-events.json', events)
    print(json.dumps(dict(stage=run["status"], downloaded=len(paths), charged_estimate=run.get("estimated_usd"))), flush=True)


def validated_groups(root, out):
    receipt = read_json(out / "hf-receipt.json")
    reserve = receipt.get("panel") == "reserve"
    config, rows = panel(root, reserve)
    plan = make_plan(root, receipt["prefix"], reserve)
    if any(receipt.get(k, "primary" if k == "panel" else None) != v for k, v in plan_receipt(plan).items()):
        raise ValueError("Collected generations differ from the frozen plan")
    groups = defaultdict(list)
    for file in (out / "private" / receipt["prefix"]).glob("*/*/*.json"):
        row = read_json(file)
        groups[(row["model"], row["root_seed"])].append(row)
    expected = {(name, seed) for name in plan["models"] for seed in HALO_LOW_SEEDS}
    if set(groups) != expected:
        raise ValueError(f"Missing model/seed pairs: {sorted(expected - set(groups))}")
    identities = {}
    for key, attempts in groups.items():
        meta = validate_attempts(root, config, rows, attempts, reserve, generation=HALO_LOW_GENERATION)
        target = plan["models"][key[0]]
        if meta["checkpoint"] != target["checkpoint"] or meta["profile"] != target["profile"]:
            raise ValueError(f"Unexpected evaluation checkpoint for {key}")
        identities[key] = meta
    return rows, groups, identities


def grade(root, generations, out, backend, *, span_extraction=None):
    rows, groups, ids = validated_groups(root, generations)
    receipt = read_json(generations / "hf-receipt.json")
    reserve = receipt.get("panel") == "reserve"
    if span_extraction is None:
        span_extraction = reserve
    if (span_extraction or reserve) and out.resolve() == generations.resolve():
        raise ValueError("Write scores to a separate directory to preserve the original evaluation")
    attempts = sorted((a for values in groups.values() for a in values),
                      key=lambda a: (a["model"], a["root_seed"], a["id"]))
    work = out / "genesis"
    work.mkdir(parents=True, exist_ok=True)
    # Test environments receive only the candidate code and outcome flags.
    payload = [{k: a[k] for k in ("id", "variant", "source", "stopped")} for a in attempts]
    extraction = []
    if span_extraction:
        prompts = {row["id"]: row["prompt"] for row in rows}
        for candidate in payload:
            source = candidate["source"]
            candidate["source"] = extract_span(prompts[candidate["id"]], source)
            extraction.append(dict(id=candidate["id"], variant=candidate["variant"],
                                   before_sha256=sha256(source.encode()).hexdigest(),
                                   after_sha256=sha256(candidate["source"].encode()).hexdigest()))
        write(work / "extraction.json", dict(extractor_sha256=extractor_sha256(),
                                             panel="reserve" if reserve else "primary", attempts=extraction))
    write(work / "halo-low-proposals.json", payload)
    sys.path.append(str(HERE.parent))
    if backend == "daytona":
        from judge import submit
        shutil.copyfile(root / "dataset/evaluation/simple_statistics_candidates.json", work / "test.json")
        submit(out, "test", "halo-low-proposals.json",
               seal_path=root / "dataset/provenance/genesis_seal.json",
               pins_path=root / "dataset/reproduction-repositories.json")
        scores = read_json(work / "halo-low-proposals-scores.json")
    else:
        from local_judge import grade as local_grade
        scores = local_grade(root, rows, payload, docker=True)
    seed_scores = {key: count_scores(rows, group, scores, ids[key]) for key, group in groups.items()}
    passed = {name: {
        seed: {entry["id"]: entry["passed"] for entry in seed_scores[name, seed]["scores"]}
        for seed in HALO_LOW_SEEDS
    } for name in (NATIVE_BASE, CANDIDATE)}
    by_seed = {str(seed): {name: seed_scores[name, seed]["n_pass"] for name in passed}
               for seed in HALO_LOW_SEEDS}
    pairs = [dict(task=row["id"], seed=seed, base=passed[NATIVE_BASE][seed][row["id"]],
                  cell=passed[CANDIDATE][seed][row["id"]]) for row in rows for seed in HALO_LOW_SEEDS]
    result = dict(
        backend=backend, scored=len(attempts), by_seed=by_seed, pairs=pairs,
        passed={name: sum(sum(flags.values()) for flags in seeds.values()) for name, seeds in passed.items()},
        finishes={name: dict(Counter(a["receipt"][-1]["finish"] for a in attempts if a["model"] == name))
                  for name in passed},
        checks={f"{name}/{seed}": r for (name, seed), r in seed_scores.items()},
    )
    if span_extraction:
        result.update(panel="reserve" if reserve else "primary", extractor_sha256=extractor_sha256(),
                      changes=[item for item in extraction if item["before_sha256"] != item["after_sha256"]])
    elif reserve:
        result.update(panel="reserve", extractor_sha256=None)
    write(out / "scores.json", result)
    print(json.dumps({k: result[k] for k in ("scored", "passed", "by_seed", "finishes")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["worker", "launch", "collect", "grade", "freeze"])
    parser.add_argument("bundle", type=Path, nargs="?", default=Path("/tmp/cell-cg01"))
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--minutes", type=int, choices=range(1, TIMEOUT_MINUTES + 1),
                        default=TIMEOUT_MINUTES, metavar=f"1-{TIMEOUT_MINUTES}")
    parser.add_argument("--backend", choices=["daytona", "docker"], default="daytona")
    parser.add_argument("--freeze", type=Path, help="Frozen reserve receipt for launch or resume")
    parser.add_argument("--span-extraction", action=argparse.BooleanOptionalAction,
                        help="Select context extraction or the original parser for scoring")
    parser.add_argument("--scores-out", type=Path, help="Separate output directory for scores using span extraction")
    args = parser.parse_args()
    if args.action == "worker":
        gpu_worker(args.bundle)
        return
    if not args.output:
        parser.error("specify the local output directory")
    if args.action == "freeze":
        if args.output.exists():
            parser.error("freeze receipt already exists")
        write(args.output, plan_receipt(make_plan(args.bundle, "", reserve=True)))
        return
    if args.action == "grade":
        grade(args.bundle, args.output, args.scores_out or args.output, args.backend,
              span_extraction=args.span_extraction)
        return

    from huggingface_hub import HfApi, get_token
    token = get_token()
    if not token:
        raise RuntimeError("Hugging Face authentication is required")
    api = HfApi(token=token)
    if args.action == "launch":
        run_job(args.bundle, args.output, api, token, args.minutes, freeze=args.freeze)
    collect(args.output, api, token)


if __name__ == "__main__":
    main()
