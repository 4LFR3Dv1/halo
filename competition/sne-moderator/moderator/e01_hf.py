"""Runtime entry points for the budgeted Hugging Face Jobs execution of E01."""

import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from moderator.corpus import digest, read_lock
from moderator.e01 import save
from moderator.e01_experiment import (
    EVALUATION, MODEL, RANKS, REVISION, STEPS, TEMPLATE, approved, compare, file_sha, persist_hub, prepare,
)


def announce(event, **details):
    print("SM_E01 " + json.dumps(dict(event=event, at=datetime.now(timezone.utc).isoformat(), **details)),
          flush=True)


def hardware():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"],
        text=True).strip().splitlines()


def prefetch():
    from huggingface_hub import snapshot_download

    start = monotonic()
    snapshot = snapshot_download(MODEL, revision=REVISION, token=False,
                                 allow_patterns=["*.json", "*.jinja", "model*.safetensors"])
    announce("base_download", seconds=monotonic() - start, revision=Path(snapshot).name)


def run_halo(work, runtime):
    start = monotonic()
    observed = []
    log = work / "halo.log"
    command = ["halo", "launch", "sft", str(work / "train.yaml"), "-n", str(RANKS)]
    with log.open("w", encoding="utf-8") as output, subprocess.Popen(
            command, cwd=runtime, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            output.write(line)
            if line.lstrip().startswith("{"):
                try:
                    item = ast.literal_eval(line)
                except (SyntaxError, ValueError):
                    continue
                if isinstance(item, dict):
                    observed.append(dict(seconds=monotonic()-start, values=item))
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    return dict(seconds=monotonic()-start, log_entries=observed, log_sha256=file_sha(log))


def upload_reports(api, repo, remote_path, files):
    from huggingface_hub import CommitOperationAdd

    ops = [CommitOperationAdd(path_in_repo=f"{remote_path}/{file.name}", path_or_fileobj=file)
           for file in files]
    result = api.create_commit(repo, operations=ops, repo_type="model",
                               commit_message="Record SM-E01 execution evidence")
    announce("report_upload", revision=result.oid, path=remote_path,
             files={p.name: file_sha(p) for p in files})


def training(args, source, runtime, work, api):
    release = source / "data/e01/release"
    plan = prepare(release, work, source / "halo/20b-lora-e01.yaml")
    actual = dict(halo_sha256=plan["halo_sha256"], qualified_manifest_sha256=plan["qualified_manifest_sha256"],
                  recipe_sha256=plan["recipe_sha256"], frozen_test_sha256=file_sha(
                      read_lock(source / "data/gibench-v1.lock.json")))
    if actual != args.artifacts:
        raise ValueError("The checked-in input hashes differ from the approved Job input.")
    approved(args.approval, plan, "hub:" + args.repository)
    gpus = hardware()
    if len(gpus) != RANKS or not all("H200" in gpu for gpu in gpus):
        raise ValueError("The E01 recipe requires eight H200 GPUs.")
    prefetch()
    announce("training_start", gpus=gpus, git_revision=args.git_revision, artifacts=actual)
    train = run_halo(work, runtime)
    checkpoint = work / "checkpoints" / f"checkpoint-{STEPS}"
    trainer_state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    announce("training_complete", seconds=train["seconds"], steps=trainer_state["global_step"])
    upload_reports(api, args.repository, "e01/training", [
        work / "prepared.json", work / "train.yaml", work / "halo.log", checkpoint / "trainer_state.json"])
    start = monotonic()
    receipt = persist_hub(checkpoint, work, args.repository, plan)
    announce("checkpoint_verified", seconds=monotonic()-start, revision=receipt["revision"],
             path=receipt["path"], bytes=sum(item["bytes"] for item in receipt["files"].values()))
    run = dict(git_revision=args.git_revision, artifact_hashes=actual, hardware=gpus,
               runtime=dict(python=platform.python_version(), image=plan["halo_image"],
                            template_sha256=file_sha(runtime / TEMPLATE)),
               training=train, state=trainer_state, plan=plan, persistence=receipt,
               persistence_seconds=monotonic()-start)
    save(work / "training.json", run)
    upload_reports(api, args.repository, "e01/training", [
        work / "training.json", work / "persistence.json"])


def evaluation(args, source, runtime, work, api):
    from huggingface_hub import snapshot_download

    checkpoint = Path(snapshot_download(
        args.repository, revision=args.checkpoint_revision, allow_patterns=[args.checkpoint_path + "/**"],
    )) / args.checkpoint_path
    gpus = hardware()
    if len(gpus) != 1 or "H200" not in gpus[0]:
        raise ValueError("Both inference arms must run on the same H200 host.")
    receipt_path = api.hf_hub_download(args.repository, "e01/training/persistence.json",
                                      revision=args.training_revision)
    receipt = json.loads(Path(receipt_path).read_bytes())
    if (receipt["revision"] != args.checkpoint_revision or receipt["path"] != args.checkpoint_path
            or any(not (checkpoint / path).is_file() or file_sha(checkpoint / path) != item["sha256"]
                   for path, item in receipt["files"].items())):
        raise ValueError("The mounted checkpoint differs from its private persistence receipt.")
    announce("checkpoint_readback_verified", revision=args.checkpoint_revision, gpu=gpus)
    prefetch()
    release = source / "data/e01/release"
    lock = source / "data/gibench-v1.lock.json"
    dev = work / "development.json"
    compare(release, lock, checkpoint, runtime, dev, "dev")
    dev_result = json.loads(dev.read_bytes())
    limit = EVALUATION["max_new_tokens"]
    truncated = {name: sum(row["predicted"] == "formato_invalido"
                           and row["usage"]["completion_tokens"] >= limit for row in values["rows"])
                 for name, values in dev_result["results"].items()}
    preliminary = []
    if any(truncated.values()):
        original = work / "development-original-limit.json"
        dev.rename(original)
        preliminary.append(original)
        limit = 2048
        compare(release, lock, checkpoint, runtime, dev, "dev", max_new_tokens=limit)
        dev_result = json.loads(dev.read_bytes())
    invalid = {name: values["metrics"]["invalid_count"] for name, values in dev_result["results"].items()}
    decision = dict(decision="increase both arms to 2048 tokens" if preliminary else "keep planned token limit",
                    rationale="Increase the shared token limit only for observed truncated invalid development outputs.",
                    truncated_invalid_development_at_planned_limit=truncated,
                    invalid_development=invalid, development_sha256=file_sha(dev), eval=dev_result["eval"],
                    test_sha256=file_sha(read_lock(lock)), training_revision=args.training_revision,
                    checkpoint_revision=args.checkpoint_revision, git_revision=args.git_revision)
    save(work / "development-decision.json", decision)
    announce("development_decision", fingerprint=digest(decision), invalid=invalid)
    upload_reports(api, args.repository, "e01/evaluation", [*preliminary, dev, work / "development-decision.json"])
    final = work / "frozen-test.json"
    compare(release, lock, checkpoint, runtime, final, "test", max_new_tokens=limit)
    upload_reports(api, args.repository, "e01/evaluation", [final])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--git-revision", required=True)
    parser.add_argument("--approval", type=Path)
    parser.add_argument("--artifacts", type=json.loads)
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--checkpoint-revision")
    parser.add_argument("--training-revision")
    args = parser.parse_args()
    from huggingface_hub import HfApi

    api = HfApi()
    if api.repo_info(args.repository, repo_type="model").private is not True:
        raise ValueError("The checkpoint and result destination must be private.")
    runtime = Path.cwd()
    if not (runtime / TEMPLATE).is_file() or "HF_TOKEN" not in os.environ:
        raise ValueError("The Job lacks the Halo template or private storage authorization.")
    with TemporaryDirectory(prefix="sm-e01-") as directory:
        work = Path(directory)
        if args.phase == "train":
            training(args, args.source, runtime, work, api)
        else:
            evaluation(args, args.source, runtime, work, api)


if __name__ == "__main__":
    main()
