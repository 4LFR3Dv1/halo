"""Submit, collect and score the first paired slice on the frozen CG-02 panel."""

import argparse
from base64 import b64encode
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from uuid import uuid4

from bundle import read_json
from evaluate import count_scores, panel, validate_attempts, write
from qualify_h100 import IMAGE, SCRIPT, archive
from qualify_h200_hf import ENTRYPOINT, FLAVOR, PRICE, TERMINAL


HERE = Path(__file__).resolve().parent
TIMEOUT_MINUTES = 40
PROFILE_SECONDS = 16 * 60


def launch(api, root, output, token):
    cfg, rows = panel(root)
    lineage = json.loads((root / "lineage.json").read_text(encoding="utf8"))
    repo, = {artifact["repo"] for artifact in lineage["artifacts"].values()}
    if not api.dataset_info(repo).private:
        raise ValueError("CG-02 output repo must be private")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan = dict(
        reports=repo, prefix=f"cg02/{uuid4().hex[:10]}", models=cfg["cell_profiles"],
        policy_sha256=cfg["policy_sha256"], seconds_per_profile=PROFILE_SECONDS,
        tasks=[{k: r[k] for k in ("id", "prompt")} for r in rows],
    )
    script, _, _ = SCRIPT.rpartition("unset HF_TOKEN")
    script += 'export CELL_REPORT_TOKEN="$HF_TOKEN"\nunset HF_TOKEN\nexec python -u runtime/cg02_worker.py\n'
    extra = {"cg02-plan.json": json.dumps(plan), "runtime/cg02_worker.py": (HERE / "cg02_worker.py").read_bytes()}
    encoded = b64encode(archive(root, extra_files=extra, run_script=script)).decode("ascii")
    record = {k: v for k, v in plan.items() if k != "tasks"}
    record.update(tasks=[r["id"] for r in rows], started=datetime.now(timezone.utc).isoformat(),
                  timeout_minutes=TIMEOUT_MINUTES, hourly_usd=PRICE)
    write(output / "hf-receipt.json", record)
    job = api.run_job(
        image=IMAGE, command=["python", "-u", "-c", ENTRYPOINT, encoded], flavor=FLAVOR,
        timeout=f"{TIMEOUT_MINUTES}m", scheduling_timeout="5m", attempts=1,
        env={"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        secrets={"HF_TOKEN": token}, name="cell-genesis-cg02-first-paired-slice",
        labels={"cell-phase": "cg02", "cell-slice": "rep0"},
    )
    record.update(job_id=job.id, url=job.url)
    write(output / "hf-receipt.json", record)
    print(job.url, flush=True)


def collect(api, output, token):
    from huggingface_hub import snapshot_download

    record = json.loads((output / "hf-receipt.json").read_text(encoding="utf8"))
    previous = None
    while True:
        job = api.inspect_job(job_id=record["job_id"])
        if job.status.stage != previous:
            print(job.status.stage, flush=True)
            previous = job.status.stage
        if previous in TERMINAL:
            break
        time.sleep(20)
    events = []
    for line in api.fetch_job_logs(job_id=job.id):
        if line.startswith("CG02_EVENT "):
            events.append(json.loads(line.partition(" ")[2]))
    remote = api.dataset_info(record["reports"])
    paths = {f.rfilename for f in remote.siblings
             if f.rfilename.startswith(record["prefix"] + "/") and f.rfilename.endswith(".json")}
    if any(e["path"] not in paths for e in events):
        raise ValueError("A logged trajectory is missing from the pinned private revision")
    private = output / "private"
    if paths:
        snapshot_download(record["reports"], repo_type="dataset", revision=remote.sha,
                          token=token, allow_patterns=[record["prefix"] + "/**"], local_dir=private)
        if any(not (private / path).is_file() for path in paths):
            raise ValueError("Trajectory collection is incomplete")
    record.update(status=previous, message=job.status.message, data_revision=remote.sha,
                  downloads=len(paths), finished=job.finished_at.isoformat() if job.finished_at else None)
    if job.started_at and job.finished_at:
        seconds = (job.finished_at - job.started_at).total_seconds()
        record.update(runtime_seconds=seconds, estimated_usd=round(seconds * PRICE / 3600, 4))
    write(output / "hf-receipt.json", record)
    write(output / "generation-events.json", events)
    print(json.dumps(record), flush=True)


def grade(root, output):
    record = read_json(output / "hf-receipt.json")
    config, rows = panel(root)
    paths = sorted((output / "private" / record["prefix"]).glob("*/*.json"))
    groups = defaultdict(dict)
    for path in paths:
        attempt = read_json(path)
        if attempt["generation_complete"]:
            groups[attempt["model"]][attempt["id"]] = attempt
    names = list(config["cell_profiles"])
    paired = set.intersection(*(set(groups[name]) for name in names))
    result = dict(
        paired=[r["id"] for r in rows if r["id"] in paired],
        complete_by_profile={name: len(groups[name]) for name in names},
        planned=len(record["tasks"]), rep=0, reports={},
    )
    if not paired:
        write(output / "scores.json", result)
        print("No complete pair to score", flush=True)
        return
    rows = [r for r in rows if r["id"] in paired]
    work = output / "genesis"
    work.mkdir(exist_ok=True)
    shutil.copyfile(root / "dataset/evaluation/simple_statistics_candidates.json", work / "test.json")
    grades = {}
    # Scoring needs the private Daytona CPU client.
    sys.path.append(str(HERE.parent))
    from judge import submit
    workloads = []
    for name in names:
        attempts = [groups[name][r["id"]] for r in rows]
        identity = validate_attempts(root, config, rows, attempts, False, repetitions=[0])
        workloads.extend(attempts)
        grades[name] = (attempts, identity)
    write(work / "cg02-paired.json", workloads)
    submit(output, "test", "cg02-paired.json", seal_path=root / "dataset/provenance/genesis_seal.json",
           pins_path=root / "dataset/reproduction-repositories.json")
    scores = read_json(work / "cg02-paired-scores.json")
    reports = {name: count_scores(rows, attempts, scores, identity)
               for name, (attempts, identity) in grades.items()}
    panel_path = root / "dataset/evaluation"
    archived = read_json(panel_path / "hosted_attempts.json")
    archived_scores = read_json(panel_path / "hosted_scores.json")
    historical = {}
    for arm in ("qwen", "deepseek"):
        attempts = [a for a in archived if a["id"] in paired and a["variant"].startswith(arm + "-")]
        stats = count_scores(rows, attempts, archived_scores, {})
        historical[arm] = {key: stats[key] for key in ("n_pass", "attempts")}
    result.update(reports=reports, historical_provider_defaults=historical)
    write(output / "scores.json", result)
    print(json.dumps({name: (r["n_pass"], r["attempts"]) for name, r in reports.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["launch", "collect", "grade"])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.action == "grade":
        grade(args.bundle, args.output)
        return
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        raise RuntimeError("Hugging Face authentication is required")
    api = HfApi(token=token)
    if args.action == "launch":
        launch(api, args.bundle, args.output, token)
    else:
        collect(api, args.output, token)


if __name__ == "__main__":
    main()
