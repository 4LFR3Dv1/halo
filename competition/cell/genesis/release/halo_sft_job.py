"""Launch a bounded H200 run of Halo SFT on the Genesis experts."""

import argparse
from base64 import b64encode
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from huggingface_hub import HfApi, get_token

from bundle import read_json, sha256
from qualify_h100 import IMAGE, SCRIPT, archive
from qualify_h200_hf import ENTRYPOINT, FLAVOR, PRICE, monitor, write_json


HERE = Path(__file__).resolve().parent
MARKER = "HALO_SMOKE_RECORD "
DEFAULT_TIMEOUT = 12
CANDIDATE_TIMEOUT = 18


def training_input(root):
    train = root / "dataset/train"
    index = read_json(train / "auxiliary_first_cycle.json")["line_indices_zero_based"][0]
    with (train / "auxiliary_code.jsonl").open(encoding="utf8") as stream:
        row = next(json.loads(line) for i, line in enumerate(stream) if i == index)
    row["ids"] = row["ids"][:128]
    if len(row["ids"]) < 32:
        raise ValueError("The frozen training excerpt is too short")
    return dict(row, auxiliary_line=index)


def verified_repairs(root):
    train = root / "dataset/train/paired_experiences.jsonl"
    expected = read_json(root / "dataset/manifest.json")["files"]["dataset/train/paired_experiences.jsonl"]
    if sha256(train) != expected["sha256"]:
        raise ValueError("The repair corpus differs from the frozen release")
    with train.open(encoding="utf8") as stream:
        groups = [json.loads(line) for line in stream if line.strip()]
    # Balance by repair. Prefer independently graded ancestral outputs on ties, then follow seed order.
    groups.sort(key=lambda row: (row["id"], row["arm"] != "ancestor"))
    accepted = {}
    for group in groups:
        if group["repo"] != "ramda/ramda":
            raise ValueError("The candidate recipe allows only the fixed training repository")
        examples = accepted.setdefault(group["id"], {})
        for attempt in sorted(group["attempts"], key=lambda r: r["rep"]):
            if len(examples) == 2:
                break
            source = attempt["source"].strip()
            if (source and attempt["stop"] is True and attempt["reward"] == 1
                    and attempt["outcomes"] and all(value is True for _, value in attempt["outcomes"])):
                examples.setdefault(source, dict(
                    id=group["id"], repo=group["repo"], prompt=group["prompt"], source=source + "\n",
                    arm=group["arm"], rep=attempt["rep"],
                ))
    rows = [example for per_task in accepted.values() for example in per_task.values()]
    if not rows:
        raise ValueError("The corpus has no verified training completions")
    return dict(method="repair-sft", source_dataset_sha256=expected["sha256"],
                tasks=len({r["id"] for r in rows}), examples_count=len(rows), examples=rows)


def main(bundle, out, timeout, resume, candidate):
    token = get_token()
    if not token:
        raise RuntimeError("Hugging Face authentication is required")
    api = HfApi(token=token)
    receipt = out / "hf-receipt.json"
    if resume:
        monitor(api, out, read_json(receipt), MARKER)
        return
    lineage = read_json(bundle / "lineage.json")
    repo = lineage["artifacts"]["experts-maintenance"]["repo"]
    if not api.dataset_info(repo).private:
        raise RuntimeError("A private dataset is required")
    stage = "halo-repair-sft" if candidate else "halo-sft-smoke"
    prefix = f"{stage}/{uuid4().hex[:10]}"
    training = verified_repairs(bundle) if candidate else training_input(bundle)
    extra = {
        "runtime/halo_sft_smoke.py": (HERE / "halo_sft_smoke.py").read_bytes(),
        "halo-smoke-input.json": json.dumps(training, sort_keys=True, separators=(",", ":")),
        "halo-smoke-storage.json": json.dumps(dict(repo=repo, prefix=prefix)),
    }
    shell, _, _ = SCRIPT.rpartition("unset HF_TOKEN")
    shell += 'export CELL_SMOKE_TOKEN="$HF_TOKEN"\nunset HF_TOKEN\nexec python -u runtime/halo_sft_smoke.py\n'
    payload = b64encode(archive(bundle, extra_files=extra, run_script=shell)).decode("ascii")
    out.mkdir(parents=True, exist_ok=False)
    record = dict(
        stage=stage, compute_timeout=f"{timeout}m", price_usd_per_hour=PRICE,
        hardware=FLAVOR, image=IMAGE, attempts=1, destination=prefix, repo=repo,
        submitted_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(receipt, record)
    job = api.run_job(
        image=IMAGE, command=["python", "-u", "-c", ENTRYPOINT, payload], flavor=FLAVOR,
        timeout=record["compute_timeout"], scheduling_timeout="5m", attempts=1,
        env={"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        secrets={"HF_TOKEN": token}, name=f"cell-genesis-{stage}",
        labels={"cell-phase": "halo-integration", "cell-run": stage},
    )
    record.update(job_id=job.id, url=job.url)
    write_json(receipt, record)
    print(job.url, flush=True)
    monitor(api, out, record, MARKER)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verified-repairs", action="store_true", help="Train one pass over graded repairs")
    parser.add_argument("--timeout", type=int, choices=range(1, CANDIDATE_TIMEOUT + 1),
                        metavar=f"1-{CANDIDATE_TIMEOUT}")
    args = parser.parse_args()
    timeout = args.timeout or (CANDIDATE_TIMEOUT if args.verified_repairs else DEFAULT_TIMEOUT)
    main(args.bundle, args.output, timeout, args.resume, args.verified_repairs)
