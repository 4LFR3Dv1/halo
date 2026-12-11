"""Run both frozen Genesis profiles in one bounded Hugging Face Jobs H200 probe."""

import argparse
from base64 import b64encode
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time

from qualify_h100 import IMAGE, archive


FLAVOR = "h200"
PRICE = 5.0
TERMINAL = {"COMPLETED", "CANCELED", "ERROR", "DELETED"}
ENTRYPOINT = """
from base64 import b64decode
from pathlib import Path
import os, subprocess, sys
from zipfile import ZipFile

device = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    text=True, timeout=15,
).strip()
if "H200" not in device or "\\n" in device:
    raise RuntimeError(f"Expected exactly one H200, received {device!r}")
print(device, flush=True)
root = Path("/tmp/cell-cg01")
root.mkdir(mode=0o700)
payload = root / "bundle.zip"
payload.write_bytes(b64decode(sys.argv[1], validate=True))
with ZipFile(payload) as package:
    package.extract("run.sh", root)
os.execvp("bash", ["bash", str(root / "run.sh")])
"""


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    temporary.replace(path)


def monitor(api, output, receipt, marker="CG01_RECORD "):
    last = None
    while True:
        job = api.inspect_job(job_id=receipt["job_id"])
        stage = job.status.stage
        if stage != last:
            print(stage, flush=True)
            last = stage
        receipt.update(
            stage=stage,
            provider_started_at=job.started_at.isoformat() if job.started_at else None,
            provider_finished_at=job.finished_at.isoformat() if job.finished_at else None,
            provider_message=job.status.message,
        )
        write_json(output / "hf-receipt.json", receipt)
        if stage in TERMINAL:
            break
        time.sleep(15)

    log = "\n".join(api.fetch_job_logs(job_id=job.id, follow=False)) + "\n"
    (output / "probe.log").write_text(log, encoding="utf8")
    records = [line.partition(marker)[2] for line in log.splitlines() if marker in line]
    for line in reversed(records):
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        write_json(output / "result.json", data)
        if "profiles" in data:
            receipt["profiles"] = {name: entry["state"] for name, entry in data["profiles"].items()}
        break
    if job.started_at and job.finished_at:
        seconds = (job.finished_at - job.started_at).total_seconds()
        receipt["provider_runtime_seconds"] = seconds
        receipt["runtime_cost_estimate_usd"] = round(seconds * PRICE / 3600, 4)
    write_json(output / "hf-receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


def main(bundle, output, resume, timeout_minutes):
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        raise RuntimeError("Hugging Face authentication is required")
    api = HfApi(token=token)
    file = output / "hf-receipt.json"
    if resume:
        monitor(api, output, json.loads(file.read_text(encoding="utf8")))
        return

    payload = archive(bundle)
    timeout = f"{timeout_minutes}m"
    output.mkdir(parents=True, exist_ok=False)
    receipt = dict(
        qualification="CG-01", hardware="H200", flavor=FLAVOR, image=IMAGE, compute_timeout=timeout,
        price_usd_per_hour=PRICE, attempts=1, archive_sha256=sha256(payload).hexdigest(),
        submitted_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(file, receipt)
    job = api.run_job(
        image=IMAGE, command=["python", "-u", "-c", ENTRYPOINT, b64encode(payload).decode("ascii")],
        flavor=FLAVOR, timeout=timeout, scheduling_timeout="5m", attempts=1,
        env={"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        secrets={"HF_TOKEN": token}, name="cell-genesis-qualification-h200",
        labels={"cell-phase": "cg01", "cell-probe": "genesis-h200"},
    )
    receipt.update(job_id=job.id, url=job.url, stage=job.status.stage)
    write_json(file, receipt)
    print(job.url, flush=True)
    monitor(api, output, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true", help="Monitor the existing job without submitting another")
    parser.add_argument("--timeout-minutes", type=int, default=20, choices=range(1, 21), metavar="1-20")
    args = parser.parse_args()
    main(args.bundle, args.output, args.resume, args.timeout_minutes)
