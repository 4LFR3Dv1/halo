"""Submit the immutable E01 bundle to private Hugging Face Jobs within its spending envelopes."""

import argparse
import base64
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

from moderator.corpus import canonical, write_new
from moderator.e01 import save
from moderator.e01_experiment import HALO_IMAGE

REPOSITORY = "4lFREDv3/sne-moderator-sm-e01"
FILES = ["moderator", "data/e01/release/manifest.json", "data/e01/release/halo-train.jsonl",
         "data/e01/release/dev.jsonl", "data/gibench-v1.lock.json", "data/gibench-v1-eval.jsonl",
         "halo/20b-lora-e01.yaml"]
ARTIFACTS = {"halo_sha256": FILES[2], "qualified_manifest_sha256": FILES[1],
             "recipe_sha256": FILES[-1], "frozen_test_sha256": FILES[-2]}
BOOTSTRAP = """
import base64, io, json, pathlib, sys, tempfile, zipfile
from hashlib import sha256
args = json.loads(sys.argv[2])
bundle = base64.b64decode(sys.argv[1])
assert sha256(bundle).hexdigest() == args['bundle_sha256']
with tempfile.TemporaryDirectory(prefix='sm-e01-source-') as folder:
    root = pathlib.Path(folder)
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        archive.extractall(root)
    approval = root/'approval.json'
    approval.write_text(json.dumps(args['approval']))
    sys.path.insert(0, str(root))
    sys.argv = ['e01_hf', args['phase'], '--source', str(root), '--repository', args['repository'],
                '--git-revision', args['git_revision'], '--approval', str(approval),
                '--artifacts', json.dumps(args['artifacts']), *args['extra']]
    from moderator.e01_hf import main
    main()
"""


def git(*args):
    return subprocess.check_output(["git", *args])


def build(phase, extra, timeout, cost_per_hour):
    revision = git("rev-parse", "HEAD").decode().strip()
    branch = git("branch", "--show-current").decode().strip()
    remote = git("ls-remote", "--heads", "origin", branch).decode().split()
    if not remote or remote[0] != revision:
        raise ValueError("The run revision must already be present on the private GitHub remote.")
    bundle = git("archive", "--format=zip", revision, *FILES)
    base = {key: sha256(git("show", f"{revision}:{path}")).hexdigest() for key, path in ARTIFACTS.items()}
    approval = dict(experiment="SM-E01", approved_by="repository owner in the SM-E01 task",
                    approved_max_usd="10.00", hourly_usd=str(cost_per_hour), max_runtime_seconds=timeout,
                    destination="hub:" + REPOSITORY, halo_sha256=base["halo_sha256"],
                    qualified_manifest_sha256=base["qualified_manifest_sha256"])
    spec = dict(phase=phase, repository=REPOSITORY, git_revision=revision, artifacts=base,
                approval=approval, bundle_sha256=sha256(bundle).hexdigest(), extra=extra)
    return spec, ["python", "-u", "-c", BOOTSTRAP, base64.b64encode(bundle).decode(), canonical(spec).decode()]


def previous_charges(api):
    rates = {"h200x8": Decimal(40), "h200": Decimal(5)}
    charges = []
    for job in api.list_jobs(labels={"project": "sne-moderator", "experiment": "SM-E01"}):
        stage = job.status.stage
        if stage not in {"COMPLETED", "ERROR", "CANCELED", "CANCELLED", "TIMEOUT", "FAILED"}:
            raise ValueError(f"SM-E01 Job {job.id} is still {stage}.")
        rate = rates[job.flavor]
        running = job.durations.running_secs
        minutes = (Decimal(running) / 60).to_integral_value(rounding=ROUND_CEILING) + 1
        upper = minutes * rate / 60
        charges.append(dict(id=job.id, stage=stage, running_seconds=running, billable_minutes_upper=str(minutes),
                            cost_upper_usd=str(upper), hourly_usd=str(rate)))
    return charges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--training-receipt", type=Path)
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--checkpoint-revision")
    parser.add_argument("--training-revision")
    parser.add_argument("--timeout", type=int)
    args = parser.parse_args()
    from huggingface_hub import HfApi

    api = HfApi()
    if api.repo_info(REPOSITORY).private is not True:
        raise ValueError("The Hugging Face destination must be private.")
    if args.receipt.exists() or args.receipt.with_suffix(".reservation").exists():
        raise ValueError("A launch reservation already exists. Inspect the provider before resubmitting.")
    extra = []
    train = args.phase == "train"
    flavor = "h200x8" if train else "h200"
    rate = Decimal("40" if train else "5")
    timeout = args.timeout or (480 if train else 2700)
    if not 30 <= timeout <= (480 if train else 2700):
        raise ValueError("The timeout exceeds the phase's reservation.")
    # Include a complete billing minute of startup/rounding per GPU Job.
    reserve = rate * (timeout + 60) / 3600
    previous = previous_charges(api)
    if sum(Decimal(job["cost_upper_usd"]) for job in previous) + reserve > Decimal("10"):
        raise ValueError("The completed Jobs and this reservation would exceed $10.")
    if not train:
        if not all((args.checkpoint_path, args.checkpoint_revision, args.training_revision, args.training_receipt)):
            parser.error("Evaluation needs the immutable checkpoint and training receipts.")
        prior = json.loads(args.training_receipt.read_bytes())
        if not any(job["id"] == prior["id"] and job["stage"] == "COMPLETED" for job in previous):
            raise ValueError("Evaluation needs the completed training Job.")
        extra = ["--checkpoint-path", args.checkpoint_path, "--checkpoint-revision",
                 args.checkpoint_revision, "--training-revision", args.training_revision]
    spec, command = build(args.phase, extra, timeout, rate)
    name = f"sm-e01-{args.phase}-{spec['git_revision'][:7]}"
    envelope = dict(spec, flavor=flavor, timeout_seconds=timeout, scheduling_timeout_seconds=480,
                    attempts=1, max_reserved_usd=str(reserve), hourly_usd=str(rate), name=name,
                    image=HALO_IMAGE, prior_billing_ceilings=previous)
    write_new(args.receipt.with_suffix(".reservation"), canonical(envelope) + b"\n")
    job = api.run_job(image=HALO_IMAGE, command=command, flavor=flavor, timeout=timeout,
                      scheduling_timeout=480, attempts=1, name=name,
                      labels={"project": "sne-moderator", "experiment": "SM-E01", "phase": args.phase},
                      secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
                      env={"HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                           "HF_HUB_DOWNLOAD_TIMEOUT": "120", "HF_XET_HIGH_PERFORMANCE": "1"})
    result = dict(envelope, id=job.id, url=job.url)
    save(args.receipt, result)
    print(json.dumps({"id": job.id, "url": job.url, "timeout": timeout, "reserved_usd": str(reserve)}))


if __name__ == "__main__":
    main()
