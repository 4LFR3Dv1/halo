"""Replay both conditions offline. Use --collect JOB_ID to download pinned evidence."""
from pathlib import Path
import json
import math
import shutil
import statistics
import subprocess
import sys

D = Path(__file__).resolve().parent
OUT = D / "results"
OFF = D.parent / "factorial/results/base.jsonl"


def rows(file):
    return [json.loads(line) for line in file.read_text(encoding="utf8").splitlines()]


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")


def collect(job_id):
    from huggingface_hub import HfApi, hf_hub_download
    from run import REPO

    api = HfApi()
    job = api.inspect_job(job_id=job_id)
    assert job.status.stage == "COMPLETED"
    dataset = api.dataset_info(REPO)
    assert dataset.private and job.environment["CELL_XHIGH_REPO"] == REPO
    OUT.mkdir(exist_ok=True)
    for name in ["calibration.jsonl", "xhigh.jsonl"]:
        src = hf_hub_download(REPO, "outputs/" + name, revision=dataset.sha, repo_type="dataset")
        shutil.copyfile(src, OUT / name)
    seconds = (job.finished_at - job.started_at).total_seconds()
    save("receipt.json", dict(job=job_id, repo=REPO, inputs=job.environment["CELL_INPUT_REV"],
                              outputs=dataset.sha, gpu=job.flavor, image=job.docker_image,
                              started=job.started_at.isoformat(), finished=job.finished_at.isoformat(),
                              seconds=seconds, usd_per_hour=5, estimated_usd=round(seconds * 5/3600, 4)))


def metrics(data):
    faults = [r for r in data if not r["cleanCandidate"]]
    cleans = [r for r in data if r["cleanCandidate"]]
    return dict(n=len(data), faulty=len(faults), clean=len(cleans),
                distinguishing=sum(r["distinguishes"] for r in faults),
                witnesses=sum(r["witness"] for r in faults),
                distinct_defects=len({r["id"] for r in faults if r["witness"]}),
                preserved=sum(r["clean"] for r in cleans), alarms=sum(r["alarm"] for r in cleans),
                valid_calls=sum(r["inDomain"] for r in data), calls=sum(r["call"] for r in data),
                expected_right=sum(r["expectedRight"] for r in data), invalid=sum(r["invalid"] for r in data),
                correct=sum(r["correct"] for r in data))


def usage(items, tokens):
    lengths = sorted(tokens(r) for r in items)
    return dict(total_tokens=sum(lengths), median_tokens=statistics.median(lengths),
                max_tokens=max(lengths), p90_tokens=lengths[math.ceil(len(lengths)*0.9)-1],
                generation_seconds=round(sum(r["seconds"] for r in items), 3))


def report():
    subprocess.run(["node", str(D / "score.cjs")], check=True)
    pairs = json.loads((OUT / "pairs.json").read_text())
    summary = {}
    for arm in ["off", "xhigh"]:
        cases = [r[arm] for r in pairs]
        summary[arm] = dict(all=metrics(cases),
                            seed={s:metrics([r for r in cases if r["seed"] == s]) for s in [11,29,47]},
                            repo={s:metrics([r for r in cases if r["repo"] == s]) for s in sorted({r["repo"] for r in cases})})
    ten = [p for p in pairs if not p["off"]["cleanCandidate"] and p["off"]["expectedRight"] and not p["off"]["distinguishes"]]
    assert len(ten) == 10
    summary["previously_nondiscriminating"] = metrics([p["xhigh"] for p in ten])
    summary["switches"] = dict(gains=sum(not p["off"]["correct"] and p["xhigh"]["correct"] for p in pairs),
                               losses=sum(p["off"]["correct"] and not p["xhigh"]["correct"] for p in pairs))
    raw = rows(OUT / "xhigh.jsonl")
    assert len({r["cap"] for r in raw}) == 1
    summary["xhigh_usage"] = dict(usage(raw,lambda r:r["generated_tokens"]), cap=raw[0]["cap"],
                                  truncated=sum(r["truncated"] for r in raw), unclosed=sum(not r["closed"] for r in raw),
                                  reasoning_tokens=sum(r["reasoning_tokens"] for r in raw), final_tokens=sum(r["final_tokens"] for r in raw))
    summary["off_usage"] = usage(rows(OFF),lambda r:len(r["token_ids"]))
    off, high = [summary[arm]["all"] for arm in ["off","xhigh"]]
    summary["replicate"] = high["witnesses"] > off["witnesses"] and high["preserved"] >= off["preserved"] and high["alarms"] <= off["alarms"]
    save("summary.json",summary)
    print(json.dumps({k:v.get("all",v) if isinstance(v,dict) else v for k,v in summary.items()}))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--collect":
        collect(sys.argv[2])
    report()
