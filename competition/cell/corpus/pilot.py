"""Freeze and run the Cell corpus pilot. Raw receipts stay in the private lab."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pivots"))
import experiment as replay
import environment as env
import study

env.RUN = "cell-corpus-dev01"
TASKS = study.read(HERE / "tasks.json")
replay.TASKS = {t["id"]: t for t in TASKS}
BASE = env.BASE
REPO = env.REPO


def grade(s, task, patch):
    # Isolate the submitted product change from candidate test/config modifications.
    if patch:
        s.fs.upload_file(patch, BASE + "/complete.diff")
        env.checked(s, "git apply --binary --whitespace=nowarn --include=" +
                    shlex.quote(task["source"]) + " ../complete.diff", cwd=REPO)
    s.fs.upload_file((HERE / "hidden" / (task["id"] + ".py")).read_bytes(), BASE + "/test_contract.py")
    cmd = "../env/bin/python -m pytest -c /dev/null --disable-warnings -q "
    if task["id"] == "blinker":
        cmd += "-o asyncio_mode=auto "
    public = env.call(s, cmd + shlex.quote(task["suite"]), cwd=REPO)
    hidden = env.call(s, cmd + "../test_contract.py", cwd=REPO)
    return {"pass": public["exit"] == hidden["exit"] == 0, "public": public,
            "hidden": hidden, "sha256": hashlib.sha256(patch).hexdigest()}


study.grade = env.grade = grade


def validate(task, out):
    folder = out / "validation" / task["id"]
    folder.mkdir(parents=True, exist_ok=True)
    client, s = env.create("validate-" + task["id"])
    try:
        env.setup(s, task)
        base = grade(s, task, b"")
        env.save(folder / "base.json", base)
        ref = grade(s, task, (HERE / "reference" / (task["id"] + ".patch")).read_bytes())
        env.save(folder / "reference.json", ref)
        if base["public"]["exit"] or base["hidden"]["exit"] != 1 or " failed" not in base["hidden"]["output"] or not ref["pass"]:
            raise ValueError("Failed environment validation: " + task["id"])
    finally:
        client.delete(s)


def rollout(task, rep, out):
    folder = out / "initials" / f"{task['id']}-{rep}" / "initial"
    run_task = dict(task, issue=task["issue"] + " Make the product change in " + task["source"] + ".")
    study.trajectory(run_task, "initial", folder)
    for receipt in folder.glob("turn-*.json"):
        raw = study.read(receipt)
        if raw.get("model", "").lower() != "qwen/qwen4-35b-a3b" or raw.get("provider", "").lower() != "primeintellect":
            raise RuntimeError("Unexpected provider receipt")
    study.scored(task, "initial", folder)


def selected(task, out):
    # First failed initial attempt by prespecified repetition order. Fork after
    # the first source read and before the first edit. Retain unselectable failures.
    for rep in range(1, 5):
        name = f"{task['id']}-{rep}/initial"
        folder = out / "initials" / name
        if study.read(folder / "grade.json")["pass"]:
            continue
        for n, path in enumerate(sorted(folder.glob("step-*.json")), 1):
            step = study.read(path)
            calls = step["messages"][0].get("tool_calls") or []
            if any(c["function"]["name"] in ("replace", "write", "finish") for c in calls):
                break
            if any(c["function"]["name"] == "read" and json.loads(c["function"]["arguments"]).get("path") == task["source"] for c in calls):
                return {"id": name, "after": n, "cue": task["cue"]}
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["validate", "sample", "replay"])
    p.add_argument("out", type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    seal_files = [HERE / f for f in ("tasks.json", "pilot.py", "METHOD.md", "../pivots/experiment.py", "../review/study.py", "../review/environment.py", "../review/protocol.json", "../maintenance/toolbox.py")]
    seal_files += sorted((HERE / "hidden").glob("*.py")) + sorted((HERE / "reference").glob("*.patch"))
    hashes = {str(f.relative_to(HERE)).replace(chr(92), "/"): hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in seal_files}
    out.mkdir(parents=True, exist_ok=True)
    seal = out / "seal.json"
    if args.stage == "validate" and not seal.exists():
        env.save(seal, hashes)
    if study.read(seal) != hashes:
        raise RuntimeError("Frozen pilot inputs changed")
    with ThreadPoolExecutor(4) as pool:
        if args.stage == "validate":
            jobs = [pool.submit(validate, t, out) for t in TASKS]
        else:
            for t in TASKS:
                val = out / "validation" / t["id"]
                assert study.read(val / "reference.json")["pass"] and not study.read(val / "base.json")["pass"]
            if args.stage == "sample":
                jobs = [pool.submit(rollout, t, rep, out) for rep in range(1, 5) for t in TASKS]
            else:
                jobs = []
                for t in TASKS:
                    spec = selected(t, out)
                    if spec:
                        for rep in (1, 2):
                            for arm in (["control", "cue"] if rep == 1 else ["cue", "control"]):
                                jobs.append(pool.submit(replay.replay, out / "initials", spec, arm, rep, out / "replays"))
        errors = []
        for job in jobs:
            try:
                job.result()
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError(str(errors)[:2500])


if __name__ == "__main__":
    main()
