"""Sealed source checkouts and evaluator. Model tools receive only the work tree."""
import hashlib
import json
from pathlib import Path
import shlex
import sys
from daytona import Daytona
from daytona.v0 import CreateSandboxFromSnapshotParams

ROOT = Path(__file__).resolve().parent
LEGACY = ROOT.parent / "maintenance"
SNAPSHOT = "daytonaio/sandbox:0.11.0"
RUN = "cell-review-dev02"
BASE = "/home/daytona/review"
REPO = BASE + "/repo"


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=True, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def call(s, command, *, cwd=None, timeout=180):
    p = s.process.exec(command, cwd=cwd, timeout=timeout)
    return {"exit": p.exit_code, "output": p.result}


def checked(s, command, **kw):
    row = call(s, command, **kw)
    if row["exit"]:
        raise RuntimeError(row["output"][-2200:])
    return row


def create(label):
    client = Daytona().v0
    s = client.create(CreateSandboxFromSnapshotParams(snapshot=SNAPSHOT, labels={"experiment": RUN, "run": label}, auto_stop_interval=25, ttl_minutes=110), timeout=180)
    return client, s


def setup(s, task):
    q = shlex.quote
    deps = ["pytest==8.4.2", *task["deps"]]
    command = [
        f"mkdir -p {BASE} && cd {BASE}",
        "git init -q repo && cd repo",
        f"git fetch -q --depth=1 https://github.com/{task['repo']}.git {q(task['sha'])}",
        "git -c advice.detachedHead=false checkout -q FETCH_HEAD",
        f'test "$(git rev-parse HEAD)" = {q(task["sha"])}',
        "uv venv --python 3.12 ../env",
        ("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYTHON_DATEUTIL=2.9.0 " if task["id"]=="dateutil" else "") + "uv pip install --python ../env/bin/python " + " ".join(q(d) for d in deps) + " -e .",
    ]
    if task["id"] == "dateutil":
        command.append("uv pip install --python ../env/bin/python --no-deps freezegun==1.5.5")
    checked(s, " && ".join(command), timeout=360)
    s.fs.upload_file((LEGACY / "toolbox.py").read_bytes(), BASE + "/tools.py")


def capture(s):
    checked(s, "git add -N . && git diff --no-ext-diff --binary HEAD > ../candidate.patch", cwd=REPO)
    return s.fs.download_file(BASE + "/candidate.patch")


def apply(s, patch):
    if patch:
        s.fs.upload_file(patch, BASE + "/candidate.patch")
        checked(s, "git apply --binary --whitespace=nowarn ../candidate.patch", cwd=REPO)


def grade(s, task, patch):
    # Grade in a separately provisioned sandbox. Restore the original test tree
    # after applying the candidate so added conftests or edited fixtures cannot mask a failure.
    apply(s, patch)
    testdir = task["suite"].split("/")[0]
    if testdir == "src":
        testdir = str(Path(task["suite"]).parent).replace("\\", "/")
    quoted = shlex.quote(testdir)
    checked(s, f"git clean -fd -- {quoted} && git restore --source=HEAD -- {quoted}",cwd=REPO)
    s.fs.upload_file((ROOT / "hidden" / (task["id"] + ".py")).read_bytes(), BASE + "/test_contract.py")
    prefix = "../env/bin/python -m pytest -c /dev/null --disable-warnings -q "
    public = call(s, prefix + shlex.quote(task["suite"]), cwd=REPO)
    hidden = call(s, prefix + "../test_contract.py", cwd=REPO)
    return {"public": public, "hidden": hidden, "pass": bool(patch) and not (public["exit"] or hidden["exit"]), "bytes": len(patch), "sha256": hashlib.sha256(patch).hexdigest()}


def baseline(task, out):
    path = out / (task["id"] + ".json")
    if path.exists():
        prev = json.loads(path.read_text())
        if prev.get("public",{}).get("exit") == 0 and prev.get("hidden",{}).get("exit") == 1 and " passed" in prev["public"]["output"]: return
    c, s = create("base-" + task["id"])
    try:
        setup(s, task)
        row = grade(s, task, b"")
    except Exception as e:
        row = {"error": str(e)[-2300:]}
    finally:
        c.delete(s)
    save(path, row)
    print(task["id"], row.get("public", {}).get("exit"), row.get("hidden", {}).get("exit"), flush=True)


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    tasks = json.loads((ROOT / "tasks.json").read_text(encoding="utf8"))
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda t: baseline(t, out), tasks))
