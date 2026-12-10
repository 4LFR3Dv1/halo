"""Recheck all eight submitted batch-slugs patches with a real non-seekable stdin pipe."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
from daytona import Daytona
from daytona.v0 import CreateSandboxFromSnapshotParams
from run import execute, save
from sandbox import ROOT, SNAPSHOT, TASKS, prepare, public_suite


def audit(evidence):
    task=next(t for t in TASKS if t["id"]=="batch-slugs")
    paths=[evidence/f"batch-slugs-{arm}-{rep}" for arm in ("qwen","deepseek") for rep in range(1,5)]
    if not all((p/"result.json").is_file() for p in paths):raise ValueError("Eight submitted patches required")
    old=(ROOT/"hidden/batch-slugs.py").read_text(encoding="utf8")
    head,sep,tail=old.partition("def test_streaming(")
    if not sep or "def " in tail.split('assert call(["--stdin"]',1)[-1]:raise ValueError("Unexpected frozen test layout")
    tests=head+(ROOT/"audit/streaming.py").read_text(encoding="utf8")
    rows=[]
    api=Daytona().v0
    box=api.create(CreateSandboxFromSnapshotParams(snapshot=SNAPSHOT, labels={"experiment":"cell-maint-dev01","run":"pipe-audit"},
                  auto_stop_interval=10,ttl_minutes=40),timeout=150)
    try:
        base="/home/daytona/audit"
        prepare(box,task,base)
        py=base+"/env/bin/python"
        box.fs.upload_file(tests.encode(),base+"/test_contract.py")
        for p in paths:
            trial=json.loads((p/"result.json").read_text(encoding="utf8"))
            raw=(p/"submission.patch").read_bytes()
            sha=hashlib.sha256(raw).hexdigest()
            if sha!=trial["patch_sha256"]:raise ValueError("Submitted patch differs")
            repo=base+"/"+p.name
            added=execute(box,"git worktree add --detach "+shlex.quote(repo)+" "+task["sha"],base+"/repo")
            if added["exit"]:raise ValueError("Could not create clean checkout")
            if raw:
                box.fs.upload_file(raw,base+"/trial.patch")
                app=execute(box,"git apply --binary --whitespace=nowarn "+base+"/trial.patch",repo)
                if app["exit"]:raise ValueError("Frozen patch did not apply")
            restore=execute(box,"git restore --source=HEAD -- tests",repo)
            if restore["exit"]:raise ValueError("Upstream test restoration failed")
            def run(args):
                r=execute(box,'PYTHONPATH="$PWD" '+py+" -m pytest -c /dev/null --disable-warnings -q "+args,repo,70)
                if r["exit"] not in (0,1):raise ValueError("Audit test collection failed")
                return {"exit":r["exit"],"summary":r["output"].strip().splitlines()[-1]}
            contract=run(base+"/test_contract.py")
            upstream=run(task["suite"])
            rows.append(dict(id=p.name,patch_sha256=sha,original_pass=trial["pass"],
                             audited_pass=bool(raw) and contract["exit"]==upstream["exit"]==0,
                             corrected_contract=contract,upstream=upstream))
    finally:box.delete()
    save(ROOT/"audit/results.json",{"task":task["id"],"sandbox":box.id,"pipe_cases":rows})
    print([(r["id"],r["original_pass"],r["audited_pass"]) for r in rows])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("evidence",type=Path)
    audit(p.parse_args().evidence)
