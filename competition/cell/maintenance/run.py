"""Drive independent model conversations on fresh Daytona sandboxes; store evidence outside Git."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import urllib.error

from daytona import Daytona
from daytona.v0 import CreateSandboxFromSnapshotParams
from models import infer, router_key
from sandbox import ROOT, SNAPSHOT, TASKS, prepare, public_suite

CONFIG = json.loads((ROOT/"protocol.json").read_text(encoding="utf8"))
SYSTEM = (ROOT/"prompt.txt").read_text(encoding="utf8")
HOME = "/home/daytona/cell"
CHECKOUT = HOME+"/repo"


def save(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=True,indent=2)+"\n",encoding="utf8")
    tmp.replace(path)


def event(root, kind, key, name, **details):
    data = dict(key="maintenance/"+key,run="cell-maint-dev01",type=kind,data=dict(title=name,**details))
    subprocess.run(["node",str(ROOT.parent/"ledger"/"server.cjs"),"append"],
                   input=json.dumps(data),text=True,check=True,capture_output=True)


def execute(s, command, cwd=CHECKOUT, timeout=60):
    result=s.process.exec(command,cwd=cwd,timeout=timeout)
    return {"exit":result.exit_code,"output":result.result}


def payload(text):
    text=(text or "").strip()
    if "</think>" in text: text=text.rsplit("</think>",1)[-1].strip()
    if text.startswith("```"):
        text=re.sub(r"^```(?:json)?\s*|\s*```$","",text)
    obj=json.loads(text)
    if not isinstance(obj,dict): raise ValueError("Expected a JSON object")
    if isinstance(obj.get("finish"),str): return obj
    if not isinstance(obj.get("actions"),list) or not 1<=len(obj["actions"])<=6:
        raise ValueError("Expected 1–6 actions")
    if not all(isinstance(a,dict) for a in obj["actions"]): raise ValueError("Expected action objects")
    return obj


def grade(sandbox, task, out):
    # Generate the patch, then apply it to an independent clean checkout from the sealed commit.
    # The sandbox has finished inference before grading materials enter it.
    r=execute(sandbox,"git add -N . && git diff --no-ext-diff --binary HEAD > ../submission.patch")
    if r["exit"]: raise RuntimeError("Patch capture failed")
    patch=sandbox.fs.download_file(HOME+"/submission.patch")
    (out/"submission.patch").write_bytes(patch)
    judge="/home/daytona/grading"
    prepare(sandbox,task,judge)
    cwd=judge+"/repo"
    if patch:
        applied=execute(sandbox,"git apply --binary --whitespace=nowarn "+HOME+"/submission.patch",cwd)
        if applied["exit"]: return {"applicable":False,"pass":False,"apply":applied}
    # Protect the original public tests that the candidate may have edited.
    tests=task["suite"].split()[0]
    restored=execute(sandbox,"git restore --source=HEAD -- "+shlex.quote(str(Path(tests).parent).replace("\\","/")),cwd)
    if restored["exit"]: raise RuntimeError("Could not restore frozen upstream tests")
    private=judge+"/test_contract.py"
    sandbox.fs.upload_file((ROOT/"hidden"/(task["id"]+".py")).read_bytes(),private)
    contract=execute(sandbox,"../env/bin/python -m pytest -c /dev/null --disable-warnings -q "+private,cwd,100)
    regression=execute(sandbox,public_suite(task),cwd,120)
    save(out/"grade.json",{"contract":contract,"regression":regression})
    if contract["exit"] not in (0,1) or regression["exit"] not in (0,1):
        # Collection failures after an applicable patch can be implementation regressions.
        if not patch: raise RuntimeError("Unmodified grader failed to collect")
    return {"applicable":bool(patch),"patch_sha256":hashlib.sha256(patch).hexdigest(),"bytes":len(patch),
            "contract":contract["exit"],"regression":regression["exit"],
            "pass":bool(patch) and contract["exit"]==0 and regression["exit"]==0}


def run_one(root, task, arm, rep, key):
    run_id=f"{task['id']}-{arm}-{rep}"
    out=root/run_id
    out.mkdir(parents=True,exist_ok=True)
    if (out/"result.json").exists():return
    if any(out.glob("turn-*.json")) or (out/"session.json").exists():
        print(run_id,"pending recovery; previous evidence retained",flush=True)
        return
    s=None
    try:
        client=Daytona().v0
        s=client.create(CreateSandboxFromSnapshotParams(snapshot=SNAPSHOT,
                         labels={"experiment":"cell-maint-dev01","run":run_id},
                         auto_stop_interval=12,ttl_minutes=90),timeout=150)
        save(out/"session.json",{"sandbox":s.id,"snapshot":s.snapshot,"task":task["id"],"arm":arm,"rep":rep})
        prepare(s,task,HOME)
        s.fs.upload_file((ROOT/"toolbox.py").read_bytes(),HOME+"/tools.py")
        msgs=[{"role":"system","content":SYSTEM},{"role":"user","content":"Repository: "+task["repo"]+"\nIssue: "+task["issue"]+"\nRelevant existing regression suite: "+task["suite"]}]
        spent=0
        stop="turn_limit"
        started=time.monotonic()
        calls=0
        billing=0.0
        has_reasoning=0
        for turn in range(1,CONFIG["max_turns"]+1):
            dt=int(CONFIG["max_seconds"]-time.monotonic()+started)
            remaining=CONFIG["max_total_completion_tokens"]-spent
            if dt<2 or remaining<1:
                stop="time_limit" if dt<2 else "token_limit"
                break
            result=None
            for retry in range(3):
                try:
                    result=infer(arm,msgs,key,min(remaining,CONFIG["max_completion_tokens_per_turn"]),min(dt,240))
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code not in (429,500,502,503,504) or retry==2: raise
                    time.sleep(4*(retry+1))
                    dt=int(CONFIG["max_seconds"]-time.monotonic()+started)
                    if dt<2:break
            if result is None:
                stop="time_limit";break
            calls+=1
            save(out/f"turn-{turn:02}.json",result)
            choice=result["choices"][0]
            msg=choice["message"]
            final=msg.get("content") or ""
            has_reasoning+=bool(msg.get("reasoning") or msg.get("reasoning_content") or msg.get("reasoning_details"))
            spent+=result["usage"]["completion_tokens"]
            billing+=float(result["usage"].get("cost") or 0)
            msgs.append({"role":"assistant","content":final})
            try:
                reply=payload(final)
            except (ValueError,TypeError) as exc:
                feedback={"error":"Invalid action JSON: "+str(exc)[:160]}
            else:
                if "finish" in reply:
                    stop="finish";break
                s.fs.upload_file(json.dumps(reply["actions"]).encode(),HOME+"/actions.json")
                tool=execute(s,"../env/bin/python ../tools.py ../actions.json",timeout=225)
                feedback=tool["output"][-26000:] if tool["exit"]==0 else {"error":tool["output"][-1500:]}
            save(out/f"observation-{turn:02}.json",feedback)
            msgs.append({"role":"user","content":"Tool results: "+(feedback if isinstance(feedback,str) else json.dumps(feedback))})
        outcome=grade(s,task,out)
        row=dict(id=run_id,task=task["id"],arm=arm,rep=rep,stop=stop,calls=calls,completion_tokens=spent,
                 cost_usd=billing,reasoning_responses=has_reasoning,**outcome)
        save(out/"result.json",row)
        print(run_id,stop,"pass" if row["pass"] else "fail",calls,flush=True)
        event(root,"observation",run_id,run_id+" · "+("aprovado" if row["pass"] else "reprovado"),
              task=task["id"],arm=arm,repetition=rep,outcome=row)
    except Exception as exc:
        save(out/"infra.json",{"error":type(exc).__name__,"message":str(exc)[:600],"run":run_id})
        print(run_id,"infrastructure",type(exc).__name__,str(exc)[:120],flush=True)
    finally:
        if s:
            try: client.delete(s)
            except Exception: print(run_id,"cleanup pending",flush=True)


def schedule():
    rows=[]
    for rep in range(1,5):
        for i in range(len(TASKS)):
            j=(i+rep-1)%len(TASKS)
            for arm in (("deepseek","qwen") if (rep+j)%2==0 else ("qwen","deepseek")):
                rows.append((TASKS[j],arm,rep))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--limit",type=int,default=48)
    arg=p.parse_args()
    arg.output.mkdir(exist_ok=True,parents=True)
    if not (ROOT/"seal.json").exists():raise SystemExit("Missing frozen protocol seal")
    seal=json.loads((ROOT/"seal.json").read_text())
    for f,digest in seal.items():
        if hashlib.sha256((ROOT/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=digest:
            raise SystemExit("Sealed file changed: "+f)
    k=router_key()
    with concurrent.futures.ThreadPoolExecutor(arg.workers) as pool:
        jobs=[pool.submit(run_one,arg.output,t,a,r,k) for t,a,r in schedule()[:arg.limit]]
        for job in concurrent.futures.as_completed(jobs):job.result()
