"""Resume a transport/infrastructure failure without requesting a second answer to a completed turn."""
import argparse
import json
from pathlib import Path
import shutil
import time
import urllib.error
from run import TASKS, router_key
import run


def recover(root, attempt):
    orig=root/attempt
    if (orig/"result.json").exists() or not (orig/"infra.json").exists(): return
    task_id,arm,rep=attempt.rsplit("-",2)
    task=next(t for t in TASKS if t["id"]==task_id)
    retry=root.parent/"recovery"/str(time.time_ns())
    saved=sorted(orig.glob("turn-*.json"))
    real=run.infer
    n=0
    prior_infra=json.loads((orig/"infra.json").read_text(encoding="utf8"))
    def replay_then_infer(arm,msgs,key,budget,timeout):
        nonlocal n
        n+=1
        if n>1:
            observation=orig/f"observation-{n-1:02}.json"
            if observation.exists():
                obs=json.loads(observation.read_text(encoding="utf8"))
                msgs[-1]["content"]="Tool results: "+(obs if isinstance(obs,str) else json.dumps(obs))
        if n<=len(saved):
            return json.loads(saved[n-1].read_text(encoding="utf8"))
        for i in range(3):
            start=time.monotonic()
            try: return real(arm,msgs,key,budget,timeout)
            except urllib.error.HTTPError: raise
            except (OSError,TimeoutError):
                if i==2: raise
                time.sleep(i+2)
                timeout-=time.monotonic()-start
                if timeout<1: raise
    run.infer=replay_then_infer
    # Conservatively count prior wall time including setup; exclude the outage between controllers.
    session=orig/"session.json"
    elapsed=max(0,(orig/"infra.json").stat().st_mtime-session.stat().st_mtime) if session.exists() else 0
    history=orig/"resume-history.json"
    log=json.loads(history.read_text(encoding="utf8")) if history.exists() else []
    elapsed+=sum(entry["run_seconds"] for entry in log)
    previous=run.CONFIG["max_seconds"]
    run.CONFIG["max_seconds"]=max(1,int(previous-elapsed))
    try:
        run.run_one(retry,task,arm,int(rep),router_key())
    finally:
        run.infer=real
        run.CONFIG["max_seconds"]=previous
    folder=retry/attempt
    for f in sorted(folder.glob("turn-*.json"))+sorted(folder.glob("observation-*.json")):
        if not (orig/f.name).exists(): shutil.copy2(f,orig/f.name)
    if (folder/"result.json").exists():
        result=json.loads((folder/"result.json").read_text())
        if result["calls"]<len(saved): raise RuntimeError("Replay did not reach the last saved completion")
        for f in folder.iterdir():
            if not (orig/f.name).exists(): shutil.copy2(f,orig/f.name)
        run.save(orig/"recovery.json",dict(replayed_turns=len(saved),previous_failure=prior_infra,
                 resumed_sandbox=json.loads((folder/"session.json").read_text())["sandbox"],
                 prior_elapsed_seconds=elapsed))
        print("recovered",attempt,flush=True)
    else:
        failed=folder/"infra.json"
        begin=folder/"session.json"
        seconds=max(0, failed.stat().st_mtime-begin.stat().st_mtime) if failed.exists() and begin.exists() else 0
        log.append(dict(folder=str(folder),run_seconds=seconds,previous_turns=len(saved)))
        run.save(history,log)
        print("recovery pending",attempt,folder,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("attempt")
    args=p.parse_args()
    recover(args.root,args.attempt)
