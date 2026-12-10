"""Paired replays of archived benign maintenance tasks at prespecified decision points."""
import argparse
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review"))
import environment
import study

environment.RUN = "cell-pivot-dev01"
PIVOTS = json.loads((HERE / "pivots.json").read_text(encoding="utf8"))
TASKS = {t["id"]: t for t in study.TASKS}
BASE_CUE = "Continue the maintenance task from this checkpoint."
ARMS = ["control", "cue"]
REPS = 2
SEED = 68013


def digest(b):
    return hashlib.sha256(b).hexdigest()


def checksum(msgs):
    return digest(json.dumps(msgs,ensure_ascii=True,sort_keys=True).encode())


def checkpoint(source, spec):
    path = source / spec["id"]
    session = study.read(path / "submitted.json")
    history = study.read(path / "history.json")
    start = path.parent / "initial" / "submission.patch" if path.name != "initial" else None
    start_patch = start.read_bytes() if start else b""
    assert digest(start_patch) == session["starting_patch"]
    steps = [study.read(f) for f in sorted(path.glob("step-*.json"))]
    visible = [m for step in steps for m in step["messages"]]
    assert history[-len(visible):] == visible
    n = spec["after"]
    prefix = history[:-len(visible)] + [m for step in steps[:n] for m in step["messages"]]
    patch = (path / f"patch-{n:02}.bin").read_bytes() if n else start_patch
    budget = study.P["initial" if path.name == "initial" else "review"]
    left = {"turns":budget["turns"]-n, "seconds":budget["seconds"]-(steps[n-1]["elapsed"] if n else 0),
            "tokens":budget["output_tokens"]-sum(step["completion"] for step in steps[:n])}
    assert all(v>0 for v in left.values())
    return prefix,patch,left,session["task"]


def files_for_seal():
    return ["pivots.json","METHOD.md","experiment.py","../review/seal.json"]


def freeze(source):
    study.verify()
    originals={p.parent.relative_to(source).as_posix() for p in source.glob("*/*/grade.json") if not study.read(p)["pass"]}
    assert originals=={s["id"] for s in PIVOTS} and len(PIVOTS)==len(originals)
    starts={}
    for spec in PIVOTS:
        key=spec["id"]
        assert key.rsplit("-",1)[0]==spec["match"].rsplit("-",1)[0]
        assert study.read(source/spec["match"]/"grade.json")["pass"]
        history,patch,budget,_=checkpoint(source,spec)
        starts[key]={"history":checksum(history),"patch":digest(patch),"remaining":budget}
    return {"files":{f:digest((HERE/f).read_bytes().replace(b"\r\n",b"\n")) for f in files_for_seal()},"starts":starts}


def replay(source, spec, arm, rep, out):
    prefix,patch,budget,task_id=checkpoint(source,spec)
    task=TASKS[task_id]
    folder=out/spec["id"]/str(rep)/arm
    folder.mkdir(parents=True,exist_ok=True)
    label=f"{spec['id'].replace('/','-')}-{rep}-{arm}"
    original=study.read(source/spec["id"]/"grade.json")
    if not (folder/"submitted.json").exists():
        client,s=environment.create(label)
        try:
            environment.setup(s,task)
            msg=BASE_CUE + (" "+spec["cue"] if arm=="cue" else "")
            # A separate user message retains every byte of the archived visible prefix.
            messages=prefix+[{"role":"user","content":msg}]
            turns=spent=0
            elapsed=0.
            stopped=None
            for step_path in sorted(folder.glob("step-*.json")):
                step=study.read(step_path); messages.extend(step["messages"])
                turns+=1;spent+=step["completion"];elapsed=step["elapsed"];stopped=step["stop"]
            work=(folder/f"patch-{turns:02}.bin").read_bytes() if turns else patch
            environment.apply(s,work)
            if digest(environment.capture(s))!=digest(work): raise RuntimeError("Restored checkout differs from archived patch")
            started=time.monotonic()
            until=started+budget["seconds"]-elapsed
            while not stopped and turns<budget["turns"] and spent<budget["tokens"] and time.monotonic()<until:
                n=turns+1
                rawpath=folder/f"turn-{n:02}.json"
                if rawpath.exists(): raw=study.read(rawpath)
                else:
                    raw=study.infer(messages,budget["tokens"]-spent,until)
                    if raw is None:break
                    environment.save(rawpath,raw)
                if str(raw.get("model","")).lower()!="qwen/qwen4-35b-a3b" or str(raw.get("provider","")).lower()!="primeintellect":
                    raise RuntimeError("Unexpected serving route in receipt")
                m=raw["choices"][0]["message"]
                calls=m.get("tool_calls") or []
                delta=[{k:v for k,v in m.items() if k in {"role","content","tool_calls"}}]
                if calls:
                    values,done=study.actions(s,calls)
                    for tc,val in zip(calls,values):
                        delta.append({"role":"tool","tool_call_id":tc["id"],"content":json.dumps(val,ensure_ascii=True)[:12200]})
                    if done:stopped="finish"
                else:delta.append({"role":"user","content":"Use the available tools. Submit completed work with finish."})
                used=raw["usage"]["completion_tokens"]
                work=environment.capture(s)
                (folder/f"patch-{n:02}.bin").write_bytes(work)
                environment.save(folder/f"step-{n:02}.json",{"messages":delta,"completion":used,"elapsed":elapsed+time.monotonic()-started,"stop":stopped})
                turns=n;spent+=used;messages.extend(delta)
            if not stopped:
                stopped="turn_limit" if turns>=budget["turns"] else ("token_limit" if spent>=budget["tokens"] else "time_limit")
            (folder/"submission.patch").write_bytes(work)
            environment.save(folder/"submitted.json",{"prefix":checksum(prefix),"starting_patch":digest(patch),
                "original_final":original["sha256"],"task":task_id,"id":spec["id"],"arm":arm,"rep":rep,"after":spec["after"],
                "remaining":budget,"turns":turns,"spent":spent,"stop":stopped,"final":digest(work)})
        finally:client.delete(s)
    if not (folder/"grade.json").exists():
        client,judge=environment.create(label+"-grade")
        try:
            environment.setup(judge,task)
            row=environment.grade(judge,task,(folder/"submission.patch").read_bytes())
            environment.save(folder/"grade.json",row)
        finally:client.delete(judge)


def jobs():
    rng=random.Random(SEED)
    schedule=[]
    for rep in range(1,REPS+1):
        items=list(PIVOTS);rng.shuffle(items)
        for spec in items:
            arms=list(ARMS);rng.shuffle(arms)
            schedule.extend((spec,a,rep) for a in arms)
    return schedule


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["freeze","run"])
    parser.add_argument("source",type=Path);parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args()
    seal=freeze(args.source)
    sealed=HERE/"seal.json"
    if args.mode=="freeze":
        if sealed.exists() and study.read(sealed)!=seal:raise RuntimeError("Conflicting prior freeze")
        environment.save(sealed,seal);return
    assert study.read(sealed)==seal
    def one(job):
        spec,a,rep=job
        folder=args.output/spec["id"]/str(rep)/a
        for retry in range(3):
            try:
                replay(args.source,spec,a,rep,args.output)
                g=study.read(folder/"grade.json")
                print(spec["id"],rep,a,g["pass"],flush=True);return
            except Exception as e:
                folder.mkdir(parents=True,exist_ok=True)
                environment.save(folder/f"infra-{time.time_ns()}.json",{"type":type(e).__name__,"message":str(e)[-1200:]})
                if retry==2 or any(q in str(e) for q in ("HTTP 401","HTTP 402","HTTP 403","Unexpected serving","Restored checkout")):raise
                time.sleep(2**retry)
    with ThreadPoolExecutor(args.workers) as pool:
        futures=[pool.submit(one,job) for job in jobs()]
        for f in as_completed(futures):
            try:f.result()
            except Exception as e:
                print("Infrastructure:",str(e)[-350:],flush=True)
                if any(q in str(e) for q in ("HTTP 401","HTTP 402","HTTP 403","Unexpected serving","Restored checkout")):
                    for other in futures:other.cancel()
                    raise

if __name__=="__main__":main()
