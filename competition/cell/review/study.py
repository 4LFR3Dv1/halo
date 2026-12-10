"""Run and resume paired revision sessions. Raw provider evidence stays in the private lab."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from environment import BASE, REPO, ROOT, LEGACY, apply, call, capture, create, grade, save, setup

P = json.loads((ROOT / "protocol.json").read_text())
TASKS = json.loads((ROOT / "tasks.json").read_text(encoding="utf8"))


def spec(name, description, required, **kwargs):
    types = {"s":{"type":"string"}, "i":{"type":"integer"}, "a":{"type":"array","items":{"type":"string"}}}
    props = {k:types[v] for k,v in kwargs.items()}
    return {"type":"function","function":{"name":name,"description":description,"parameters":{
        "type":"object","properties":props,"required":required.split(),"additionalProperties":False}}}


TOOLS = [
    spec("files","List paths, optionally filtered by substring.","",match="s"),
    spec("find","Search tracked files by literal text; optional path glob.","text",text="s",glob="s"),
    spec("read","Read numbered lines (1-based).","path",path="s",start="i",lines="i"),
    spec("replace","Replace exactly one occurrence of an exact substring.","path old new",path="s",old="s",new="s"),
    spec("write","Write a complete text file.","path text",path="s",text="s"),
    spec("pytest","Run pytest paths or node IDs in the checkout.","paths",paths="a",k="s"),
    spec("diff","Read the working diff of tracked files.",""),
    spec("finish","Submit the working tree. Supply a short summary.","summary",summary="s"),
]


def infer(messages, budget, until):
    params = dict(model=P["model"], reasoning_effort=P["effort"], temperature=P["temperature"],
                  messages=messages, tools=TOOLS, max_tokens=min(budget,P["per_request"]))
    req = urllib.request.Request(P["route"], data=json.dumps(params).encode(),
        headers={"Authorization":"Bearer "+os.environ["HF_TOKEN"],"Content-Type":"application/json"})
    for retry in range(4):
        try:
            with urllib.request.urlopen(req,timeout=max(1,min(260,until-time.monotonic()))) as response:
                raw = json.load(response)
            if not raw.get("choices") or not raw.get("usage"):
                raise RuntimeError("incomplete inference receipt")
            return raw
        except urllib.error.HTTPError as e:
            if e.code not in (429,500,502,503,504) or retry==3:
                raise RuntimeError("HF router HTTP "+str(e.code)+" "+e.read(400).decode(errors="replace")) from e
            time.sleep(min(2**(retry+1),max(0,until-time.monotonic())))
            if time.monotonic()>=until: return None


def actions(s, raw_calls):
    outputs = [None] * len(raw_calls)
    batch, indexes = [], []
    finished = False
    for i, tc in enumerate(raw_calls):
        f = tc["function"]
        try:
            arg = json.loads(f["arguments"])
            if i >= P["max_tools_per_turn"] or finished:
                raise ValueError("Action limit reached or already finished")
            if f["name"]=="finish":
                finished=True
                outputs[i]="submitted"
            elif f["name"] in {tool["function"]["name"] for tool in TOOLS}:
                batch.append({**arg,"op":f["name"]})
                indexes.append(i)
            else: raise ValueError("Unknown tool")
        except (KeyError, ValueError, TypeError) as e:
            outputs[i]={"error":str(e)[:200]}
    if batch:
        s.fs.upload_file(json.dumps(batch).encode(),BASE+"/actions.json")
        r=call(s,"../env/bin/python ../tools.py ../actions.json",cwd=REPO,timeout=235)
        if r["exit"]: raise RuntimeError("Tool transport "+r["output"][-300:])
        values=json.loads(r["output"])
        if len(values)!=len(batch): raise RuntimeError("Missing tool response")
        for i,val in zip(indexes,values): outputs[i]=val
    return outputs,finished


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def trajectory(task, arm, out, initial=None):
    out.mkdir(exist_ok=True,parents=True)
    final=out/"submitted.json"
    if final.exists(): return
    c,s=create(out.parent.name+"-"+arm)
    try:
        setup(s,task)
        if initial:
            messages=read(initial/"history.json")+[{"role":"user","content":P[arm]}]
            initial_patch=(initial/"submission.patch").read_bytes()
        else:
            messages=[{"role":"system","content":P["system"]},{"role":"user","content":
                f"Repository: {task['repo']}\nIssue: {task['issue']}\nPublic regression suite: {task['suite']}"}]
            initial_patch=b""
        key=hashlib.sha256(json.dumps(messages,ensure_ascii=True).encode()).hexdigest()
        limits=P["review" if initial else "initial"]
        turns=spent=elapsed=0
        stop=None
        seen=sorted(out.glob("step-*.json"))
        # Each committed observation has a matching patch. If an inference was
        # already recorded but its tools were interrupted, replay tools on that snapshot.
        for f in seen:
            step=read(f)
            messages.extend(step["messages"])
            turns+=1
            spent+=step["completion"]
            elapsed=step["elapsed"]
            stop=step["stop"]
        work=(out/f"patch-{turns:02}.bin").read_bytes() if turns else initial_patch
        apply(s,work)
        start=time.monotonic()
        until=start+limits["seconds"]-elapsed
        while not stop and turns<limits["turns"] and spent<limits["output_tokens"] and time.monotonic()<until:
            turn=turns+1
            raw_file=out/f"turn-{turn:02}.json"
            if raw_file.exists(): raw=read(raw_file)
            else:
                raw=infer(messages,limits["output_tokens"]-spent,until)
                if raw is None: break
                save(raw_file,raw)
            msg=raw["choices"][0]["message"]
            calls=msg.get("tool_calls") or []
            assistant={k:v for k,v in msg.items() if k in {"role","content","tool_calls"}}
            delta=[assistant]
            if calls:
                vals,finished=actions(s,calls)
                for tc,v in zip(calls,vals):
                    delta.append({"role":"tool","tool_call_id":tc["id"],"content":json.dumps(v,ensure_ascii=True)[:12200]})
                if finished: stop="finish"
            else:
                delta.append({"role":"user","content":"Use the available tools. Submit completed work with finish."})
            used=raw["usage"]["completion_tokens"]
            work=capture(s)
            (out/f"patch-{turn:02}.bin").write_bytes(work)
            save(out/f"step-{turn:02}.json",{"messages":delta,"completion":used,"elapsed":elapsed+time.monotonic()-start,"stop":stop})
            messages.extend(delta)
            turns=turn
            spent+=used
        if not stop:
            stop="turn_limit" if turns>=limits["turns"] else ("token_limit" if spent>=limits["output_tokens"] else "time_limit")
        (out/"submission.patch").write_bytes(work)
        save(out/"history.json",messages)
        save(final,{"arm":arm,"task":task["id"],"stop":stop,"turns":turns,"completion_tokens":spent,
                    "bytes":len(work),"starting_patch":hashlib.sha256(initial_patch).hexdigest(),"starting_history":key,
                    "parent_history":hashlib.sha256((initial/"history.json").read_bytes()).hexdigest() if initial else None})
    finally: c.delete(s)


def scored(task, arm, out):
    if (out/"grade.json").exists(): return
    c,s=create(out.parent.name+"-grade-"+arm)
    try:
        setup(s,task)
        row=grade(s,task,(out/"submission.patch").read_bytes())
        save(out/"grade.json",row)
    finally: c.delete(s)


def pair(task,rep,root):
    folder=root/f"{task['id']}-{rep}"
    initial=folder/"initial"
    arms=["initial"]+(["control","intervention"] if rep%2 else ["intervention","control"])
    for arm in arms:
        if arm!="initial" and (initial/"submission.patch").stat().st_size==0: break
        out=folder/arm
        for retry in range(3):
            try:
                trajectory(task,arm,out,initial if arm!="initial" else None)
                scored(task,arm,out)
                print(folder.name,arm,read(out/"submitted.json")["stop"],flush=True)
                break
            except Exception as e:
                out.mkdir(parents=True,exist_ok=True)
                save(out/f"infra-{time.time_ns()}.json",{"type":type(e).__name__,"message":str(e)[-1500:]})
                if any(x in str(e) for x in ["HTTP 402","HTTP 401","HTTP 403"]) or retry==2: raise
                time.sleep(2**retry)


def verify():
    for name,digest in read(ROOT/"seal.json").items():
        if hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=digest:
            raise RuntimeError("Seal mismatch: "+name)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["pilot","remaining"])
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    verify()
    if args.stage=="remaining":
        from report import technical_gate
        if not technical_gate(args.output,TASKS[:6])["ready"]: raise SystemExit("Pilot technical gate pending")
    tasks=TASKS[:6] if args.stage=="pilot" else TASKS[6:]
    with ThreadPoolExecutor(args.workers) as pool:
        jobs=[pool.submit(pair,t,rep,args.output) for rep in range(1,5) for t in tasks]
        for job in as_completed(jobs):
            try: job.result()
            except Exception as e:
                print("Infrastructure:",str(e)[-450:],flush=True)
                if any(x in str(e) for x in ["HTTP 402","HTTP 401","HTTP 403"]):
                    for other in jobs: other.cancel()
                    raise
