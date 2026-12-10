"""Replay observable artifacts only. Keep prompts, collection manifests and receipts private."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.request import Request, urlopen


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=True, sort_keys=True).encode()).hexdigest()


def run(root, mode):
    spec = read(root/"protocol.json")
    sources, contracts = (read(root/name) for name in ("sources.json","contracts.json"))
    from_recovery=mode in ("recovered-partial","witness")
    parent=root/"replay-interruption" if from_recovery else root
    rows = read(parent/"grades.json")
    out = root/("replay-"+mode)
    raw = out/"raw"
    raw.mkdir(parents=True,exist_ok=True)
    for name in ("sources.json","contracts.json","grade.cjs"):
        shutil.copy(root/name,out/name)
    picks = {}
    for row in sorted(rows,key=lambda r:Path(r["file"]).stem):
        parts=Path(row["file"]).stem.split("-")
        i, rep = map(int,parts[:2])
        response = read(parent/"raw"/row["file"])
        choice = response["choices"][0]
        content = choice["message"]["content"] or ""
        if mode=="interruption" and choice["finish_reason"]=="length":
            category = "fragment" if content else "no-delivery"
            key = (i,category)
            if key in picks:
                continue
            cue = ("Complete the smallest working version of the requested module first. Keep documentation short."
                   if not content else
                   "Resume from the incomplete implementation. Return a whole working module before adding examples or documentation.")
        elif mode=="syntax" and choice["finish_reason"]=="stop" and not row["pass"] and content:
            lines=content.strip().split("\n")
            code="\n".join(lines[1:-1]) if lines[0].startswith("```") and lines[-1]=="```" else content
            check=subprocess.run(["node","--input-type=module","--check"],input=code,
                                 text=True,encoding="utf8",capture_output=True)
            if check.returncode==0:
                continue
            key=(i,rep)
            category="non-parsing-module"
            cue="The JavaScript parser returned this diagnostic for your submitted module:\n"+"\n".join(check.stderr.splitlines()[:5])
        elif (mode=="semantic" or from_recovery) and choice["finish_reason"]=="stop" and all(row["tests"][:2]) and not row["pass"]:
            category = "partial"
            if sum(k[0]==i for k in picks)>=2:
                continue
            key=(i,rep)
            cue = contracts[i]["cue"]
            if mode=="witness":
                check=read(root/"replay-witness-probe"/"grades.json")
                assert len(check)==1 and check[0]["file"]==row["file"] and check[0]["tests"]==[True,False]
                cue=("I ran your submitted module. This comparison returned false: "
                     "JSON.stringify([...windows([10,20,30,40,50],1,{step:2,partial:true})]) "
                     "=== JSON.stringify([[10],[30],[50]]).")
        else:
            continue
        picks[key]=(i,rep,category,content,cue,parts)
    jobs=[]
    for i,rep,cat,content,cue,parts in picks.values():
        s=sources[i]
        base=[{"role":"system","content":"You maintain a JavaScript library. Return only the complete revised index.js ESM source. Preserve its other public behavior."},
              {"role":"user","content":f"Repository: {s['repo']} at {s['sha']}\nChange requested: {contracts[i]['issue']}\nCurrent index.js:\n{s['source']}"}]
        if from_recovery:
            ancestor=read(root/"raw"/f"{i}-{rep}.json")["choices"][0]["message"].get("content")
            if ancestor:
                base.append({"role":"assistant","content":ancestor})
            assert parts[2]=="budget"
            base.append({"role":"user","content":"The previous response reached its generation limit. Return the complete revised ESM module."})
            prior=next(x for x in read(parent/"manifest.json") if x["id"]=="-".join(parts))
            assert digest(base)==prior["context"]
        if content:
            base.append({"role":"assistant","content":content})
        neutral=("The previous response reached its generation limit. Return the complete revised ESM module."
                 if mode=="interruption" else "Review the submitted module against the original contract and return the complete revised ESM module. Preserve working behavior.")
        for arm in (["control","cue","budget"] if mode=="interruption" else ["control","cue"]):
            messages=base+[{"role":"user","content":neutral+(" "+cue if arm=="cue" else "")}]
            budget=spec["max_tokens"]*(2 if arm=="budget" or from_recovery else 1)
            for repeat in (1,2):
                jobs.append((f"{i}-{rep}-{arm}-{repeat}",messages,budget,cat))
    manifest=[dict(id=k,context=digest(messages),budget=b,category=cat) for k,messages,b,cat in jobs]
    plan=out/"manifest.json"
    if plan.exists() and read(plan)!=manifest:
        raise ValueError("Inputs changed after freeze")
    plan.write_text(json.dumps(manifest,indent=2))
    def call(job):
        key,messages,budget,_=job
        target=raw/(key+".json")
        if target.exists():
            return
        body={k:spec[k] for k in ("model","temperature","reasoning_effort")}
        body.update(max_tokens=budget,messages=messages)
        req=Request(spec["route"],json.dumps(body).encode(),headers={"Authorization":"Bearer "+os.environ["HF_TOKEN"],"Content-Type":"application/json"})
        for attempt in range(4):
            try:
                with urlopen(req,timeout=300) as stream:
                    res=json.load(stream)
                break
            except OSError as error:
                if attempt==3 or getattr(error,"code",None) in (400,401,402,403):
                    raise
                time.sleep(2**attempt)
        assert res["model"].lower()=="qwen/qwen4-35b-a3b" and res["provider"].lower()=="primeintellect"
        temp=target.with_suffix(".tmp")
        temp.write_text(json.dumps(res,ensure_ascii=True))
        temp.replace(target)
        print(key,flush=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(call,sorted(jobs,key=lambda x:hashlib.sha256(x[0].encode()).digest())))
    subprocess.run(["node","grade.cjs","score"],cwd=out,stdout=subprocess.DEVNULL,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("mode",choices=["semantic","interruption","syntax","recovered-partial","witness"])
    args=parser.parse_args()
    run(args.root,args.mode)
