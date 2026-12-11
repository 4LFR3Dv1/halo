"""Measure the hosted Qwen4 xHigh reference against frozen executable contracts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
from huggingface_hub import get_token

HERE=Path(__file__).resolve().parent
GEN=HERE.parent/"inheritance"
sys.path.insert(0,str(GEN))
from reward import grade

def run(lab, wording_check=False):
    tasks=[t for t in json.loads((GEN/"tasks.json").read_text()) if t["split"] in ("eval","probe_eval")]
    stress=json.loads((GEN/"stress-fixtures.json").read_text())
    if wording_check:
        tasks=[dict(t,variant=v) for t in tasks if t['id']=='unwind' for v in ('original','typed')]
    dest=lab/("ceiling-wording" if wording_check else "ceiling-xhigh")
    dest.mkdir(exist_ok=True)
    key=get_token()
    results=[]
    def generate(pair):
        row,rep=pair
        prompt=(f"Implement the entire JavaScript body of function run({row['args']}). "
                +row["issue"]+" Keep inputs unchanged. Return only the function body including its return statement. No wrappers or markdown.")
        attempts=[]
        if row.get('variant')=='typed':
            prompt+=' The argument s is a numeric side value, either -1 or +1.'
        for cap in (32768,65536):
            name=row['id']+('-'+row['variant'] if wording_check else '')
            file=dest/f"{name}-{rep}-{cap}.json"
            if not file.exists():
                payload=dict(model="Qwen/Qwen4-35B-A3B:primeintellect",temperature=.7,reasoning_effort="xhigh",
                             max_tokens=cap,messages=[{"role":"user","content":prompt}])
                req=urllib.request.Request("https://router.huggingface.co/v1/chat/completions",data=json.dumps(payload).encode(),
                        headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
                for retry in range(4):
                    try:
                        with urllib.request.urlopen(req,timeout=600) as r:
                            data=json.load(r)
                        if not data.get("choices"):
                            raise RuntimeError("Provider returned no choices")
                        break
                    except (OSError,TimeoutError,RuntimeError) as exc:
                        if getattr(exc,"code",None) in (400,401,402,403) or retry==3:
                            raise
                        time.sleep(2**retry)
                assert data["model"].lower()=="qwen/qwen4-35b-a3b" and data["provider"].lower()=="primeintellect"
                tmp=file.with_suffix(".tmp")
                tmp.write_text(json.dumps(data,ensure_ascii=True))
                tmp.replace(file)
            d=json.loads(file.read_text())
            ch=d["choices"][0]
            stopped=ch["finish_reason"]=="stop"
            answer=ch["message"].get("content") or ""
            attempts.append(dict(cap=cap,finish=ch["finish_reason"],tokens=d["usage"].get("completion_tokens"),
                 cost=d["usage"].get("cost"),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                 primary=grade(row,answer,stopped)["passed"],
                 stress=grade(dict(row,cases=stress[row["id"]]),answer,stopped)["passed"]))
            if ch["finish_reason"]!="length":
                break
        return dict(task=row["id"],variant=row.get('variant'),split=row["split"],rep=rep,attempts=attempts)
    with ThreadPoolExecutor(6) as pool:
        for r in pool.map(generate,[(t,k) for k in range(4) for t in tasks]):
            results.append(r)
            print(r["task"],r["rep"],r["attempts"][-1]["finish"],r["attempts"][-1]["primary"],flush=True)
    (HERE/("wording-results.json" if wording_check else "ceiling-results.json")).write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    run(Path(sys.argv[1]),'--wording' in sys.argv[2:])
