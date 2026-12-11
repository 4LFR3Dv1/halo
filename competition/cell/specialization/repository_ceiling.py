"""Evaluate four qualified real maintenance changes with private proposals and held-back tests."""
import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import urllib.request
from huggingface_hub import HfApi,get_token

HERE=Path(__file__).resolve().parent
ISSUES={
    "c5a0f9f0":"A chain transducer must flatten the complete sequence before finalizing its downstream transformer exactly once, including empty nested lists. Preserve early termination across nested chains and every public list behavior.",
    "94e864d0":"When the dropLastWhile transducer flushes buffered elements, preserve the downstream transformer's state. Finalize only at end of input. Honor early termination during a flush and continue to omit a trailing matching run.",
    "f64d990d":"For arrays and strings, a swap with either index outside the existing sequence must return an unchanged sequence, including an index equal to length. Preserve valid positive and negative indices and existing object behavior.",
    "5c8f6e6b":"once must call the wrapped function at most once even when the first call throws. Rethrow that same value on every later invocation, including falsy thrown values. Preserve successful return behavior, arity and receiver."
}


def run(lab, extracted=False):
    root=lab/"maintenance-history"
    local=root/"ramda--ramda"
    tasks=[r for r in json.loads((root/"tasks.json").read_text()) if r["commit"][:8] in ISSUES]
    verified=json.loads((HERE/"pool-qualification.json").read_text())["rows"]
    assert len(tasks)==4 and all(verified[r["commit"]]["qualified"] for r in tasks)
    dest=lab/"repo-ceiling"
    dest.mkdir(exist_ok=True)
    def show(rev,path):
        return subprocess.check_output(["git","-C",str(local),"show",rev+":"+path],encoding="utf8")
    def one(pair):
        row,rep=pair
        sha=row["commit"]
        file=row["source"][0]
        src=show(row["parent"],file)
        imports=re.findall(r"from ['\"](\./[^'\"]+)['\"]",src)
        helpers={}
        for rel in imports:
            dep=(Path(file).parent/rel).as_posix()
            helpers[dep]=show(row["parent"],dep)
        prompt=("Maintain the Ramda JavaScript library. "+ISSUES[sha[:8]]+"\n"
                +"Return only the complete revised "+file+".\nCurrent file:\n"+src
                +"\nRead-only imports from the same checkout:\n"+json.dumps(helpers))
        receipts=[]
        for cap in (32768,65536):
            filename=dest/f"{sha}-{rep}-{cap}.json"
            if not filename.exists():
                payload=dict(model="Qwen/Qwen4-35B-A3B:primeintellect",temperature=.7,reasoning_effort="xhigh",
                             max_tokens=cap,messages=[{"role":"user","content":prompt}])
                req=urllib.request.Request("https://router.huggingface.co/v1/chat/completions",data=json.dumps(payload).encode(),
                              headers={"Authorization":"Bearer "+get_token(),"Content-Type":"application/json"})
                for count in range(4):
                    try:
                        with urllib.request.urlopen(req,timeout=600) as resp:
                            d=json.load(resp)
                        assert d["choices"] and d["provider"].lower()=="primeintellect" and d["model"].lower()=="qwen/qwen4-35b-a3b"
                        break
                    except OSError as exc:
                        if count==3 or getattr(exc,"code",None) in (400,401,402,403):
                            raise
                        time.sleep(2**count)
                tmp=filename.with_suffix(".tmp")
                tmp.write_text(json.dumps(d,ensure_ascii=True))
                tmp.replace(filename)
            d=json.loads(filename.read_text())
            choice=d["choices"][0]
            receipts.append(dict(cap=cap,finish=choice["finish_reason"],cost=d["usage"].get("cost"),
                                 tokens=d["usage"]["completion_tokens"],sha256=hashlib.sha256(filename.read_bytes()).hexdigest()))
            if choice["finish_reason"]!="length":
                break
        content=(choice["message"].get("content") or "").strip()
        fenced=re.fullmatch(r"```(?:js|javascript)?\s*\n(.*?)\n```",content,flags=re.S|re.I)
        if fenced:
            content=fenced[1]
        elif extracted:
            # Evaluate transport separately. Never edit a line of proposed code or select by test score.
            blocks=re.findall(r"^```[^\n]*\n(.*?)^```[ \t]*$",content,flags=re.M|re.S)
            modules=[b for b in blocks if re.search(r"^export default\b",b,re.M)]
            if len(modules)==1:
                content=modules[0]
        if choice["finish_reason"]!="stop" or not content:
            content="/* incomplete response */ !"
        return sha,rep,content,dict(commit=sha,rep=rep,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                                   source_sha256=hashlib.sha256(content.encode()).hexdigest(),attempts=receipts)
    with ThreadPoolExecutor(5) as pool:
        outputs=list(pool.map(one,[(t,rep) for rep in range(4) for t in tasks]))
    bundle={sha+"-"+str(rep):code for sha,rep,code,rec in outputs}
    # Model-supplied files travel as private job data, never as shell program text.
    secret=base64.b64encode(gzip.compress(json.dumps(bundle).encode())).decode()
    pin=json.loads((HERE/"pool-receipt.json").read_text())["revisions"]["ramda/ramda"]
    cmd="""set -eu
mkdir -p /tmp/grading
cd /tmp/grading
node -e 'require("fs").writeFileSync("candidates.json",require("zlib").gunzipSync(Buffer.from(process.env.CANDIDATES,"base64")))'
unset CANDIDATES
git init -q repo
cd repo
git fetch -q --depth=512 https://github.com/ramda/ramda.git "$START"
prev=''
"""
    for t in tasks:
        sha=t["commit"]
        file=shlex.quote(t["source"][0])
        tests=" ".join(map(shlex.quote,t["tests"]))
        cmd+=f"""
git checkout -q -f --detach {sha}
lock=$(git rev-parse HEAD:package-lock.json)
if [ "$prev" != "$lock" ]; then npm ci --ignore-scripts --legacy-peer-deps --no-audit --no-fund --loglevel=error >/tmp/install.log 2>&1; prev="$lock"; fi
for rep in 0 1 2 3; do
  node -e 'require("fs").writeFileSync(process.argv[1],require("../candidates.json")[process.argv[2]])' {file} "{sha}-$rep"
  timeout 75 env BABEL_ENV=cjs ./node_modules/.bin/mocha --require @babel/register --reporter json {tests} >/tmp/report.json 2>/tmp/errors || true
  node -e 'let s=null;try{{s=JSON.parse(require("fs").readFileSync("/tmp/report.json")).stats;}}catch{{}};console.log("CELL_TEST",process.argv[1],JSON.stringify(s?[s.tests,s.passes,s.failures]:null));' "{sha}-$rep"
done
"""
    job=HfApi().run_job(image="node:22-bookworm",command=["bash","-lc",cmd],env={"START":pin},
                 secrets={"CANDIDATES":secret},flavor="cpu-basic",timeout="25m",scheduling_timeout="60m",attempts=1,name="cell-xhigh-repo-tests")
    stem='repo-extracted' if extracted else 'repo-ceiling'
    (HERE/(stem+'-job.json')).write_text(json.dumps(dict(job=job.id,receipts=[r[3] for r in outputs]),indent=2)+"\n")
    print(job.id)


def collect(extracted=False):
    stem='repo-extracted' if extracted else 'repo-ceiling'
    rec=json.loads((HERE/(stem+'-job.json')).read_text())
    api=HfApi()
    j=api.inspect_job(job_id=rec["job"])
    assert j.status.stage=="COMPLETED",j.status.stage
    refs=json.loads((HERE/"pool-qualification.json").read_text())["rows"]
    found={}
    for line in api.fetch_job_logs(job_id=j.id,follow=False):
        if line.startswith("CELL_TEST "):
            _,key,val=line.split(" ",2)
            found[key]=json.loads(val)
    assert len(found)==16
    for r in rec["receipts"]:
        out=found[r["commit"]+"-"+str(r["rep"])]
        r["suite"]=out
        ref=refs[r["commit"]]["reference"]
        r["pass"]=bool(out and out==[ref["tests"],ref["pass"],0])
    rec["cpu_seconds"]=j.durations.running_secs
    (HERE/(stem+'-results.json')).write_text(json.dumps(rec,indent=2)+"\n")
    print(sum(r["pass"] for r in rec["receipts"]),"/16")


if __name__=="__main__":
    if sys.argv[1]=="collect":
        collect('--extracted' in sys.argv[2:])
    else:
        run(Path(sys.argv[1]),'--extracted' in sys.argv[2:])
