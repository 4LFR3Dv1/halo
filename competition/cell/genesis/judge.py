"""Rerun repository suites on localized replacements in disposable CPU jobs."""
import base64
import gzip
import json
from pathlib import Path
import shlex
import sys

HERE=Path(__file__).resolve().parent
SETUP=r"""set -eu
mkdir -p /tmp/grade
cd /tmp/grade
node -e 'require("fs").writeFileSync("cases.json",require("zlib").gunzipSync(Buffer.from(process.env.CELL_CASES,"base64")))'
unset CELL_CASES
git init -q repo
cd repo
git fetch -q --depth=512 "https://github.com/$CELL_REPO.git" "$CELL_PIN"
cat >/tmp/patch.cjs <<'JS'
const fs=require("node:fs");
const row=JSON.parse(fs.readFileSync("../cases.json"))[process.argv[2]];
const lines=fs.readFileSync(row.file,"utf8").match(/[^\n]*\n|[^\n]+$/g)||[];
const prefix=lines.slice(0,row.start).join("");
const suffix=lines.slice(row.end).join("");
fs.writeFileSync(row.file,prefix+row.body+suffix);
JS
cat >/tmp/test.cjs <<'JS'
const {run}=require("node:test");
const {resolve}=require("node:path");
const stream=run({files:process.argv.slice(2).map(x=>resolve(x)),isolation:"process"});
const stats={tests:0,passed:0,failures:0,assertions:0,outcomes:[]};
stream.on("data",({type,data})=>{
  if(type==="test:pass" && data.details?.type!=="suite"){stats.tests++;stats.passed++;stats.outcomes.push([data.name,true]);}
  if(type==="test:fail" && data.details?.type!=="suite"){
    stats.tests++;stats.failures++;stats.outcomes.push([data.name,false]);
    if(data.details.error?.cause?.code==="ERR_ASSERTION")stats.assertions++;
  }
});
stream.on("end",()=>console.log(JSON.stringify(stats)));
JS
prev=''
"""


def submit(lab,stage,attempt_file=None,backend="daytona",*,seal_path=None,pins_path=None):
    root=lab/"genesis"
    rows=json.loads((root/f"{stage}.json").read_text(encoding="utf8"))
    seal=json.loads(Path(seal_path or HERE/"seal.json").read_text())
    import hashlib
    assert hashlib.sha256((root/f"{stage}.json").read_bytes()).hexdigest()==seal[stage]["sha256"]
    attempts=[] if attempt_file=="controls" else json.loads((root/(attempt_file or f"{stage}-attempts.json")).read_text(encoding="utf8"))
    if attempt_file!="controls":
        subset={a["id"] for a in attempts}
        rows=[r for r in rows if r["id"] in subset]
    name=Path(attempt_file).stem if attempt_file else stage
    pins=json.loads(Path(pins_path or HERE.parent/"specialization"/"pool-receipt.json").read_text())["revisions"]
    shards=[]
    batch=3 if backend=="daytona" else 6
    for i in range(0,len(rows),batch):
        group=rows[i:i+batch]
        repo=group[0]["repo"]
        payload={}
        script=SETUP
        for r in group:
            sha=r["id"]
            tests=" ".join(shlex.quote(p) for p in r["tests"] if p.endswith(".js"))
            script+=f"""
git checkout -q -f --detach {sha}
"""
            if repo=="ramda/ramda":
                script+="""
lock=$(git rev-parse HEAD:package-lock.json)
if [ "$prev" != "$lock" ]; then
  npm ci --ignore-scripts --legacy-peer-deps --no-audit --no-fund --loglevel=error >/tmp/install.log 2>&1
  prev="$lock"
fi
"""
            variants=[dict(variant="reference",source=r["answer"]),
                      dict(variant="previous",source=r["previous"])]
            variants.extend(a for a in attempts if a["id"]==sha)
            for a in variants:
                key=sha+"_"+a["variant"]
                body=a["source"]
                if a["variant"] not in ("reference","previous") and (not body.strip() or not a.get("stopped",True)):
                    body="/* incomplete */ !"
                payload[key]={k:r[k] for k in ("start","end","file")} | {"body":body}
                assert all(c.isalnum() or c in "_-" for c in key)
                cmd=(f"env BABEL_ENV=cjs ./node_modules/.bin/mocha --require @babel/register --reporter json {tests}"
                     if repo=="ramda/ramda" else f"node /tmp/test.cjs {tests}")
                script+=f"""
git restore --worktree -- {shlex.quote(r['file'])}
node /tmp/patch.cjs {key}
timeout 35 {cmd} > /tmp/report.json 2>/tmp/report.err || true
node -e 'const f=require("fs").readFileSync("/tmp/report.json","utf8");let x=null;try{{const j=JSON.parse(f);const s=j.stats||j;const fails=j.failures||[];const outcomes=j.outcomes||[...(j.passes||[]).map(t=>[t.fullTitle,true]),...fails.map(t=>[t.fullTitle,false])];x=[s.tests,s.passes??s.passed,s.failures,Number.isInteger(j.assertions)?j.assertions:fails.filter(e=>/Assertion|expected|not equal/i.test(e.err?.stack||"")).length,outcomes];}}catch{{}};console.log("CELL_SCORE",process.argv[1],JSON.stringify(x));' {key}
"""
        serialized=base64.b64encode(gzip.compress(json.dumps(payload).encode())).decode()
        env=dict(CELL_REPO=repo,CELL_PIN=pins[repo],CELL_CASES=serialized)
        shards.append((script,env,list(payload)))
    if backend=="daytona":
        from daytona_judge import run
        result=run(root,name,shards,parse_scores)
        print("Daytona",name,len(result),flush=True)
        return
    from huggingface_hub import HfApi
    api=HfApi()
    jobs=[]
    for script,env,keys in shards:
        job=api.run_job(image="node:22-bookworm",command=["bash","-lc",script],flavor="cpu-basic",env=env,
                        timeout="30m",scheduling_timeout="45m",attempts=1,name="cell-genesis-judge")
        jobs.append(dict(id=job.id,keys=keys))
        print(job.id,flush=True)
    (HERE/f"judge-{name}.json").write_text(json.dumps(jobs,indent=2)+"\n")


def parse_scores(lines,keys):
    found={}
    for line in lines:
        if line.startswith("CELL_SCORE "):
            _,key,data=line.split(" ",2)
            if key in found:
                raise ValueError(f"Duplicate judge output: {key}")
            found[key]=json.loads(data)
    assert set(found)==set(keys)
    return found


def collect(lab,name):
    from huggingface_hub import HfApi
    jobs=json.loads((HERE/f"judge-{name}.json").read_text())
    api=HfApi()
    scores={}
    for j in jobs:
        job=api.inspect_job(job_id=j["id"])
        if job.status.stage!="COMPLETED":
            raise RuntimeError(f"{job.id}: {job.status.stage}")
        scores.update(parse_scores(api.fetch_job_logs(job_id=job.id,follow=False),j["keys"]))
    (lab/"genesis"/f"{name}-scores.json").write_text(json.dumps(scores,indent=2)+"\n")
    print(name,len(scores))


if __name__=="__main__":
    lab=Path(sys.argv[1])
    if sys.argv[2]=="collect":
        collect(lab,sys.argv[3])
    else:
        args=[arg for arg in sys.argv[2:] if arg!="--hf"]
        submit(lab,*args,backend="hf" if "--hf" in sys.argv[2:] else "daytona")
