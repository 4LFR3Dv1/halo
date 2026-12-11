"""Verify real source-only maintenance changes against their accompanying tests on an isolated CPU."""
import json
from pathlib import Path
import shlex
import sys
from huggingface_hub import HfApi

HERE=Path(__file__).resolve().parent


def submit(lab,offset=0):
    rows=json.loads((lab/"maintenance-history"/"tasks.json").read_text())
    selected=[r for r in rows if r["repo"]=="ramda/ramda"][offset:offset+16]
    assert selected
    pin=json.loads((HERE/"pool-receipt.json").read_text())["revisions"]["ramda/ramda"]
    script=r"""set -eu
git init -q /tmp/repo
cd /tmp/repo
git fetch -q --depth=512 https://github.com/ramda/ramda.git "$START"
git checkout -q --detach "$START"
prev=''
run_tests() {
  timeout 75 env BABEL_ENV=cjs ./node_modules/.bin/mocha --require @babel/register --reporter json "$@" > /tmp/mocha.json 2>/tmp/mocha.err || true
  node -e 'try { const r=JSON.parse(require("fs").readFileSync("/tmp/mocha.json")); console.log(JSON.stringify({tests:r.stats.tests,pass:r.stats.passes,fail:r.stats.failures,assertions:r.failures.filter(f=>/Assertion|expected|not equal/i.test([f.err.name,f.err.message,f.err.stack].join(" "))).map(f=>f.fullTitle)})); } catch { console.log("null"); }'
}
"""
    for r in selected:
        sha=r["commit"]
        quote=lambda names:" ".join(map(shlex.quote,names))
        script+=f"""
git checkout -q -f --detach {sha}
lock=$(git rev-parse HEAD:package-lock.json 2>/dev/null || true)
if [ -z "$lock" ]; then echo 'CELL_SKIP {sha} no-lock'; else
if [ "$prev" != "$lock" ]; then
  if npm ci --ignore-scripts --legacy-peer-deps --no-audit --no-fund --loglevel=error >/tmp/install.log 2>&1; then prev="$lock"; else prev=''; fi
fi
if [ "$prev" = "$lock" ]; then
  green=$(run_tests {quote(r["tests"])})
  if git restore --source={r['parent']} --worktree -- {quote(r["source"])}; then
    red=$(run_tests {quote(r["tests"])})
    echo 'CELL_PAIR {sha}' "$green" "$red"
  else echo 'CELL_SKIP {sha} parent-restore'; fi
else echo 'CELL_SKIP {sha} install'; fi
fi
"""
    api=HfApi()
    j=api.run_job(image="node:22-bookworm",command=["bash","-lc",script],env={"START":pin},
                  flavor="cpu-basic",timeout="40m",scheduling_timeout="60m",attempts=1,name="cell-maintenance-red-green")
    (HERE/("pool-job"+(f"-{offset}" if offset else "")+".json")).write_text(json.dumps(dict(job=j.id,commits=[r["commit"] for r in selected]),indent=2)+"\n")
    print(j.id)


def collect(offset=0):
    suffix=f"-{offset}" if offset else ""
    item=json.loads((HERE/("pool-job"+suffix+".json")).read_text())
    api=HfApi()
    job=api.inspect_job(job_id=item["job"])
    assert job.status.stage=="COMPLETED",job.status.stage
    rows={}
    for line in api.fetch_job_logs(job_id=job.id,follow=False):
        if line.startswith("CELL_SKIP "):
            _,sha,why=line.split()
            rows[sha]=dict(qualified=False,reason=why)
        if line.startswith("CELL_PAIR "):
            _,sha,raw=line.split(" ",2)
            decoder=json.JSONDecoder()
            green,n=decoder.raw_decode(raw)
            red=decoder.decode(raw[n:].strip())
            ok=bool(green and red and green["tests"]==red["tests"] and green["tests"]>0 and green["fail"]==0
                    and red["fail"]>0 and red["assertions"])
            rows[sha]=dict(qualified=ok,reference=green,parent_with_tests=red)
    assert set(rows)==set(item["commits"])
    (HERE/("pool-qualification"+suffix+".json")).write_text(json.dumps(dict(job=job.id,seconds=job.durations.running_secs,rows=rows),indent=2)+"\n")
    print("verified",sum(r["qualified"] for r in rows.values()),"/",len(rows))


if __name__=="__main__":
    if sys.argv[1]=="collect":
        collect(int(sys.argv[2]) if len(sys.argv)>2 else 0)
    else:
        submit(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 0)
