"""Qualify the second history family on its actual node:test suites without third-party dependencies."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
from huggingface_hub import HfApi
from qualify_history import collect

HERE=Path(__file__).resolve().parent
REPO="simple-statistics/simple-statistics"


def submit(lab):
    base=lab/"maintenance-history"
    repo=base/REPO.replace("/","--")
    tasks=[]
    for r in json.loads((base/"tasks.json").read_text()):
        if r["repo"]!=REPO:
            continue
        paths=[p for p in r["tests"] if p.endswith(".js")]
        def show(p):
            return subprocess.run(["git","-C",str(repo),"show",r["commit"]+":"+p],capture_output=True,text=True).stdout
        if paths and all("node:test" in show(p) for p in paths) and not json.loads(show("package.json")).get("dependencies"):
            tasks.append((r,paths))
    pin=json.loads((HERE/"pool-receipt.json").read_text())["revisions"][REPO]
    script="""set -eu
git init -q /tmp/repo
cd /tmp/repo
git fetch -q --depth=512 https://github.com/simple-statistics/simple-statistics.git "$START"
cat > /tmp/runner.cjs <<'JS'
const {run}=require("node:test");
const {resolve}=require("node:path");
const stream=run({files:process.argv.slice(2).map(x=>resolve(x)), isolation:"process"});
const result={tests:0,pass:0,fail:0,assertions:[]};
stream.on("data",({type,data})=>{
  if(type==="test:pass" && data.details?.type!=="suite"){result.tests++;result.pass++;}
  if(type==="test:fail" && data.details?.type!=="suite"){
    result.tests++;result.fail++;
    const e=data.details.error;
    if(e?.cause?.code==="ERR_ASSERTION" || e?.cause?.name==="AssertionError")result.assertions.push(data.name);
  }
});
stream.on("end",()=>console.log(JSON.stringify(result)));
JS
"""
    for r,paths in tasks:
        sha=r["commit"]
        files=" ".join(map(shlex.quote,paths))
        src=" ".join(map(shlex.quote,r["source"]))
        script+=f"""
git checkout -q -f --detach {sha}
green=$(timeout 90 node /tmp/runner.cjs {files}) || green=null
if git restore --source={r['parent']} --worktree -- {src}; then
  red=$(timeout 90 node /tmp/runner.cjs {files}) || red=null
  echo 'CELL_PAIR {sha}' "$green" "$red"
else echo 'CELL_SKIP {sha} parent-restore'; fi
"""
    j=HfApi().run_job(image="node:22-bookworm",command=["bash","-lc",script],env={"START":pin},flavor="cpu-basic",
                      timeout="25m",scheduling_timeout="60m",attempts=1,name="cell-statistics-red-green")
    (HERE/"pool-job-statistics.json").write_text(json.dumps(dict(job=j.id,commits=[r["commit"] for r,_ in tasks]),indent=2)+"\n")
    print(j.id,len(tasks))


if __name__=="__main__":
    if sys.argv[1]=="collect":
        collect("statistics")
    else:
        submit(Path(sys.argv[1]))
