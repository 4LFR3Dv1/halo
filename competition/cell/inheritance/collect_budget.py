"""Verify the sensitivity readout locally and report paired performance using both input batteries."""
import hashlib
import json
from pathlib import Path
import sys
from huggingface_hub import HfApi,hf_hub_download
from reward import grade

HERE=Path(__file__).resolve().parent


def main(lab,jobid,rev):
    api=HfApi();repo="4lFREDv3/cell-structural-probe-dev01"
    job=api.inspect_job(job_id=jobid)
    assert job.status.stage=="COMPLETED" and job.environment["BUDGET"]==rev
    result_rev=api.dataset_info(repo).sha
    file=Path(hf_hub_download(repo,f"gen2-budget-results/{rev}/budget.json",repo_type="dataset",revision=result_rev))
    data=json.loads(file.read_text());target=lab/"generation-two"/"long-budget.json"
    target.write_bytes(file.read_bytes())
    scores={}
    tasks={r["id"]:r for r in json.loads((HERE/"tasks.json").read_text())}
    grids=json.loads((HERE/"stress-fixtures.json").read_text())
    assert len(data)==11
    for name,splits in data.items():
        scores[name]={}
        for split,rows in splits.items():
            assert {r["id"] for r in rows}=={k for k,t in tasks.items() if t["split"]==split}
            vals=[]
            for r in rows:
                t=tasks[r["id"]];assert grade(t,r["text"],r["stop"])["passed"]==r["passed"]
                extra=grade(dict(t,cases=grids[r["id"]]),r["text"],r["stop"])
                vals.append(dict(id=r["id"],main=r["passed"],stress=extra["passed"],stop=r["stop"],tokens=r["tokens"]))
            scores[name][split]={"solved":[v["id"] for v in vals if v["main"]==30],
                "both":[v["id"] for v in vals if v["main"]==30 and v["stress"]==48],"truncated":sum(not v["stop"] for v in vals),"rows":vals}
    out={"job":jobid,"rev":rev,"result":result_rev,"seconds":job.durations.running_secs,"sha256":hashlib.sha256(file.read_bytes()).hexdigest(),"arms":scores}
    (HERE/"budget-scores.json").write_text(json.dumps(out,indent=2)+"\n")
    print({k:{s:(len(v["solved"]),len(v["both"]),v["truncated"]) for s,v in a.items()} for k,a in scores.items()})


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
