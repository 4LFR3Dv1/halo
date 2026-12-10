"""Verify the transfer scores and report repair selection and preservation separately."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
from job import DATA,HERE


def collect(job_id,rev,dest):
    api=HfApi()
    j=api.inspect_job(job_id=job_id,namespace=DATA.split("/")[0])
    assert j.status.stage=="COMPLETED"
    results=api.dataset_info(DATA).sha
    path=Path(hf_hub_download(DATA,"review-results/"+rev+".json",repo_type="dataset",revision=results))
    raw=json.loads(path.read_text())
    cfg=json.loads((HERE/"transfer.json").read_text())
    assert [(r["id"],r["yes"],r["bits"]) for r in raw["cases"]]==[(r["id"],r["yes"],r["bits"]) for r in cfg]
    dest.mkdir(exist_ok=True,parents=True)
    (dest/"transfer-results.json").write_bytes(path.read_bytes())
    stages={}
    for arm,score in raw["scores"].items():
        yes=[yes>no for no,yes in score["answers"]]
        valid=sum(y and r["yes"] for y,r in zip(yes,cfg,strict=True))
        invalid=sum(not y and not r["yes"] for y,r in zip(yes,cfg,strict=True))
        assert valid+invalid==score["binary_correct"]
        stages[arm]={"approve_valid":valid,"reject_faulty":invalid,"choice":valid+invalid,
                     "unrestricted":score["greedy_correct"],"n":len(yes)}
    start=datetime.fromisoformat(str(j.started_at));end=datetime.fromisoformat(str(j.finished_at))
    summary={"job":job_id,"input":rev,"result_revision":results,"seconds":(end-start).total_seconds(),"scores":stages}
    (HERE/"review-receipt.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("job_id");p.add_argument("revision");p.add_argument("dest",type=Path)
    a=p.parse_args();collect(a.job_id,a.revision,a.dest)
