"""Collect only complete, hash-verified results from one exact input revision."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from huggingface_hub import HfApi, hf_hub_download
from job import DATA, HERE, REV


def collect(job_id, revision, destination):
    api=HfApi()
    job=api.inspect_job(job_id=job_id,namespace=DATA.split("/")[0])
    if job.status.stage!="COMPLETED":
        raise ValueError(job.status)
    evidence=api.dataset_info(DATA).sha
    def fetch(name):
        return Path(hf_hub_download(DATA,"results/"+revision+"/"+name,repo_type="dataset",revision=evidence))
    record=json.loads(fetch("result.json").read_text())
    destination.mkdir(parents=True,exist_ok=True)
    rows=record["test"]
    assert [{k:v for k,v in row.items() if k!="ids"} for row in json.loads((HERE/"probe.json").read_text())["eval"]]==rows
    scores={"ancestor":record["base"]}
    adapters={}
    for arm in ("structural","lora"):
        measured=record[arm]
        weight=fetch(arm+".safetensors")
        assert hashlib.sha256(weight.read_bytes()).hexdigest()==measured["sha256"]
        assert measured["identity_before"] and measured["identity_removed"] and measured["reload_matches"]
        shutil.copyfile(weight,destination/(arm+".safetensors"))
        adapters[arm]={k:v for k,v in measured.items() if k not in ("loss_grad","scores")}
        scores.update({arm+"_"+k:v for k,v in measured["scores"].items()})
    shutil.copyfile(fetch("result.json"),destination/"result.json")
    summary={"job":job_id,"result_revision":evidence,"input_revision":revision,"base_revision":REV,
             "created":str(job.created_at),"adapters":adapters,"scores":{}}
    binary=lambda pair:pair[1]>pair[0]
    for label,values in scores.items():
        correct=[binary(pair)==row["yes"] for pair,row in zip(values["answers"],rows,strict=True)]
        base=[binary(pair)==row["yes"] for pair,row in zip(scores["ancestor"]["answers"],rows,strict=True)]
        assert sum(correct)==values["binary_correct"]
        summary["scores"][label]={"choice":sum(correct),"unrestricted":values["greedy_correct"],"n":len(rows),
                               "gains":sum(a and not b for a,b in zip(correct,base)),
                               "losses":sum(b and not a for a,b in zip(correct,base)),
                               "by_repo":{repo:[sum(ok for ok,row in zip(correct,rows) if row["repo"]==repo),
                                                sum(row["repo"]==repo for row in rows)] for repo in sorted({r["repo"] for r in rows})}}
    (HERE/"receipt.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary["scores"],indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job_id");p.add_argument("input_revision");p.add_argument("destination",type=Path)
    a=p.parse_args();collect(a.job_id,a.input_revision,a.destination)
