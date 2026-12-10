"""Collect an immutable result snapshot, verify the four adapters and grade free edits."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from huggingface_hub import HfApi, hf_hub_download

from job import DATA, MODEL, REV
from qualify import HERE, read
from readout import measure


def collect(lab,job_id,input_rev):
    api=HfApi()
    info=api.inspect_job(job_id=job_id)
    assert info.status.stage=="COMPLETED" and info.environment["CELL_INPUT"]==input_rev
    rev=api.dataset_info(DATA).sha
    prefix="gen1-results/"+input_rev+"/"
    def fetch(name):
        return Path(hf_hub_download(DATA,prefix+name,repo_type="dataset",revision=rev))
    root=lab/"generation-one"/"checkpoints"/input_rev
    root.mkdir(parents=True,exist_ok=True)
    result_file=fetch("results.json")
    shutil.copy(result_file,root/"results.json")
    result=read(result_file)
    assert set(result["arms"])==set("ABCDE")
    for arm in "BCDE":
        file=fetch(arm+".safetensors")
        assert hashlib.sha256(file.read_bytes()).hexdigest()==result["arms"][arm]["sha256"]
        shutil.copy(file,root/file.name)
    assert result["arms"]["D"]["parent"]==result["arms"]["C"]["sha256"]
    scores=measure(lab,result)
    (HERE/"scores.json").write_text(json.dumps(scores,indent=2)+"\n")
    receipt=dict(job=job_id,input=input_rev,result=rev,dataset=DATA,prefix=prefix,model=MODEL,ancestor=REV,
                 running_seconds=info.durations.running_secs,estimated_usd_at_5_hourly=info.durations.running_secs*5/3600,
                 result_sha256=hashlib.sha256(result_file.read_bytes()).hexdigest(),
                 per_arm={k:v["sha256"] for k,v in scores["arms"].items() if v["sha256"]})
    (HERE/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print({k:(r["primary"],r["both"],r["robust"]) for k,r in scores["arms"].items()})


if __name__=="__main__":
    collect(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
