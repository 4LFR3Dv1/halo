"""Grade the extended-budget and two-repository readouts using the same scorer."""
import hashlib
import json
from pathlib import Path
import sys
from huggingface_hub import HfApi, hf_hub_download
from job import DATA
from readout import measure
from qualify import HERE,read

def main(lab,job,input_rev):
    api=HfApi()
    info=api.inspect_job(job_id=job)
    assert info.status.stage=="COMPLETED" and info.environment["CELL_INPUT"]==input_rev
    rev=api.dataset_info(DATA).sha
    name=f"gen1-results/{input_rev}/confirmation.json"
    raw=Path(hf_hub_download(DATA,name,repo_type="dataset",revision=rev)).read_bytes()
    prefix=Path(hf_hub_download(DATA,"gen1-input/confirmation.json",repo_type="dataset",revision=input_rev)).read_bytes()
    assert prefix==(lab/"generation-one"/"confirmation.json").read_bytes()
    gen=json.loads(raw)
    assert set(gen)==set("ABCDE") and all(len(v)==18 for v in gen.values())
    (lab/"generation-one"/"extended-generations.json").write_bytes(raw)
    out={"job":job,"input":input_rev,"result":rev,"seconds":info.durations.running_secs,
         "cap":240,"sha256":hashlib.sha256(raw).hexdigest()}
    for split in ("transfer","confirmation"):
        obj={"arms":{arm:{"edits":[e for e in g if e["id"].startswith(split+"/")]} for arm,g in gen.items()}}
        states=measure(lab,obj,new=split=="confirmation",edits_only=True)
        out[split]={"states":states,"counts":{arm:dict(primary=sum(x["tests"][0] for x in v),
                    both=sum(all(x["tests"]) for x in v),truncated=sum(not x["stop"] for x in v)) for arm,v in states.items()}}
        print(split,out[split]["counts"])
    (HERE/"confirmation-scores.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
