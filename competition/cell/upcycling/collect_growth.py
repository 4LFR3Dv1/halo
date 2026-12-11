"""Verify the growth artifact against pinned output and execute all structural readouts."""
import hashlib
import json
from pathlib import Path
import sys
from huggingface_hub import HfApi,hf_hub_download

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"contrasts"))
from readout import measure


def main(lab,jid,inp):
    api=HfApi();repo="4lFREDv3/cell-structural-probe-dev01"
    job=api.inspect_job(job_id=jid)
    assert job.status.stage=="COMPLETED" and job.environment["CELL_INPUT"]==inp
    rev=api.dataset_info(repo).sha;prefix=f"growth-results/{inp}/"
    def fetch(name):
        return Path(hf_hub_download(repo,prefix+name,repo_type="dataset",revision=rev))
    raw=fetch("results.json");results=json.loads(raw.read_text())
    target=lab/"multiblock-growth"/inp;target.mkdir(parents=True,exist_ok=True)
    (target/"results.json").write_bytes(raw.read_bytes())
    delta=fetch("eight-experts.safetensors")
    assert hashlib.sha256(delta.read_bytes()).hexdigest()==results["experts"]["delta_sha256"]
    (target/delta.name).write_bytes(delta.read_bytes())
    modes={"D":{"edits":results.pop("D_edits")}}
    for k,v in results["lora"].items():
        modes["lora"+k]={"edits":v.pop("edits")}
    if "depth" in results:
        modes["block"]={"edits":results["depth"]["at_zero"].pop("edits")}
    for k,v in results["experts"]["modes"].items():
        modes[k]={"edits":v.pop("edits")}
    checked=measure(lab,{"arms":modes},edits_only=True)
    results["passed"]={k:[x["id"] for x in xs if all(x["tests"])] for k,xs in checked.items()}
    results["receipt"]={"job":jid,"input":inp,"result_revision":rev,"dataset":repo,"prefix":prefix,
                        "seconds":job.durations.running_secs,"result_sha256":hashlib.sha256(raw.read_bytes()).hexdigest()}
    (HERE/"measurements.json").write_text(json.dumps(results,indent=2)+"\n")
    print("errors",list(results["errors"]),"passes",{k:len(v) for k,v in results["passed"].items()})
    print("modes",[(k,v["logits"],[sum(r[i] for r in v["routing"].values()) for i in range(4)]) for k,v in results["experts"]["modes"].items()])


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
