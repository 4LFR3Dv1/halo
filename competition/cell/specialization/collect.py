"""Independently grade retained edits and summarize per-window causal measurements."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
from huggingface_hub import HfApi, hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"contrasts"))
from readout import measure


def main(lab):
    api = HfApi()
    repo = "4lFREDv3/cell-structural-probe-dev01"
    rev = api.dataset_info(repo).sha
    jobs = json.loads((HERE/"jobs.json").read_text())
    results = {}
    edits = {}
    bill = []
    for j in jobs:
        job = api.inspect_job(job_id=j["id"])
        assert job.environment["CELL_INPUT"]==j["input"] and job.environment["CELL_ARM"]==j["arm"]
        bill.append(dict(**j,status=job.status.stage,seconds=job.durations.running_secs))
        if job.status.stage!="COMPLETED":
            continue
        arm = j["arm"]
        prefix = "scale-results/"+j["input"]+"/"+arm+"/"
        raw = Path(hf_hub_download(repo,prefix+"result.json",repo_type="dataset",revision=rev))
        d = json.loads(raw.read_text())
        proofs = {"weights.safetensors":d["weights_sha"]}
        if arm=="experts":
            proofs["router.safetensors"] = d["router_sha"]
        paths = api.get_paths_info(repo,[prefix+n for n in proofs],repo_type="dataset",revision=rev)
        assert {p.path:p.lfs.sha256 for p in paths}=={prefix+k:v for k,v in proofs.items()}
        local = lab/"specialization"/arm
        local.mkdir(parents=True,exist_ok=True)
        (local/"result.json").write_bytes(raw.read_bytes())
        summary = {k:d[k] for k in ("trainable","inherited_D","weights_sha","parent_sha","train_tokens","train_windows","train_seconds")}
        summary.update(revision=rev,prefix=prefix,raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                       before=mean(d["before"]),after=mean(d["after"]),steps=len(d["steps"]),
                       improved=sum(a<b for a,b in zip(d["after"],d["before"])))
        summary["per_window"] = {"D":d["before"],"fixed":d["after"]}
        if "alpha" in d:
            summary["alpha"]=d["alpha"]
        for variant,value in d["edits"].items():
            edits[arm+"-"+variant]={"edits":value}
        if arm=="experts":
            summary.update(adaptive=mean(d["adaptive"]),router_sha=d["router_sha"],
                           initial_delta_max=d["initial_delta_max"],admissions=d["training_slots"])
            summary["per_window"]["learned"]=d["adaptive"]
            summary["families"]={}
            for layer in sorted({r["layer"] for r in d["fit"]}):
                fit=[r for r in d["fit"] if r["layer"]==layer]
                test=[r for r in d["test_cf"] if r["layer"]==layer]
                prior=sum(r["delta"]>0 for r in fit)>sum(r["delta"]<0 for r in fit)
                informative=[r for r in test if r["delta"]!=0]
                summary["families"][layer]=dict(calibration=len(fit),test=len(test),ties=len(test)-len(informative),
                    child_better=sum(r["delta"]>0 for r in test),parent_better=sum(r["delta"]<0 for r in test),
                    correct=sum((r["prediction"]>0)==(r["delta"]>0) for r in informative),
                    constant_correct=sum(prior==(r["delta"]>0) for r in informative),
                    mean_advantage=mean(r["delta"] for r in test) if test else None)
            usable=[r for r in d["interactions"] if r["adhered"]]
            summary["interactions"] = dict(eligible=len(d["interactions"]),adhered=len(usable),
                nonoptimal=sum(r["regret"]>0 for r in usable),mean_regret=mean(r["regret"] for r in usable) if usable else None,
                max_regret=max((r["regret"] for r in usable),default=None),
                same_token=sum(r["slots"][0]==r["slots"][1] for r in usable))
            summary["raw_counterfactuals"] = {"test":d["test_cf"],"pairs":d["interactions"]}
        results[arm]=summary
    assert set(results)=={"D","lora3","lora10","depth","experts"}
    before = [r["per_window"]["D"] for r in results.values()]
    assert all(x==before[0] for x in before)
    assert len({r["train_tokens"] for r in results.values()})==1
    checks=measure(lab,{"arms":edits},edits_only=True)
    graded={k:[r["id"] for r in rows if all(r["tests"])] for k,rows in checks.items()}
    file=HERE/"results.json"
    file.write_text(json.dumps(dict(arms=results,retention=graded,jobs=bill),indent=2)+"\n")
    print([(a,r["after"]) for a,r in results.items()])
    print("retention",{k:len(v) for k,v in graded.items()})


if __name__=="__main__":
    main(Path(sys.argv[1]))
