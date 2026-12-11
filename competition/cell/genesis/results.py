"""Collect immutable job artifacts, verify receipts and grade retention locally."""
import hashlib
import json
from pathlib import Path
import sys
from huggingface_hub import HfApi,hf_hub_download

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"contrasts"))
from readout import measure


def main(lab,phase):
    api=HfApi()
    repo="4lFREDv3/cell-structural-probe-dev01"
    manifest=HERE/("jobs.json" if phase=="auxiliary" else phase+"-jobs.json")
    jobs=json.loads(manifest.read_text())
    revision=api.dataset_info(repo).sha
    attempts={}
    summary={}
    models={}
    for row in jobs:
        job=api.inspect_job(job_id=row["id"])
        arm=row["arm"]
        if job.status.stage!="COMPLETED":
            print(arm,job.status.stage,flush=True)
            continue
        assert job.environment["CELL_INPUT"]==row["input"] and job.environment["CELL_ARM"]==arm
        prefix=f"genesis-results/{row['input']}/{arm}/"
        def get(n):
            p=Path(hf_hub_download(repo,prefix+n,repo_type="dataset",revision=revision))
            return json.loads(p.read_text()),hashlib.sha256(p.read_bytes()).hexdigest()
        if arm=="integrated":
            data,digest=get("integration.json")
            for mode,r in data.items():
                if mode=="hereditary":
                    mode="integrated-hereditary"
                attempts[mode]={"edits":r["edits"]}
                summary[mode]=dict(nll=r["nll"],artifact=digest,job=job.id,revision=revision,prefix=prefix,
                                   seconds=job.durations.running_secs)
        else:
            stem="maintenance" if phase=="publish" else phase
            data,digest=get(stem+".json")
            ck=data["checkpoint"]
            names={stem+".safetensors":ck["weights"]}
            if ck["router"]:
                names[stem+"-router.safetensors"]=ck["router"]
            paths=api.get_paths_info(repo,[prefix+n for n in names],repo_type="dataset",revision=revision)
            assert {p.path:p.lfs.sha256 for p in paths}=={prefix+n:v for n,v in names.items()}
            models[arm]=dict(**ck,revision=revision,prefix=prefix)
            if "readout" not in data and phase=="publish":
                continue
            readout=data["after"] if phase=="auxiliary" else data["readout"]
            attempts[arm]={"edits":readout["edits"]}
            summary[arm]=dict(nll=readout["nll"],artifact=digest,job=job.id,revision=revision,prefix=prefix,
                              seconds=job.durations.running_secs,**{k:v for k,v in data.items()
                              if k in ("windows","tested_tokens","updates","train_seconds","psd","grpo")})
            if phase=="maintenance":
                panel,_=get("maintenance-panel.json")
                path=lab/"genesis"/f"local-{arm}.json"
                path.write_text(json.dumps(panel,ensure_ascii=True),encoding="utf8")
    if attempts:
        grade=measure(lab,{"arms":attempts},edits_only=True)
        for arm,rows in grade.items():
            summary[arm]["passed"]=[r["id"] for r in rows if all(r["tests"])]
        (HERE/f"{phase}-results.json").write_text(json.dumps(summary,indent=2)+"\n")
    if models:
        (HERE/f"{phase}-checkpoints.json").write_text(json.dumps(models,indent=2)+"\n")
    print({k:(v["nll"],len(v["passed"])) for k,v in summary.items()})


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "auxiliary")
