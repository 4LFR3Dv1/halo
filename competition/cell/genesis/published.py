"""Verify the separately restored Hereditary run before paired trajectory collection."""
import json
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download

HERE=Path(__file__).resolve().parent
REPO="4lFREDv3/cell-structural-probe-dev01"


def main():
    j=next(r for r in reversed(json.loads((HERE/"publish-jobs.json").read_text())) if r["arm"]=="hereditary")
    api=HfApi()
    status=api.inspect_job(job_id=j["id"])
    if status.status.stage!="COMPLETED":
        raise RuntimeError(status.status.stage)
    rev=api.dataset_info(REPO).sha
    prefix=f"genesis-results/{j['input']}/hereditary/"
    path=Path(hf_hub_download(REPO,prefix+"maintenance.json",repo_type="dataset",revision=rev))
    data=json.loads(path.read_text())
    ref=data["checkpoint"]
    proofs=api.get_paths_info(REPO,[prefix+n for n in ("maintenance.safetensors","maintenance-router.safetensors")],
                              repo_type="dataset",revision=rev)
    assert {r.path:r.lfs.sha256 for r in proofs}=={prefix+"maintenance.safetensors":ref["weights"],
                                                prefix+"maintenance-router.safetensors":ref["router"]}
    out=dict(**ref,revision=rev,prefix=prefix,job=status.id)
    (HERE/"published-checkpoint.json").write_text(json.dumps({"hereditary":out},indent=2)+"\n")
    (HERE/"published-training.json").write_text(json.dumps(data,indent=2)+"\n")
    print(out["weights"],"PSD",len(data["psd"]),"GRPO",len(data["grpo"]))


if __name__=="__main__":
    main()
