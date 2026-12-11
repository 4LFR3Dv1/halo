"""Publish a private Genesis component manifest from verified integration measurements."""
import json
from pathlib import Path
import sys
from huggingface_hub import HfApi

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def read(p):
    return json.loads(p.read_text())


def main():
    data=read(HERE/"auxiliary-results.json")
    integration=data["integrated"]
    parents=read(ROOT/"contrasts"/"receipt.json")
    bootstrap=read(ROOT/"upcycling"/"measurements.json")
    trained=read(ROOT/"specialization"/"results.json")["arms"]
    preserved=set(data["D"]["passed"])
    selection="integrated" if preserved.issubset(integration["passed"]) else "hereditary"
    assert preserved.issubset(data["integrated-hereditary"]["passed"])
    def component(name):
        r=trained[name]
        return {k:r[k] for k in ("revision","prefix","weights_sha","router_sha") if k in r}
    hereditary_added=302080+bootstrap["experts"]["added"]+8*(2048+1)
    decoder_added=bootstrap["depth"]["parameters"]
    m=dict(name="Cell Genesis",format=1,qwen=dict(repo="Qwen/Qwen4-35B-A3B",
             revision="c93e56b88723044caa5fb44d752795e41f7a0cc8"),
           substrate=dict(D=dict(revision=parents["result"],prefix=parents["prefix"],sha256=parents["per_arm"]["D"]),
                    bootstrap=bootstrap["receipt"]|{"sha256":bootstrap["experts"]["delta_sha256"],
                    "families":bootstrap["experts"]["parents"]},experts=component("experts"),decoder=component("depth")),
           profiles={"hereditary":{"added_parameters":hereditary_added,"retained_ids":data["integrated-hereditary"]["passed"]},
                     "integrated":{"added_parameters":hereditary_added+decoder_added,"retained_ids":integration["passed"]}},
           recommended_profile=selection,baseline_ids=data["D"]["passed"],integration_receipt=integration)
    published=HERE/"publish-checkpoints.json"
    if published.exists():
        m["first_training_cycle"]={"auxiliary":read(HERE/"auxiliary-checkpoints.json"),"maintenance":read(published)}
    path=HERE/"manifest.json"
    path.write_text(json.dumps(m,indent=2)+"\n")
    api=HfApi()
    repo="4lFREDv3/cell-structural-probe-dev01"
    assert api.dataset_info(repo).private
    r=api.upload_file(repo_id=repo,repo_type="dataset",path_or_fileobj=path,path_in_repo="genesis/manifest.json")
    (HERE/"package-receipt.json").write_text(json.dumps(dict(repo=repo,revision=r.oid,path="genesis/manifest.json",
                                                            profile=selection),indent=2)+"\n")
    print(selection,r.oid)


if __name__=="__main__":
    main()
