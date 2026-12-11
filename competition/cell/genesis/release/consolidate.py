"""Assemble a private, portable Genesis bundle from pinned weights and sealed data."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

from huggingface_hub import HfApi,hf_hub_download

from bundle import read_json,sha256,tensors,verify
from policy import GENERATION,digest

HERE=Path(__file__).resolve().parent
GEN=HERE.parent
CELL=GEN.parent
DATA_REPO="4lFREDv3/cell-structural-probe-dev01"
MODEL_NAMES=("Cell-Genesis-35B-Hereditary","Cell-Genesis-36B")
HALO_REV="f46dfdbb0bd1217101ed308fd449485d0602d01e"
HALO_SFT_RECEIPT="halo-repair-sft-results.json"


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(value,indent=2,ensure_ascii=True)+"\n").encode())


def copy(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,dest)


def weights(out, halo_sft):
    old=read_json(GEN/"manifest.json")
    s=old["substrate"]
    b=s["bootstrap"]
    a=read_json(GEN/"auxiliary-checkpoints.json")
    p=read_json(GEN/"published-checkpoint.json")["hereditary"]
    q=read_json(GEN/"published-training.json")["psd_checkpoint"]
    def ref(rev,file,digest,values,prefix="",active_values=None):
        item=dict(repo=DATA_REPO,revision=rev,path=file,sha256=digest,values=values,state_prefix=prefix)
        if active_values is not None:
            item["active_values"]=active_values
        return item
    artifacts={
        "D":ref(s["D"]["revision"],s["D"]["prefix"]+"D.safetensors",s["D"]["sha256"],302080),
        "bootstrap":ref(b["result_revision"],b["prefix"]+"eight-experts.safetensors",b["sha256"],25182208,active_values=16384),
        "experts-seed":ref(s["experts"]["revision"],s["experts"]["prefix"]+"weights.safetensors",s["experts"]["weights_sha"],25165824),
        "router":ref(s["experts"]["revision"],s["experts"]["prefix"]+"router.safetensors",s["experts"]["router_sha"],16392),
        "experts-auxiliary":ref(a["hereditary"]["revision"],a["hereditary"]["prefix"]+"auxiliary.safetensors",a["hereditary"]["weights"],25165824,"hereditary."),
        "experts-psd":ref(p["revision"],p["prefix"]+"psd.safetensors",q["weights"],25165824,"hereditary."),
        "experts-maintenance":ref(p["revision"],p["prefix"]+"maintenance.safetensors",p["weights"],25165824,"hereditary."),
        "decoder-auxiliary":ref(a["deep"]["revision"],a["deep"]["prefix"]+"auxiliary.safetensors",a["deep"]["weights"],846023425,"deep.")
    }
    if halo_sft is not None:
        parent = digest(dict(base=old["qwen"]["revision"],
                             weights={name: artifacts[name]["sha256"]
                                      for name in ("D", "bootstrap", "router", "experts-maintenance")}))
        if (halo_sft["original_checkpoint"] != parent
                or halo_sft["trainer"] != "halo.trainers.sft.DistributedSFTTrainer"
                or halo_sft["private_repo"] != DATA_REPO
                or halo_sft["global_step"] != halo_sft["training_input"]["examples_count"]
                or not halo_sft["reloaded_logits_exact"] or halo_sft["changed_frozen_tensors"] != 0):
            raise ValueError("The Halo SFT receipt does not verify the trained release candidate")
        artifacts["experts-halo-sft"] = ref(
            halo_sft["private_revision"], halo_sft["private_path"] + "/experts.safetensors",
            halo_sft["reloaded_delta_sha256"], artifacts["experts-maintenance"]["values"], "hereditary.",
        )
    assert len({artifacts["router"]["sha256"],a["hereditary"]["router"],p["router"],q["router"]})==1
    assert HfApi().dataset_info(DATA_REPO).private
    def fetch(entry):
        name,item=entry
        item["file"]="weights/"+name+".safetensors"
        local=out/item["file"]
        src=local if local.is_file() else Path(hf_hub_download(item["repo"],item["path"],repo_type="dataset",revision=item["revision"]))
        if sha256(src)!=item["sha256"]:
            raise ValueError(f"Checkpoint digest mismatch: {name}")
        item["bytes"]=src.stat().st_size
        if src!=local:
            copy(src,local)
        print("verified",name,item["bytes"],flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch,artifacts.items()))
    return old,artifacts


def dataset(lab,out,qwen):
    data=out/"dataset"
    lab_gen=lab/"genesis"
    for kind,source,dest in [
        ("train",lab/"scaling-source-tokens.jsonl","auxiliary_code.jsonl"),
        ("train",lab_gen/"train.json","maintenance_candidates.json"),
        ("train",lab_gen/"repair-experiences.json","privileged_repair_experiences.json"),
        ("train",lab_gen/"train-attempts.json","hosted_attempts.json"),
        ("train",lab_gen/"train-scores.json","hosted_scores.json"),
        ("train",lab_gen/"bounded-all-experiences.jsonl","paired_experiences.jsonl"),
        ("evaluation",lab_gen/"test.json","simple_statistics_candidates.json"),
        ("evaluation",lab_gen/"controls-scores.json","simple_statistics_controls.json"),
        ("evaluation",lab_gen/"extended-attempts.json","hosted_attempts.json"),
        ("evaluation",lab_gen/"extended-attempts-scores.json","hosted_scores.json"),
        ("evaluation",lab/"generation-one"/"pairs.json","retention_pairs.json"),
        ("provenance",CELL/"specialization"/"code-pool.json","auxiliary_sources.json"),
        ("provenance",CELL/"specialization"/"verified-corpus.json","maintenance_source_manifest.json"),
        ("provenance",CELL/"contrasts"/"seal.json","retention_seal.json"),
        ("provenance",GEN/"seal.json","genesis_seal.json"),
        ("provenance",GEN/"bounded-all-rollout-receipt.json","paired_private_trajectory_refs.json"),
        ("provenance",GEN/"bounded-all-experience-receipt.json","paired_experience_seal.json")
    ]:
        copy(source,data/kind/dest)
    source=data/"train"/"auxiliary_code.jsonl"
    a=read_json(GEN/"seal.json")["auxiliary"]
    assert sha256(source)==a["sha256"]
    assert sha256(data/"train"/"maintenance_candidates.json")==read_json(GEN/"seal.json")["train"]["sha256"]
    assert sha256(data/"evaluation"/"simple_statistics_candidates.json")==read_json(GEN/"seal.json")["test"]["sha256"]
    assert sha256(data/"evaluation"/"retention_pairs.json")==read_json(CELL/"contrasts"/"seal.json")["sha256"]
    assert sha256(data/"train"/"paired_experiences.jsonl")==read_json(GEN/"bounded-all-experience-receipt.json")["sha256"]
    rows=[json.loads(line) for line in source.read_text().splitlines()]
    assert len(rows)==a["sequences"] and sum(len(r["ids"]) for r in rows)==a["raw"]
    indices=list(range(len(rows)))
    random.Random(6082).shuffle(indices)
    first=indices[:512]
    targets=sum(len(rows[i]["ids"])-1 for i in first)
    assert targets==151276
    write(data/"train"/"auxiliary_first_cycle.json",dict(seed=6082,line_indices_zero_based=first,targets=targets))
    panels=read_json(GEN/"extended-panel.json")
    eval_cases=read_json(data/"evaluation"/"simple_statistics_candidates.json")
    controls=read_json(data/"evaluation"/"simple_statistics_controls.json")
    eligible=[]
    for row in eval_cases:
        r=controls[row["id"]+"_reference"]
        p=controls[row["id"]+"_previous"]
        if r and p and r[0]==r[1]==p[0]==row["test_count"] and r[2]==0 and p[3]>0:
            eligible.append(row["id"])
    assert len(eligible)==17 and set(panels["ids"]).issubset(eligible)
    independent=dict(repo="simple-statistics/simple-statistics",primary=panels["ids"],
                     reserve=[i for i in eligible if i not in panels["ids"]],
                     control_ineligible=[r["id"] for r in eval_cases if r["id"] not in eligible],
                     archived_baselines={"Qwen4 xHigh":{"passed":20,"attempts":24},"DeepSeek 1017 Max":{"passed":20,"attempts":24}},
                     attempts_per_task=4,temperature_cell=.7,budgets=[32768,65536],execution_backend="daytona",
                     cell_profiles={MODEL_NAMES[0]:"post-grpo",MODEL_NAMES[1]:"integrated-auxiliary"},
                     generation=GENERATION,policy_sha256=digest(GENERATION),
                     prompt="neutral localized repair; preserve exact archived prompts",
                     archive_note="Hosted reference temperatures were provider defaults")
    write(data/"evaluation"/"next_panel.json",independent)
    root=data/"evaluation"/"sources"
    root.mkdir(exist_ok=True)
    repo=lab/"maintenance-history"/"simple-statistics--simple-statistics"
    snapshots={}
    for commit in eligible:
        path=root/(commit+".zip")
        subprocess.run(["git","-C",str(repo),"archive","--format=zip","--output",str(path.resolve()),commit],check=True)
        snapshots[commit]=dict(path=path.relative_to(out).as_posix(),sha256=sha256(path))
    write(data/"evaluation"/"source_snapshots.json",snapshots)
    write(data/"evaluation"/"nll_windows.json",read_json(lab/"scaling-code.json")["test"])
    from overlap import report as overlap_report
    write(data/"provenance"/"overlap-audit.json",overlap_report(out,qwen))
    scopes=[data/"train",data/"evaluation",data/"provenance"]
    files={p.relative_to(out).as_posix():dict(bytes=p.stat().st_size,sha256=sha256(p))
           for t in scopes for p in sorted(t.rglob("*")) if p.is_file()}
    specs=dict(format=1,scope="private",training_repository="ramda/ramda",evaluation_repository=independent["repo"],
               files=files,counts=dict(auxiliary_sequences=len(rows),auxiliary_tokens=a["raw"],
                   first_cycle_target_tokens=targets,maintenance_candidates=24,
                   privileged_repair_experiences=len(read_json(data/"train"/"privileged_repair_experiences.json")),
                   paired_groups=38,paired_attempts=152,evaluation_candidates=len(eval_cases),next_panel_size=6))
    assert specs["counts"]["privileged_repair_experiences"]==19
    write(data/"manifest.json",specs)


def build(lab,out):
    receipt_path=HERE/HALO_SFT_RECEIPT
    halo_sft=read_json(receipt_path)["measurement"] if receipt_path.is_file() else None
    old,files=weights(out,halo_sft)
    dataset(lab,out,old["qwen"])
    for name,source in {
        "cell_genesis.py": HERE/"cell_genesis.py",
        "bundle.py": HERE/"bundle.py",
        "interface.py": CELL/"structural"/"interface.py",
        "depth.py": CELL/"upcycling"/"depth.py",
        "growth_loader.py": CELL/"upcycling"/"growth_loader.py",
        "restore.py": CELL/"specialization"/"restore.py",
        "families.py": CELL/"specialization"/"families.py",
        "evaluate.py": HERE/"evaluate.py",
        "local_judge.py": HERE/"local_judge.py",
        "local_test_runner.cjs": HERE/"local_test_runner.cjs",
        "policy.py": HERE/"policy.py",
        "judge.py": GEN/"judge.py",
        "daytona_judge.py": GEN/"daytona_judge.py"
    }.items():
        copy(source,out/"runtime"/name)
    for name in ("PROTOCOL.md","RESULTS.md","auxiliary-results.json","reintegrate-results.json",
                 "bounded-all-comparison.json","extended-attempts-results.json","published-training.json","daytona-parity.json",
                 "train-results.json","growth-i.json","compute-receipt.json","matched-protocol.json"):
        copy(GEN/name,out/"reproduction"/"evidence"/name)
    for name in ("launch.py","runner.py","network.py","maintenance_train.py","prepare.py","experiences.py"):
        copy(GEN/name,out/"reproduction"/"recipe"/name)
    historical={}
    for key,job_file in (("auxiliary","jobs.json"),("maintenance","publish-jobs.json"),
                         ("integration","reintegrate-jobs.json"),("paired_evaluation","bounded-extension-jobs.json")):
        historical[key]=[dict(job=r["id"],component=r["arm"],dataset_revision=r["input"],path_in_repo="genesis-input")
                         for r in read_json(GEN/job_file)]
    write(out/"reproduction"/"historical_inputs.json",dict(repo=DATA_REPO,stages=historical))
    copy(CELL/"specialization"/"pool-receipt.json",out/"dataset"/"reproduction-repositories.json")
    copy(HERE/"REPRODUCAO.md",out/"REPRODUCAO.md")
    copy(HERE/"FT-HF.md",out/"FT-HF.md")
    copy(HERE/"BENCHMARKS.md",out/"BENCHMARKS.md")
    qualifications=("qualification.json","cg01-provisioning.json","cg01-h200-results.json","cg02-pilot-results.json",
                    "halo-sft-one-update.json")
    if (HERE/"halo-low-results.json").is_file():
        qualifications+=("halo-low-results.json",)
    if halo_sft is not None:
        qualifications+= (HALO_SFT_RECEIPT,)
        source=hf_hub_download(halo_sft["private_repo"],halo_sft["private_path"]+"/training-input.json",
                               repo_type="dataset",revision=halo_sft["private_revision"])
        if sha256(source)!=halo_sft["training_input_sha256"]:
            raise ValueError("Halo SFT training input digest mismatch")
        copy(source,out/"reproduction"/"recipe"/"halo-sft-training-input.json")
    copy(HERE/"halo_sft_smoke.py",out/"halo_sft_smoke.py")
    for name in qualifications:
        copy(HERE/name,out/name)
    if (HERE/"local-parity.json").is_file():
        copy(HERE/"local-parity.json",out/"reproduction"/"local-parity.json")
    r=read_json(GEN/"reintegrate-results.json")
    a=read_json(GEN/"auxiliary-results.json")
    parents={str(k):dict(v,child_slot=256) for k,v in old["substrate"]["bootstrap"]["families"].items()}
    lineage=dict(format=2,license_origin="Qwen checkpoint and individual repository licenses apply",
                 base=old["qwen"]|{"nominal_parameters":35_000_000_000},
                 runtime=dict(halo_repo="https://github.com/whitecircle/halo.git",halo_revision=HALO_REV,
                              trained_image="public.ecr.aws/whitecircle/halo:hopper-1.3.1",dtype="bfloat16",
                              validation_gpu="H200",tokenizer_subfolder="tokenizer-compat"),
                 artifacts=files,families=parents,ancestral_top_k=8,
                 growth_edges={"D":"Qwen4","experts-seed":"D","experts-auxiliary":"experts-seed",
                               "experts-psd":"experts-auxiliary","experts-maintenance":"experts-psd",
                               "decoder-auxiliary":"decoder-seed","decoder-seed":"D"},
                 additional_ancestry={"decoder-seed":old["substrate"]["decoder"]},
                 models=list(MODEL_NAMES))
    if halo_sft is not None:
        lineage["growth_edges"]["experts-halo-sft"]="experts-maintenance"
    write(out/"lineage.json",lineage)
    ls=sha256(out/"lineage.json")
    ds=sha256(out/"dataset"/"manifest.json")
    common=["D","bootstrap","router"]
    def profile(experts,decoder=None,**evidence):
        return dict(experts=experts,decoder=decoder,
                    active_artifacts=common+[experts]+([decoder] if decoder else []),evidence=evidence)
    models={
        MODEL_NAMES[0]:dict(added_parameters=25_500_680,nominal_label="35B",default_profile="retention",
            status="recommended reference for retention",
            profiles={
                "retention":profile("experts-seed",nll=a["integrated-hereditary"]["nll"],
                                   passed=a["integrated-hereditary"]["passed"],receipt="reproduction/evidence/auxiliary-results.json"),
                "auxiliary":profile("experts-auxiliary",nll=r["integrated-hereditary"]["nll"],
                                    passed=r["integrated-hereditary"]["passed"],receipt="reproduction/evidence/reintegrate-results.json"),
                "post-psd":profile("experts-psd",receipt="reproduction/evidence/published-training.json"),
                "post-grpo":profile("experts-maintenance",ramda_approvals=32,ramda_attempts=76,
                                    receipt="reproduction/evidence/bounded-all-comparison.json")}),
        MODEL_NAMES[1]:dict(added_parameters=871_524_105,nominal_label="36B",default_profile="integrated-auxiliary",
            status="experimental candidate with one previously correct edit lost",
            profiles={"integrated-auxiliary":profile("experts-auxiliary","decoder-auxiliary",
                        nll=r["integrated"]["nll"],passed=r["integrated"]["passed"],
                        retained=sorted(set(r["D"]["passed"])&set(r["integrated"]["passed"])),
                        lost=sorted(set(r["D"]["passed"])-set(r["integrated"]["passed"])),
                        gained=sorted(set(r["integrated"]["passed"])-set(r["D"]["passed"])),
                        receipt="reproduction/evidence/reintegrate-results.json")})
    }
    if halo_sft is not None:
        models[MODEL_NAMES[0]]["profiles"]["halo-sft"]=profile(
            "experts-halo-sft",receipt=HALO_SFT_RECEIPT,halo_steps=halo_sft["global_step"],
        )
    for name,m in models.items():
        write(out/"models"/name/"manifest.json",dict(name=name,format="incremental-bf16-architecture",
             nominal_total_parameters=lineage["base"]["nominal_parameters"]+m["added_parameters"],
             lineage_sha256=ls,dataset_manifest_sha256=ds,**m))
    provenance=(out/"reproduction").rglob("*")
    runtime=(out/"runtime").rglob("*")
    other=[out/name for name in ("REPRODUCAO.md","FT-HF.md","BENCHMARKS.md","halo_sft_smoke.py",*qualifications)]
    other.append(out/"dataset"/"reproduction-repositories.json")
    inventory=out/"reproduction"/"files.json"
    paths=sorted(p for p in [*runtime,*provenance,*other] if p.is_file() and p!=inventory and "__pycache__" not in p.parts)
    write(inventory,{p.relative_to(out).as_posix():sha256(p) for p in paths})
    return verify(out)


def main(lab,destination,refresh=False):
    destination.parent.mkdir(parents=True,exist_ok=True)
    if refresh:
        if read_json(destination/"lineage.json")["models"]!=list(MODEL_NAMES):
            raise ValueError("Refresh requires an existing consolidated Genesis package")
        report=build(lab,destination)
    else:
        if destination.exists():
            raise FileExistsError(destination)
        with tempfile.TemporaryDirectory(prefix="genesis-build-",dir=destination.parent) as folder:
            out=Path(folder)/"package"
            out.mkdir()
            report=build(lab,out)
            out.rename(destination)
    print(destination)
    print(report)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),"--refresh" in sys.argv[3:])
