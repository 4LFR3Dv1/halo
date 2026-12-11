"""Submit independent H200 runs with immutable inputs and private outputs."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from huggingface_hub import HfApi,get_token,snapshot_download

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPO="4lFREDv3/cell-structural-probe-dev01"
MODEL="Qwen/Qwen4-35B-A3B"
REV="c93e56b88723044caa5fb44d752795e41f7a0cc8"
HALO="f46dfdbb0bd1217101ed308fd449485d0602d01e"
IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.1"
BOOT="""set -eu
mkdir -p /cell/out
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/$CELL_HALO -o /tmp/halo.tar.gz
tar -xzf /tmp/halo.tar.gz -C /workspace --strip-components=1
python -c "from huggingface_hub import snapshot_download;import os;snapshot_download(os.environ['CELL_DATA'],repo_type='dataset',revision=os.environ['CELL_INPUT'],local_dir='/cell',allow_patterns=['genesis-input/*'])"
export PYTHONPATH=/workspace
exec python -u /cell/genesis-input/launch.py remote"""


def submit(lab,arms,windows=512,phase="auxiliary"):
    api=HfApi()
    assert api.dataset_info(REPO).private
    with tempfile.TemporaryDirectory() as tmp:
        for folder,names in ((HERE,["launch.py","network.py","runner.py","seal.json"]),
                             (ROOT/"specialization",["families.py","restore.py","train.py","counterfactual.py"]),
                             (ROOT/"upcycling",["measurements.json","growth_loader.py","live.py","depth.py"]),
                             (ROOT/"contrasts",["receipt.json","pilot.py"]),
                             (ROOT/"structural",["interface.py","run_probe.py"]),
                             (lab,["scaling-code.json","scaling-source-tokens.jsonl"]),
                             (lab/"generation-one",["pairs.json"])):
            for name in names:
                shutil.copy(folder/name,tmp)
        records=json.loads((ROOT/"specialization"/"results.json").read_text())["arms"]
        (Path(tmp)/"components.json").write_text(json.dumps({k:{n:r[n] for n in ("revision","prefix","weights_sha","router_sha")
                                                                  if n in r} for k,r in records.items()}))
        if phase in ("maintenance","publish"):
            shutil.copy(HERE/"maintenance_train.py",tmp)
            for file in ("repair-experiences.json","panel.json"):
                shutil.copy(lab/"genesis"/file,tmp)
        if phase in ("maintenance","publish","reintegrate"):
            shutil.copy(HERE/"auxiliary-checkpoints.json",tmp)
        if phase in ("rollouts","rollouts-sharded","bounded","bounded-extension"):
            for f in ("maintenance_train.py","rollouts.py"):
                shutil.copy(HERE/f,tmp)
            prompts=(phase+"-prompts.json",) if phase.startswith("bounded") else ("self-prompts.json","extended-prompts.json")
            for f in prompts:
                shutil.copy(lab/"genesis"/f,tmp)
            if "hereditary" in arms:
                source=HERE/"maintenance-checkpoints.json"
                if not source.exists() or "hereditary" not in json.loads(source.read_text()):
                    source=HERE/"published-checkpoint.json"
                desc=json.loads(source.read_text())["hereditary"]
                (Path(tmp)/"descendant.json").write_text(json.dumps(desc))
        if phase=="entropy":
            for f in ("entropy.py","maintenance_train.py"):
                shutil.copy(HERE/f,tmp)
            shutil.copy(lab/"genesis"/"entropy-contexts.json",tmp)
            aux=json.loads((HERE/"auxiliary-checkpoints.json").read_text())["hereditary"]
            post=json.loads((HERE/"published-checkpoint.json").read_text())["hereditary"]
            psd=json.loads((HERE/"published-training.json").read_text())["psd_checkpoint"]
            packs={}
            for stage,checkpoint,stem in (("pre-PSD",aux,"auxiliary"),("post-PSD",post|psd,"psd"),("post-GRPO",post,"maintenance")):
                packs[stage]=checkpoint|dict(file=stem+".safetensors",router_file=stem+"-router.safetensors")
            (Path(tmp)/"entropy-components.json").write_text(json.dumps(packs))
        inp=api.upload_folder(repo_id=REPO,repo_type="dataset",folder_path=tmp,path_in_repo="genesis-input").oid
    dest=HERE/("jobs.json" if phase=="auxiliary" else phase+"-jobs.json")
    history=json.loads(dest.read_text()) if dest.exists() else []
    count={"rollouts-sharded":4,"bounded":4,"bounded-extension":5}.get(phase,1)
    for arm,shard in ((arm,k) for arm in arms for k in range(count)):
        env=dict(CELL_DATA=REPO,CELL_INPUT=inp,CELL_HALO=HALO,CELL_ARM=arm,CELL_OUTPUT="/cell/out",CELL_WINDOWS=str(windows))
        env["CELL_PHASE"]=phase
        env.update(CELL_SHARD=str(shard),CELL_SHARD_COUNT=str(count))
        job=api.run_job(image=IMAGE,command=["bash","-lc",BOOT],env=env,secrets={"HF_TOKEN":get_token()},flavor="h200",
                        timeout="65m",scheduling_timeout="60m",attempts=1,name="cell-genesis-"+arm)
        entry=dict(arm=arm,id=job.id,input=inp,windows=windows)
        if count>1:
            entry.update(shard=shard,shards=count)
        history.append(entry)
        dest.write_text(json.dumps(history,indent=2)+"\n")
        print(arm,job.id,flush=True)


def remote():
    def read(n):
        return json.loads((HERE/n).read_text())
    def bundle(rev,prefix,files):
        snapshot_download(REPO,repo_type="dataset",revision=rev,local_dir="/cell/art",
                          allow_patterns=[prefix+n for n in files])
    arm=os.environ["CELL_ARM"]
    rec=read("receipt.json")
    bundle(rec["result"],rec["prefix"],["D.safetensors"])
    parts={"ancestor":[],"parametric":["lora10"],"hereditary":["experts"],"deep":["depth"],"integrated":["experts","depth"]}[arm]
    components=read("components.json")
    for name in parts:
        p=components[name]
        bundle(p["revision"],p["prefix"],["weights.safetensors"]+(["router.safetensors"] if name=="experts" else []))
    if "experts" in parts:
        m=read("measurements.json")["receipt"]
        bundle(m["result_revision"],m["prefix"],["eight-experts.safetensors"])
    path=snapshot_download(MODEL,revision=REV,local_dir="/tmp/ancestor",
                           allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"])
    entry="runner.py"
    if os.environ.get("CELL_PHASE")=="reintegrate":
        for mode in ("hereditary","deep"):
            aux=read("auxiliary-checkpoints.json")[mode]
            snapshot_download(REPO,repo_type="dataset",revision=aux["revision"],local_dir="/cell/aux",
                              allow_patterns=[aux["prefix"]+n for n in ("auxiliary.safetensors","auxiliary-router.safetensors")])
    if os.environ.get("CELL_PHASE") in ("maintenance","publish"):
        aux=read("auxiliary-checkpoints.json")[arm]
        snapshot_download(REPO,repo_type="dataset",revision=aux["revision"],local_dir="/cell/aux",
                          allow_patterns=[aux["prefix"]+n for n in ("auxiliary.safetensors","auxiliary-router.safetensors")])
        (HERE/"auxiliary-checkpoint.json").write_text(json.dumps(aux))
        entry="maintenance_train.py"
    if os.environ.get("CELL_PHASE") in ("rollouts","rollouts-sharded","bounded","bounded-extension"):
        if arm=="hereditary":
            ck=read("descendant.json")
            snapshot_download(REPO,repo_type="dataset",revision=ck["revision"],local_dir="/cell/next",
                              allow_patterns=[ck["prefix"]+n for n in ("maintenance.safetensors","maintenance-router.safetensors")])
        entry="rollouts.py"
    if os.environ.get("CELL_PHASE")=="entropy":
        for ck in read("entropy-components.json").values():
            snapshot_download(REPO,repo_type="dataset",revision=ck["revision"],local_dir="/cell/entropy",
                              allow_patterns=[ck["prefix"]+n for n in (ck["file"],ck["router_file"])])
        entry="entropy.py"
    try:
        subprocess.run([sys.executable,"-u",str(HERE/entry)]+(["remote"] if entry=="entropy.py" else []),
                       cwd="/workspace",check=True,
                       env=dict(os.environ,CELL_MODEL=path,HF_HUB_OFFLINE="1"))
    finally:
        if any(Path(os.environ["CELL_OUTPUT"]).iterdir()):
            tag=arm
            if int(os.environ.get("CELL_SHARD_COUNT","1"))>1:
                tag+="-"+os.environ["CELL_SHARD"]
            HfApi().upload_folder(repo_id=REPO,repo_type="dataset",folder_path=os.environ["CELL_OUTPUT"],
                                  path_in_repo="genesis-results/"+os.environ["CELL_INPUT"]+"/"+tag)


def retry_bounded(phase):
    api=HfApi()
    file=HERE/(phase+"-jobs.json")
    rows=json.loads(file.read_text())
    failures=HERE/(phase+"-retries.json")
    old=json.loads(failures.read_text()) if failures.exists() else []
    for i,row in enumerate(rows):
        info=api.inspect_job(job_id=row["id"])
        if info.status.stage!="ERROR" or "429" not in (info.status.message or ""):
            continue
        env={n:info.environment[n] for n in ("CELL_DATA","CELL_INPUT","CELL_HALO","CELL_ARM","CELL_OUTPUT",
                                             "CELL_WINDOWS","CELL_PHASE","CELL_SHARD","CELL_SHARD_COUNT")}
        job=api.run_job(image=IMAGE,command=["bash","-lc",BOOT],env=env,secrets={"HF_TOKEN":get_token()},flavor="h200",
                        timeout="30m",scheduling_timeout="45m",attempts=1,name="cell-genesis-bounded-retry")
        old.append(dict(**row,error=info.status.message))
        rows[i]=dict(row,id=job.id)
        failures.write_text(json.dumps(old,indent=2)+"\n")
        file.write_text(json.dumps(rows,indent=2)+"\n")
        print(row["arm"],row["shard"],job.id,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="retry-bounded":
        retry_bounded(sys.argv[2] if len(sys.argv)>2 else "bounded")
    elif sys.argv[1]=="remote":
        remote()
    elif "--maintenance" in sys.argv[2:]:
        submit(Path(sys.argv[1]),["parametric","hereditary","deep"],phase="maintenance")
    elif "--publish" in sys.argv[2:]:
        submit(Path(sys.argv[1]),sys.argv[3:] or ["hereditary"],phase="publish")
    elif "--reintegrate" in sys.argv[2:]:
        submit(Path(sys.argv[1]),["integrated"],phase="reintegrate")
    elif "--rollouts" in sys.argv[2:]:
        arm=sys.argv[3] if len(sys.argv)>3 else "hereditary"
        submit(Path(sys.argv[1]),[arm],phase="rollouts")
    elif "--sharded" in sys.argv[2:]:
        submit(Path(sys.argv[1]),[sys.argv[3]],phase="rollouts-sharded")
    elif "--bounded" in sys.argv[2:]:
        submit(Path(sys.argv[1]),["ancestor","hereditary"],phase="bounded")
    elif "--bounded-extension" in sys.argv[2:]:
        submit(Path(sys.argv[1]),["ancestor","hereditary"],phase="bounded-extension")
    elif "--entropy" in sys.argv[2:]:
        submit(Path(sys.argv[1]),["hereditary"],phase="entropy")
    else:
        submit(Path(sys.argv[1]),sys.argv[2:] or ["integrated","parametric","hereditary","deep"])
