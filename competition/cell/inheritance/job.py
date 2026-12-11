"""Stage private immutable inputs and run each arm in an independent, equally sized H200 job."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from huggingface_hub import HfApi, get_token, snapshot_download

HERE=Path(__file__).resolve().parent
DATA="4lFREDv3/cell-structural-probe-dev01"
MODEL="Qwen/Qwen4-35B-A3B"
REV="c93e56b88723044caa5fb44d752795e41f7a0cc8"
HALO="f46dfdbb0bd1217101ed308fd449485d0602d01e"


def stage(lab):
    from suite import OFFSET_TASKS,SPAN_TASKS,MAP,MERGE,make
    assert json.loads((HERE/"tasks.json").read_text())==json.loads(json.dumps(make()))
    teacher={t[0]:(MAP if t in OFFSET_TASKS else MERGE)+t[-1] for t in OFFSET_TASKS+SPAN_TASKS if t[1] in ("train","probe_train")}
    api=HfApi()
    assert api.dataset_info(DATA).private
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        for f in ("job.py","tasks.json","reward.py","experiment.py","METHOD.md"):
            shutil.copy(HERE/f,p)
        for base,files in ((HERE.parent/"contrasts",["pilot.py","receipt.json"]),(HERE.parent/"structural",["interface.py","run_probe.py"])):
            for f in files:shutil.copy(base/f,p)
        data=lab/"generation-one"/"pairs.json"
        assert hashlib.sha256(data.read_bytes()).hexdigest()==json.loads((HERE.parent/"contrasts"/"seal.json").read_text())["sha256"]
        shutil.copy(data,p)
        (p/"teacher.json").write_text(json.dumps(teacher))
        rev=api.upload_folder(repo_type="dataset",repo_id=DATA,folder_path=tmp,path_in_repo="gen2-input").oid
    print(rev,flush=True)


def submit(rev,arms):
    api=HfApi();assert api.dataset_info(DATA).private
    cmd="""set -eu
mkdir -p /cell/out
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/$CELL_HALO -o /tmp/halo.tar.gz
tar -xzf /tmp/halo.tar.gz -C /workspace --strip-components=1
python -m pip install -q --only-binary=:all: --target /cell/engine quickjs==1.19.4
python -c "from huggingface_hub import snapshot_download;import os;snapshot_download(os.environ['CELL_DATA'],repo_type='dataset',revision=os.environ['CELL_INPUT'],local_dir='/cell',allow_patterns=['gen2-input/*'])"
export PYTHONPATH=/workspace:/cell/engine
exec python -u /cell/gen2-input/job.py remote"""
    for arm in arms:
        assert arm in "FGHI"
        job=api.run_job(image="public.ecr.aws/whitecircle/halo:hopper-1.3.1",command=["bash","-lc",cmd],
                        flavor="h200",timeout="55m",scheduling_timeout="75m",attempts=1,name="cell-inherit-"+arm.lower(),
                        env={"ARM":arm,"CELL_DATA":DATA,"CELL_HALO":HALO,"CELL_INPUT":rev,"CELL_OUTPUT":"/cell/out"},
                        secrets={"HF_TOKEN":get_token()})
        print(arm,job.id,flush=True)


def remote():
    rec=json.loads((HERE/"receipt.json").read_text())
    parent={"F":"A","G":"C","H":"D","I":"D"}[os.environ["ARM"]]
    if parent!="A":
        snapshot_download(DATA,repo_type="dataset",revision=rec["result"],local_dir="/cell/parents",
                          allow_patterns=[rec["prefix"]+parent+".safetensors"])
    path=snapshot_download(MODEL,revision=REV,local_dir="/tmp/model",allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"])
    try:
        subprocess.run([sys.executable,"-u",str(HERE/"experiment.py")],cwd="/workspace",check=True,
                       env=dict(os.environ,CELL_MODEL=path,HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false"))
    finally:
        out=Path(os.environ["CELL_OUTPUT"])
        if any(out.iterdir()):
            HfApi().upload_folder(repo_type="dataset",repo_id=DATA,folder_path=out,
                                 path_in_repo=f"gen2-results/{os.environ['CELL_INPUT']}/{os.environ['ARM']}")


if __name__=="__main__":
    if sys.argv[1]=="remote":remote()
    elif sys.argv[1]=="stage":stage(Path(sys.argv[2]))
    else:submit(sys.argv[2],sys.argv[3])
