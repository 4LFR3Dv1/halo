"""Run live structural qualification against D with frozen architectural inputs."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from huggingface_hub import HfApi,get_token,snapshot_download

HERE=Path(__file__).resolve().parent
DATA="4lFREDv3/cell-structural-probe-dev01"
MODEL="Qwen/Qwen4-35B-A3B"
REV="c93e56b88723044caa5fb44d752795e41f7a0cc8"
HALO="f46dfdbb0bd1217101ed308fd449485d0602d01e"


def submit(lab,restore=False):
    api=HfApi();assert api.dataset_info(DATA).private
    with tempfile.TemporaryDirectory() as tmp:
        for folder,names in [(HERE,["live.py","growth_loader.py","depth.py","structural_job.py","METHOD.md"]),
                             (HERE.parent/"contrasts",["pilot.py","receipt.json"]),
                             (HERE.parent/"structural",["run_probe.py","interface.py"]),
                             (HERE.parent/"evolution",["capture-sources.json"])]:
            for name in names:shutil.copy(folder/name,tmp)
        pairs=lab/"generation-one"/"pairs.json"
        assert hashlib.sha256(pairs.read_bytes()).hexdigest()==json.loads((HERE.parent/"contrasts"/"seal.json").read_text())["sha256"]
        shutil.copy(pairs,tmp)
        if restore:
            for name in ("restore_check.py","measurements.json"):
                shutil.copy(HERE/name,tmp)
        rev=api.upload_folder(repo_id=DATA,repo_type="dataset",folder_path=tmp,path_in_repo="growth-input").oid
    cmd="""set -eu
mkdir -p /cell/out
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/$CELL_HALO -o /tmp/halo.tar.gz
tar -xzf /tmp/halo.tar.gz -C /workspace --strip-components=1
python -c "from huggingface_hub import snapshot_download;import os;snapshot_download(os.environ['CELL_DATA'],repo_type='dataset',revision=os.environ['CELL_INPUT'],local_dir='/cell',allow_patterns=['growth-input/*'])"
export PYTHONPATH=/workspace
exec python -u /cell/growth-input/structural_job.py remote"""
    j=api.run_job(image="public.ecr.aws/whitecircle/halo:hopper-1.3.1",command=["bash","-lc",cmd],secrets={"HF_TOKEN":get_token()},
                  env={"CELL_INPUT":rev,"CELL_DATA":DATA,"CELL_HALO":HALO,"CELL_OUTPUT":"/cell/out",
                       "CELL_ENTRY":"restore_check.py" if restore else "live.py"},flavor="h200",
                  timeout="40m",scheduling_timeout="60m",attempts=1,name="cell-multiblock-growth")
    print(json.dumps({"job":j.id,"input":rev}),flush=True)


def remote():
    receipt=json.loads((HERE/"receipt.json").read_text())
    snapshot_download(DATA,repo_type="dataset",revision=receipt["result"],local_dir="/cell/parents",allow_patterns=[receipt["prefix"]+"D.safetensors"])
    entry=os.environ.get("CELL_ENTRY","live.py")
    if entry=="restore_check.py":
        growth=json.loads((HERE/"measurements.json").read_text())["receipt"]
        snapshot_download(DATA,repo_type="dataset",revision=growth["result_revision"],local_dir="/cell/delta",
                          allow_patterns=[growth["prefix"]+"eight-experts.safetensors"])
    path=snapshot_download(MODEL,revision=REV,local_dir="/tmp/ancestor",allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"])
    try:
        subprocess.run([sys.executable,"-u",str(HERE/entry)],cwd="/workspace",check=True,env=dict(os.environ,CELL_MODEL=path,HF_HUB_OFFLINE="1"))
    finally:
        out=Path(os.environ["CELL_OUTPUT"])
        if any(out.iterdir()):
            HfApi().upload_folder(repo_type="dataset",repo_id=DATA,folder_path=out,path_in_repo="growth-results/"+os.environ["CELL_INPUT"])


if __name__=="__main__":
    if sys.argv[1]=="remote":remote()
    else:submit(Path(sys.argv[1]),"--restore" in sys.argv[2:])
