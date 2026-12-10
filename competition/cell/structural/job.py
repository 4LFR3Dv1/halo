"""One bounded H200 qualification, with immutable inputs and private outputs."""
import json
import os
from pathlib import Path
import subprocess
import sys
from huggingface_hub import HfApi, get_token, snapshot_download

HERE=Path(__file__).resolve().parent
DATA="4lFREDv3/cell-structural-probe-dev01"
MODEL="Qwen/Qwen4-35B-A3B"
REV="c93e56b88723044caa5fb44d752795e41f7a0cc8"
HALO="f46dfdbb0bd1217101ed308fd449485d0602d01e"
FILES=["probe.json","run_probe.py","interface.py","job.py","METHOD.md"]


def submit():
    api=HfApi()
    assert api.whoami()["name"].lower()==DATA.split("/")[0].lower()
    api.create_repo(DATA,repo_type="dataset",private=True,exist_ok=True)
    assert api.dataset_info(DATA).private
    rev=api.upload_folder(repo_type="dataset",repo_id=DATA,folder_path=HERE,
                          path_in_repo="input",allow_patterns=FILES).oid
    command="""set -eu
mkdir -p /cell
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/$CELL_HALO -o /tmp/halo.tar.gz
tar -xzf /tmp/halo.tar.gz -C /workspace --strip-components=1
python -c "from huggingface_hub import snapshot_download;import os;snapshot_download(os.environ['CELL_DATA'],repo_type='dataset',revision=os.environ['CELL_INPUT'],local_dir='/cell',allow_patterns=['input/*'])"
export PYTHONPATH=/workspace
exec python -u /cell/input/job.py remote"""
    job=api.run_job(image="public.ecr.aws/whitecircle/halo:hopper-1.3.1",command=["bash","-lc",command],
                    env={"CELL_HALO":HALO,"CELL_DATA":DATA,"CELL_INPUT":rev},
                    secrets={"HF_TOKEN":get_token()},flavor="h200",timeout="40m",scheduling_timeout="20m",
                    attempts=1,name="cell-structural-probe",labels={"experiment":"cell-structural-dev01"})
    print(json.dumps({"job":job.id,"input":rev,"ancestor":REV,"namespace":DATA.split("/")[0]}),flush=True)


def remote():
    print("Loading ancestor",REV,flush=True)
    path=snapshot_download(MODEL,revision=REV,local_dir="/tmp/cell-model",
                           allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"],max_workers=8)
    out=Path("/cell/out");out.mkdir(exist_ok=True)
    subprocess.run([sys.executable,"-u",str(HERE/"run_probe.py")],cwd="/workspace",check=True,
                   env=dict(os.environ,CELL_OUTPUT=str(out),CELL_MODEL=path,TOKENIZERS_PARALLELISM="false",
                            PYTHONPATH="/workspace",HF_HUB_OFFLINE="1"))
    api=HfApi()
    assert api.dataset_info(DATA).private
    api.upload_folder(repo_id=DATA,repo_type="dataset",folder_path=out,path_in_repo="results/"+os.environ["CELL_INPUT"],
                      commit_message="Attach measured control and writer checkpoints")


if __name__=="__main__":
    {"submit":submit,"remote":remote}[sys.argv[1]]()
