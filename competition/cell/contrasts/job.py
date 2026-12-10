"""Stage a sealed private pilot on one H200, with immutable code, data and ancestor."""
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


def submit(data,confirm=False):
    import hashlib
    assert hashlib.sha256(data.read_bytes()).hexdigest()==json.loads((HERE/"seal.json").read_text())["sha256"]
    api=HfApi()
    assert api.dataset_info(DATA).private
    with tempfile.TemporaryDirectory() as tmp:
        for f in ["pilot.py","job.py","METHOD.md","seal.json","transfer-cases.json"]:
            shutil.copy(HERE/f,tmp)
        for f in ["interface.py","run_probe.py"]:
            shutil.copy(HERE.parent/"structural"/f,tmp)
        shutil.copy(data,Path(tmp)/"pairs.json")
        if confirm:
            for f in ["confirm.py","confirmation-cases.json","receipt.json"]:
                shutil.copy(HERE/f,tmp)
            shutil.copy(data.with_name("confirmation.json"),tmp)
        rev=api.upload_folder(repo_id=DATA,repo_type="dataset",folder_path=tmp,path_in_repo="gen1-input").oid
    command="""set -eu
mkdir -p /cell/out
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/$CELL_HALO -o /tmp/halo.tar.gz
tar -xzf /tmp/halo.tar.gz -C /workspace --strip-components=1
python -c "from huggingface_hub import snapshot_download;import os;snapshot_download(os.environ['CELL_DATA'],repo_type='dataset',revision=os.environ['CELL_INPUT'],local_dir='/cell',allow_patterns=['gen1-input/*'])"
export PYTHONPATH=/workspace
exec python -u /cell/gen1-input/job.py remote"""
    job=api.run_job(image="public.ecr.aws/whitecircle/halo:hopper-1.3.1",command=["bash","-lc",command],
                    flavor="h200",timeout="50m",scheduling_timeout="20m",attempts=1,name="cell-generation-one",
                    env={"CELL_HALO":HALO,"CELL_INPUT":rev,"CELL_DATA":DATA,"CELL_OUTPUT":"/cell/out",
                         "CELL_ENTRY":"confirm.py" if confirm else "pilot.py"},
                    secrets={"HF_TOKEN":get_token()})
    print(json.dumps(dict(job=job.id,input=rev)),flush=True)


def remote():
    path=snapshot_download(MODEL,revision=REV,local_dir="/tmp/qwen",allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"])
    entry=os.environ.get("CELL_ENTRY","pilot.py")
    if entry=="confirm.py":
        receipt=json.loads((HERE/"receipt.json").read_text())
        snapshot_download(DATA,repo_type="dataset",revision=receipt["result"],local_dir="/cell/adapters",
                          allow_patterns=[receipt["prefix"]+"*.safetensors"])
    try:
        subprocess.run([sys.executable,"-u",str(HERE/entry)],check=True,cwd="/workspace",
                       env=dict(os.environ,CELL_MODEL=path,HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false"))
    finally:
        out=Path(os.environ["CELL_OUTPUT"])
        if any(out.iterdir()):
            HfApi().upload_folder(repo_id=DATA,repo_type="dataset",folder_path=out,path_in_repo="gen1-results/"+os.environ["CELL_INPUT"])


if __name__=="__main__":
    if sys.argv[1]=="remote":
        remote()
    else:
        submit(Path(sys.argv[1]),"--confirm" in sys.argv[2:])
