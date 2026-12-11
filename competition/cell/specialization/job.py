"""Stage one immutable experiment and launch one H200 per independent update."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from huggingface_hub import HfApi, get_token, snapshot_download

HERE = Path(__file__).resolve().parent
REPO = "4lFREDv3/cell-structural-probe-dev01"
MODEL = "Qwen/Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
HALO = "f46dfdbb0bd1217101ed308fd449485d0602d01e"


def submit(lab, arms):
    api = HfApi()
    assert api.dataset_info(REPO).private
    with tempfile.TemporaryDirectory() as tmp:
        for folder,names in [(HERE,["job.py","train.py","families.py","counterfactual.py","corpus-receipt.json","METHOD.md"]),
                             (HERE.parent/"upcycling",["live.py","growth_loader.py","depth.py","measurements.json"]),
                             (HERE.parent/"contrasts",["pilot.py","receipt.json"]),
                             (HERE.parent/"structural",["run_probe.py","interface.py"]),
                             (lab/"generation-one",["pairs.json"]),(lab,["scaling-code.json"])]:
            for name in names:
                shutil.copy(folder/name,tmp)
        if arms==['restore']:
            for name in ('restore.py','verify.py'):
                shutil.copy(HERE/name,tmp)
            scores=json.loads((HERE/'results.json').read_text())['arms']['experts']
            (Path(tmp)/'trained-receipt.json').write_text(json.dumps(scores))
        rev=api.upload_folder(repo_id=REPO,repo_type="dataset",folder_path=tmp,path_in_repo="scale-input").oid
    cmd="""set -eu
mkdir -p /cell/out
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/$CELL_HALO -o /tmp/halo.tar.gz
tar -xzf /tmp/halo.tar.gz -C /workspace --strip-components=1
python -c "from huggingface_hub import snapshot_download;import os;snapshot_download(os.environ['CELL_DATA'],repo_type='dataset',revision=os.environ['CELL_INPUT'],local_dir='/cell',allow_patterns=['scale-input/*'])"
export PYTHONPATH=/workspace
exec python -u /cell/scale-input/job.py remote"""
    record = HERE/("restore-job.json" if arms==['restore'] else "jobs.json")
    jobs = json.loads(record.read_text()) if record.exists() else []
    for arm in arms:
        j = api.run_job(image="public.ecr.aws/whitecircle/halo:hopper-1.3.1", command=["bash","-lc",cmd],
                        secrets={"HF_TOKEN":get_token()}, env={"CELL_INPUT":rev,"CELL_DATA":REPO,"CELL_HALO":HALO,
                        "CELL_OUTPUT":"/cell/out","CELL_ARM":arm},flavor="h200",timeout="60m",
                        scheduling_timeout="90m",attempts=1,name="cell-family-"+arm.lower())
        jobs.append(dict(arm=arm,id=j.id,input=rev))
        record.write_text(json.dumps(jobs,indent=2)+"\n")
        print(arm,j.id,flush=True)


def remote():
    rec=json.loads((HERE/"receipt.json").read_text())
    snapshot_download(REPO,repo_type="dataset",revision=rec["result"],local_dir="/cell/parents",
                      allow_patterns=[rec["prefix"]+"D.safetensors"])
    if os.environ["CELL_ARM"] in ("experts","restore"):
        g=json.loads((HERE/"measurements.json").read_text())["receipt"]
        snapshot_download(REPO,repo_type="dataset",revision=g["result_revision"],local_dir="/cell/delta",
                          allow_patterns=[g["prefix"]+"eight-experts.safetensors"])
    entry='train.py'
    if os.environ['CELL_ARM']=='restore':
        saved=json.loads((HERE/'trained-receipt.json').read_text())
        snapshot_download(REPO,repo_type='dataset',revision=saved['revision'],local_dir='/cell/trained',
                          allow_patterns=[saved['prefix']+name for name in ('weights.safetensors','router.safetensors')])
        entry='verify.py'
    model=snapshot_download(MODEL,revision=REV,local_dir="/tmp/ancestor",
                            allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"])
    try:
        subprocess.run([sys.executable,"-u",str(HERE/entry)],cwd="/workspace",check=True,
                       env=dict(os.environ,CELL_MODEL=model,HF_HUB_OFFLINE="1"))
    finally:
        out=Path(os.environ["CELL_OUTPUT"])
        if any(out.iterdir()):
            HfApi().upload_folder(repo_type="dataset",repo_id=REPO,folder_path=out,
                                  path_in_repo="scale-results/"+os.environ["CELL_INPUT"]+"/"+os.environ["CELL_ARM"])


if __name__=="__main__":
    if sys.argv[1]=="remote":
        remote()
    else:
        submit(Path(sys.argv[1]),sys.argv[2:] or ["experts","depth","lora10","lora3","D"])
