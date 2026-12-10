"""Run the pinned Halo pilot in one HF Job; publish progress only to private Hub repositories."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from huggingface_hub import HfApi, get_token, snapshot_download

HERE=Path(__file__).resolve().parent
DATA='4lFREDv3/cell-counterexample-dev01-data'
ADAPTER='4lFREDv3/cell-counterexample-dev01-adapter'
REV='c93e56b88723044caa5fb44d752795e41f7a0cc8'
HALO='f46dfdbb0bd1217101ed308fd449485d0602d01e'
IMAGE='public.ecr.aws/whitecircle/halo:hopper-1.3.1'

def remote():
    api=HfApi()
    root=Path('/cell')
    out=root/'out';out.mkdir(exist_ok=True)
    model='/tmp/cell-model'
    print('Downloading pinned checkpoint',REV,flush=True)
    snapshot_download('Qwen/Qwen4-35B-A3B',revision=REV,local_dir=model,
                      allow_patterns=['*.json','tokenizer-compat/*','*.safetensors'],max_workers=8)
    env=dict(os.environ,CELL_MODEL=model,CELL_OUTPUT=str(out),PYTHONPATH='/workspace',TOKENIZERS_PARALLELISM='false',
             WANDB_DISABLED='true',HF_HUB_OFFLINE='1',PYTHONUNBUFFERED='1')
    for stage in ('base','train','active','removed'):
        print('START STAGE',stage,flush=True)
        subprocess.run([sys.executable,str(root/'worker.py'),stage],cwd='/workspace',env=env,check=True)
        if stage=='train':
            adapter=Path(json.loads((out/'trained.json').read_text())['adapter'])
            assert api.model_info(ADAPTER).private
            api.upload_folder(repo_id=ADAPTER,folder_path=adapter,allow_patterns=['adapter_config.json','adapter_model.safetensors'],
                              commit_message='Save first verified Cell LoRA adapter')
        assert api.dataset_info(DATA).private
        api.upload_folder(repo_type='dataset',repo_id=DATA,folder_path=out,path_in_repo='results',
                          allow_patterns=['base.jsonl','active.jsonl','removed.jsonl','trained.json','train.log','sft.yaml'],
                          commit_message='Save '+stage+' evidence')
        print('SAVED STAGE',stage,flush=True)

def submit():
    api=HfApi()
    assert api.whoami()['name'].lower()==DATA.split('/')[0].lower()
    for rid,typ in [(DATA,'dataset'),(ADAPTER,'model')]:
        api.create_repo(repo_id=rid,repo_type=typ,private=True,exist_ok=True)
        assert api.repo_info(rid,repo_type=typ).private
    commit=api.upload_folder(repo_type='dataset',repo_id=DATA,folder_path=HERE,
                         allow_patterns=['frozen/*','hf_job.py','worker.py'],
                         commit_message='Pin verified training rows and blind evaluation inputs')
    command='''set -eu
mkdir -p /cell
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/$CELL_HALO -o /tmp/cell-halo.tgz
tar -xzf /tmp/cell-halo.tgz -C /workspace --strip-components=1
python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ['CELL_DATA'],repo_type='dataset',revision=os.environ['CELL_REV'],local_dir='/cell',allow_patterns=['frozen/*','worker.py','hf_job.py'])"
exec python -u /cell/hf_job.py remote'''
    job=api.run_job(image=IMAGE,command=['bash','-lc',command],env={'CELL_DATA':DATA,'CELL_REV':commit.oid,'CELL_HALO':HALO},
                    secrets={'HF_TOKEN':get_token()},flavor='h200',timeout='3h',scheduling_timeout='30m',
                    attempts=1,name='cell-qwen4-counterexample',labels={'experiment':'cell-counterexample-dev01'})
    print('HF job',job.id,'input revision',commit.oid,flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['remote']:remote()
    elif sys.argv[1:]==['submit']:submit()
    else:raise SystemExit('Use submit or remote')
