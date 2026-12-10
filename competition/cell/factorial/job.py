"""Run all conditions on a single private HF Job. Only public sources are fetched at runtime."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from huggingface_hub import HfApi, get_token, hf_hub_download, snapshot_download

D=Path(__file__).resolve().parent
ARMS=['skew_native','skew_mixed','even_native','even_mixed']
DATA=os.environ.get('CELL_MATRIX_DATA','4lFREDv3/cell-factorial-dev02-data')
ADAPTERS=os.environ.get('CELL_MATRIX_MODELS','4lFREDv3/cell-factorial-dev02-adapters')
BASE='f46dfdbb0bd1217101ed308fd449485d0602d01e'
REV='c93e56b88723044caa5fb44d752795e41f7a0cc8'
def count_tokens(src,model):
    from transformers import AutoTokenizer
    from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
    tok=AutoTokenizer.from_pretrained(model,subfolder='tokenizer-compat')
    collator=DataCollatorForCompletionOnlyLM(tokenizer=tok,response_prompt_template='<|im_start|>assistant\n')
    counts=Counter()
    for line in src.read_text().splitlines():
        messages=json.loads(line)['messages']
        ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,reasoning_effort='off',return_dict=True)['input_ids']
        assert len(ids)<=1536
        labels=collator([{'input_ids':ids}])['labels']
        key='clean' if 'clean' in json.loads(messages[-1]['content']) else 'witness'
        counts[key]+=int((labels[:,1:]!=-100).sum())
    return counts

def remote():
    root=Path('/cell')
    api=HfApi()
    assert api.dataset_info(DATA).private and api.model_info(ADAPTERS).private
    model=snapshot_download('Qwen/Qwen4-35B-A3B',revision=REV,local_dir='/tmp/cell-model',
                            allow_patterns=['*.json','tokenizer-compat/*','*.safetensors'])
    design=json.loads((root/'frozen/design.json').read_text())
    baseline=json.loads((root/'prior.json').read_text())
    env=dict(os.environ,CELL_MODEL=model,PYTHONPATH='/workspace',TOKENIZERS_PARALLELISM='false',WANDB_DISABLED='true',HF_HUB_OFFLINE='1',PYTHONUNBUFFERED='1')
    for arm in ['base',*ARMS]:
        frozen=root/'inputs'/arm;frozen.mkdir(parents=True,exist_ok=True)
        out=root/'outputs'/arm;out.mkdir(parents=True,exist_ok=True)
        for typ,source in [('eval','eval'),('train',ARMS[0] if arm=='base' else arm)]:
            src=root/'frozen'/(source+'.jsonl')
            assert hashlib.sha256(src.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==design['hashes']['factorial/frozen/'+src.name]
            shutil.copyfile(src,frozen/(typ+'.jsonl'))
        spec=dict(baseline,input_sha256={f.name:hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in frozen.glob('*.jsonl')})
        (frozen/'protocol.json').write_text(json.dumps(spec))
        run_env=dict(env,CELL_FROZEN=str(frozen),CELL_OUTPUT=str(out))
        for stage in (['base'] if arm=='base' else ['train','active']):
            print('MATRIX START',arm,stage,flush=True)
            subprocess.run([sys.executable,'/cell/worker.py',stage],env=run_env,cwd='/workspace',check=True)
            if stage=='train':
                adapter=Path(json.loads((out/'trained.json').read_text())['adapter'])
                api.upload_folder(repo_id=ADAPTERS,path_in_repo=arm,folder_path=adapter,allow_patterns=['adapter_config.json','adapter_model.safetensors'])
                counts=count_tokens(frozen/'train.jsonl',model)
                (out/'tokens.json').write_text(json.dumps(counts))
            api.upload_folder(repo_id=DATA,repo_type='dataset',path_in_repo='outputs/'+arm,folder_path=out,allow_patterns=['train.log','sft.yaml','tokens.json','trained.json','active.jsonl','base.jsonl'])
            print('MATRIX SAVED',arm,stage,flush=True)

def submit():
    api=HfApi()
    subprocess.run([sys.executable,str(D/'freeze.py')],check=True)
    for repo,typ in [(DATA,'dataset'),(ADAPTERS,'model')]:
        assert api.whoami()['name'].lower()==repo.split('/')[0].lower()
        api.create_repo(repo,repo_type=typ,private=True,exist_ok=True)
        assert api.repo_info(repo,repo_type=typ).private
        if any(f.startswith(('outputs/','even_','skew_')) for f in api.list_repo_files(repo,repo_type=typ)):raise RuntimeError('Select fresh private repos for a new run')
    with tempfile.TemporaryDirectory() as d:
        folder=Path(d)
        shutil.copytree(D/'frozen',folder/'frozen')
        shutil.copyfile(D.parent/'worker.py',folder/'worker.py')
        shutil.copyfile(D.parent/'frozen/protocol.json',folder/'prior.json')
        shutil.copyfile(__file__,folder/'job.py')
        revision=api.upload_folder(repo_id=DATA,repo_type='dataset',folder_path=folder).oid
    launch="""set -eu
mkdir -p /cell
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/$CELL_HALO -o /tmp/halo.tar.gz
tar -xzf /tmp/halo.tar.gz -C /workspace --strip-components=1
python -c "import os;from huggingface_hub import snapshot_download;snapshot_download(os.environ['CELL_MATRIX_DATA'],repo_type='dataset',revision=os.environ['CELL_INPUT_REV'],local_dir='/cell',allow_patterns=['job.py','worker.py','prior.json','frozen/*'])"
export PYTHONPATH=/workspace
exec python -u /cell/job.py remote"""
    j=api.run_job(image='public.ecr.aws/whitecircle/halo:hopper-1.3.1',command=['bash','-lc',launch],
                 env={'CELL_HALO':BASE,'CELL_MATRIX_DATA':DATA,'CELL_MATRIX_MODELS':ADAPTERS,'CELL_INPUT_REV':revision},
                 secrets={'HF_TOKEN':get_token()},flavor='h200',timeout='3h',scheduling_timeout='30m',attempts=1,name='cell-counterexamples-2x2')
    print('JOB',j.id,'INPUT',revision,flush=True)
def collect():
    api=HfApi()
    rev=api.dataset_info(DATA).sha
    out=D/'results';out.mkdir(exist_ok=True)
    for arm in ['base',*ARMS]:
        phase='base' if arm=='base' else 'active'
        for name in ([phase+'.jsonl'] if arm=='base' else [phase+'.jsonl','train.log','tokens.json','trained.json','sft.yaml']):
            f=hf_hub_download(DATA,'outputs/'+arm+'/'+name,repo_type='dataset',revision=rev)
            if name.endswith('.jsonl'):dst=out/(arm+'.jsonl')
            else:dst=out/arm/name
            dst.parent.mkdir(exist_ok=True);shutil.copyfile(f,dst)
    subprocess.run([sys.executable,str(D/'report.py')],check=True)
    print('EVIDENCE',rev,flush=True)
if __name__=='__main__':
    {'submit':submit,'remote':remote,'collect':collect}[sys.argv[1]]()
