"""Launch one private, time-limited H200 integration job, or collect its existing receipt."""

import argparse
from base64 import b64encode
from pathlib import Path
import json

from huggingface_hub import HfApi, get_token

from bundle import read_json, sha256
from qualify_h100 import IMAGE, SCRIPT, archive
from qualify_h200_hf import ENTRYPOINT, FLAVOR, PRICE, monitor, write_json


def main(bundle, dataset, out, collect):
    api=HfApi()
    receipt=out/'hf-receipt.json'
    if collect:
        monitor(api,out,read_json(receipt),'CELL_GRPO_RECORD ')
        return
    out.mkdir(parents=True,exist_ok=False)
    lineage=read_json(bundle/'lineage.json')
    repo=lineage['artifacts']['experts-psd']['repo']
    if PRICE!=5.0 or not api.dataset_info(repo).private:
        raise ValueError('Unexpected H200 price or storage visibility')
    flavor=next(x for x in api.list_jobs_hardware() if x.name==FLAVOR)
    if flavor.unit_label!='minute' or not 0 < flavor.unit_cost_usd*60 <= PRICE:
        raise ValueError('Provider price differs from the frozen H200 rate')
    data_hash=sha256(dataset)
    prefix='halo-grpo-probe/'+data_hash[:12]
    input_file=prefix+'/ramda.zip'
    commit=api.upload_file(path_or_fileobj=dataset,path_in_repo=input_file,repo_id=repo,repo_type='dataset',
                           commit_message='Stage verified private Ramda groups for Halo offline GRPO')
    plan=dict(repo=repo,prefix=prefix,input_file=input_file,input_revision=commit.oid,input_sha256=data_hash)
    here=Path(__file__).resolve().parent
    shell,_,_=SCRIPT.rpartition('unset HF_TOKEN')
    shell+='export CELL_GRPO_TOKEN="$HF_TOKEN"\nunset HF_TOKEN\nexec python -u runtime/halo_grpo_probe.py\n'
    extra={'grpo-plan.json':json.dumps(plan)}
    for name in ('halo_sft_smoke.py','halo_grpo_probe.py'):
        extra['runtime/'+name]=(here/name).read_bytes()
    payload=b64encode(archive(bundle,extra_files=extra,run_script=shell)).decode('ascii')
    record=dict(**plan,hardware=FLAVOR,price_usd_per_hour=PRICE,timeout_minutes=11,attempts=1,
                maximum_gpu_usd=11*PRICE/60)
    write_json(receipt,record)
    job=api.run_job(image=IMAGE,command=['python','-u','-c',ENTRYPOINT,payload],flavor=FLAVOR,
        timeout='11m',scheduling_timeout='3m',attempts=1,name='cell-genesis-halo-grpo-probe',
        env={'HF_XET_HIGH_PERFORMANCE':'1','HF_HUB_DISABLE_PROGRESS_BARS':'1',
             'CELL_STAGE_PROFILES':json.dumps({'Cell-Genesis-35B-Hereditary':'post-psd'})},
        secrets={'HF_TOKEN':get_token()})
    record.update(job_id=job.id,url=job.url)
    write_json(receipt,record)
    print(job.url,flush=True)
    monitor(api,out,record,'CELL_GRPO_RECORD ')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('bundle','dataset','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--collect',action='store_true')
    args=parser.parse_args()
    main(args.bundle,args.dataset,args.output,args.collect)
