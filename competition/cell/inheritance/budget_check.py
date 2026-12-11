"""Read-only sensitivity at 512 tokens, with the same prompts, grader and saved weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
from huggingface_hub import HfApi,get_token,snapshot_download


def submit():
    here=Path(__file__).resolve().parent
    receipt=json.loads((here/"receipt.json").read_text())
    data=receipt["dataset"];api=HfApi();assert api.dataset_info(data).private
    rev=api.upload_file(repo_id=data,repo_type="dataset",path_in_repo="gen2-budget/budget_check.py",path_or_fileobj=__file__).oid
    cmd="""set -eu
mkdir -p /cell/out
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/f46dfdbb0bd1217101ed308fd449485d0602d01e -o /tmp/halo.tar.gz
tar -xzf /tmp/halo.tar.gz -C /workspace --strip-components=1
python -m pip install -q --only-binary=:all: --target /cell/engine quickjs==1.19.4
python -c "from huggingface_hub import snapshot_download;import os; d=os.environ['DATA'];snapshot_download(d,repo_type='dataset',revision=os.environ['INPUT'],local_dir='/cell',allow_patterns=['gen2-input/*']);snapshot_download(d,repo_type='dataset',revision=os.environ['BUDGET'],local_dir='/cell',allow_patterns=['gen2-budget/*'])"
export PYTHONPATH=/workspace:/cell/engine:/cell/gen2-input
exec python -u /cell/gen2-budget/budget_check.py remote"""
    job=api.run_job(image="public.ecr.aws/whitecircle/halo:hopper-1.3.1",command=["bash","-lc",cmd],
                    flavor="h200",timeout="45m",scheduling_timeout="55m",attempts=1,name="cell-recheck-code-budget",
                    secrets={"HF_TOKEN":get_token()},env={"INPUT":receipt["input"],"RESULT":receipt["result_revision"],
                          "DATA":data,"BUDGET":rev,"CELL_OUTPUT":"/cell/out","CELL_MODEL":"/tmp/model"})
    print(json.dumps(dict(job=job.id,revision=rev)),flush=True)


def remote():
    from safetensors.torch import load_file
    import hashlib
    import torch
    from experiment import (AutoTokenizer,resolve_build_config,apply_family_patches,auto_load_model,finalize_loaded_model,
                            fresh,prompt,sample,grade,read)
    data=os.environ["DATA"];inp=os.environ["INPUT"]
    rec=read("receipt.json");path=snapshot_download(rec["model"],revision=rec["ancestor"],local_dir="/tmp/model",
                         allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"])
    parent_dir=Path(snapshot_download(data,repo_type="dataset",revision=rec["result"],local_dir="/cell/old",allow_patterns=[rec["prefix"]+name+".safetensors" for name in ("C","D")]))
    results=Path(snapshot_download(data,repo_type="dataset",revision=os.environ["RESULT"],local_dir="/cell/new",
                             allow_patterns=[f"gen2-results/{inp}/*/*.safetensors",f"gen2-results/{inp}/*/outcome.json"]))
    cfg=resolve_build_config(path,revision=None,trust_remote_code=False);attn=apply_family_patches(cfg,"sdpa") or "sdpa"
    model=auto_load_model(path,config=cfg,text_only=True,dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation=attn)
    finalize_loaded_model(model,weights_dir=path);model.requires_grad_(False).eval()
    tok=AutoTokenizer.from_pretrained(path,subfolder="tokenizer-compat");tasks=read("tasks.json")
    out={}
    for name in ("A","C","D","F","G","H","I","F-probe","G-probe","H-probe","I-probe"):
        port=None
        if name!="A":
            if name in ("C","D"):
                file=parent_dir/rec["prefix"]/(name+".safetensors");expected=rec["per_arm"][name]
            else:
                root=results/"gen2-results"/inp/name[0]
                file=root/(name+".safetensors");rr=json.loads((root/"outcome.json").read_text())
                expected=rr["probe_sha256" if "-" in name else "sha256"]
            assert hashlib.sha256(file.read_bytes()).hexdigest()==expected
            port=fresh(model);port.load_state_dict(load_file(str(file)))
        splits=["probe_eval"] if "-" in name else ["eval"] if name in ("A","C","D") else ["eval","probe_eval"]
        out[name]={}
        for split in splits:
            subset=[t for t in tasks if t["split"]==split]
            scores=[]
            for i in range(0,len(subset),4):
                group=subset[i:i+4];acts=sample(model,port,tok,[prompt(t) for t in group],512)
                for t,a in zip(group,acts,strict=True):
                    scores.append(dict(id=t["id"],text=a["text"],stop=a["stop"],tokens=len(a["ids"]),**grade(t,a["text"],a["stop"])))
            out[name][split]=scores
        print("graded",name,flush=True)
    p=Path("/cell/out/budget.json");p.write_text(json.dumps(out))
    HfApi().upload_file(repo_id=data,repo_type="dataset",path_in_repo="gen2-budget-results/"+os.environ["BUDGET"]+"/budget.json",path_or_fileobj=str(p))


if __name__=="__main__":
    if sys.argv[1]=="remote":remote()
    else:submit()
