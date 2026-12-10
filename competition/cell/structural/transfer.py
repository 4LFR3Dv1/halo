"""Frozen out-of-task review of independently graded patches, without updates."""
import json
import os
from pathlib import Path
import sys
from huggingface_hub import HfApi, get_token, snapshot_download, hf_hub_download
from job import DATA, HALO, HERE, MODEL, REV

TRAIN_INPUT="405dd9f76cd886e9f6c2b9b061829f032e661896"
TRAIN_RESULT=json.loads((HERE/"receipt.json").read_text())["result_revision"]


def submit():
    api=HfApi()
    assert api.dataset_info(DATA).private
    files=["transfer.py","transfer.json","run_probe.py","job.py","interface.py","receipt.json"]
    rev=api.upload_folder(repo_id=DATA,repo_type="dataset",folder_path=HERE,path_in_repo="review-input",
                          allow_patterns=files).oid
    cmd="""set -eu
mkdir -p /cell
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/$CELL_HALO -o /tmp/halo.tar.gz
tar -xzf /tmp/halo.tar.gz -C /workspace --strip-components=1
python -c "import os;from huggingface_hub import snapshot_download;snapshot_download(os.environ['CELL_DATA'],repo_type='dataset',revision=os.environ['CELL_INPUT'],local_dir='/cell',allow_patterns=['review-input/*'])"
export PYTHONPATH=/workspace
exec python -u /cell/review-input/transfer.py remote"""
    j=api.run_job(image="public.ecr.aws/whitecircle/halo:hopper-1.3.1",command=["bash","-lc",cmd],
                  env={"CELL_DATA":DATA,"CELL_INPUT":rev,"CELL_HALO":HALO,"CELL_MODEL":"/tmp/cell-model","CELL_OUTPUT":"/cell/out"},
                  secrets={"HF_TOKEN":get_token()},flavor="h200",timeout="30m",scheduling_timeout="20m",
                  attempts=1,name="cell-structural-transfer",labels={"experiment":"cell-structural-dev01"})
    print(json.dumps({"job":j.id,"revision":rev}),flush=True)


def remote():
    import hashlib
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from halo.model_loading.finalization import finalize_loaded_model
    from halo.model_loading.model_preparation import apply_family_patches,auto_load_model,resolve_build_config
    from interface import Interface
    from run_probe import measure
    local=snapshot_download(MODEL,revision=REV,local_dir=os.environ["CELL_MODEL"],
                           allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"],max_workers=8)
    cfg=resolve_build_config(local,revision=None,trust_remote_code=False)
    attn=apply_family_patches(cfg,"sdpa") or "sdpa"
    model=auto_load_model(local,config=cfg,text_only=True,dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation=attn)
    finalize_loaded_model(model,weights_dir=local);model.requires_grad_(False).eval()
    tok=AutoTokenizer.from_pretrained(local,subfolder="tokenizer-compat")
    tokens=[tok.encode(s,add_special_tokens=False)[0] for s in ("No","Yes")]
    rows=json.loads((HERE/"transfer.json").read_text())
    for r in rows:
        report="; ".join(f"{k}: {['failed','passed'][bit]}" for k,bit in zip(r["checks"],r["bits"]))
        prompt=f"Review a proposed change to {r['repo']}. Contract: {r['issue']}\nModule:\n{r['code']}\nPublic smoke checks: {report}. Does this implementation satisfy the contract? Answer Yes or No."
        r["ids"]=tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=True,add_generation_prompt=True,
                                         return_dict=True,reasoning_effort="off")["input_ids"]
        r["rule"]="review"
    scores={"ancestor":measure(model,None,rows,"correct",tokens)}
    receipt=json.loads((HERE/"receipt.json").read_text())
    for arm in ("structural","lora"):
        f=Path(hf_hub_download(DATA,f"results/{TRAIN_INPUT}/{arm}.safetensors",repo_type="dataset",revision=TRAIN_RESULT))
        assert hashlib.sha256(f.read_bytes()).hexdigest()==receipt["adapters"][arm]["sha256"]
        port=Interface(model,arm=="structural").to("cuda")
        port.load_state_dict(load_file(str(f)))
        for condition in (("correct","zero","shuffle") if arm=="structural" else ("correct",)):
            scores[arm+"_"+condition]=measure(model,port,rows,condition,tokens)
    data={"scores":scores,"cases":[{k:v for k,v in r.items() if k not in ("code","ids","issue")} for r in rows]}
    path=Path("/tmp/transfer-results.json");path.write_text(json.dumps(data,indent=2))
    HfApi().upload_file(path_or_fileobj=path,path_in_repo="review-results/"+os.environ["CELL_INPUT"]+".json",
                        repo_id=DATA,repo_type="dataset",commit_message="Record frozen transfer scores")
    print({k:v["binary_correct"] for k,v in scores.items()},flush=True)


if __name__=="__main__":
    {"remote":remote,"submit":submit}[sys.argv[1]]()
