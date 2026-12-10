"""Greedy unconstrained generation with the frozen functional writer."""
import json
from pathlib import Path
from contextlib import nullcontext
import hashlib
import torch
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from job import DATA
from interface import Interface
from run_probe import messages_for

HERE=Path(__file__).resolve().parent
CAP=320


@torch.no_grad()
def generate(model,tok,rows,save):
    rec=json.loads((HERE/"receipt.json").read_text())
    for r in rows:
        r["rule"]="repair"
        report="; ".join(f"{k}: {['failed','passed'][v]}" for k,v in zip(r["checks"],r["bits"]))
        prompt=(f"Maintain {r['repo']}. Contract: {r['issue']}\nCurrent module:\n{r['code']}\nPublic test results: {report}. "
                'If the code already meets the contract output KEEP. Otherwise repair it by outputting one JSON object '
                'with string fields old and new, replacing one exact unique substring in the module. No commentary.')
        r["ids"]=tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=True,return_dict=True,
                                         add_generation_prompt=True,reasoning_effort="off")["input_ids"]
    records=[]
    ports={}
    for arm in ("lora","structural"):
        path=Path(hf_hub_download(DATA,f"results/{rec['input_revision']}/{arm}.safetensors",repo_type="dataset",revision=rec["result_revision"]))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==rec["adapters"][arm]["sha256"]
        port=Interface(model,arm=="structural").to("cuda");port.load_state_dict(load_file(str(path)));ports[arm]=port
    for arm,cond in (("ancestor","correct"),("structural","correct"),("structural","zero"),("structural","shuffle"),("lora","correct")):
        bits=messages_for(rows,cond)
        for offset in range(0,len(rows),4):
            subset=rows[offset:offset+4];width=max(len(r["ids"]) for r in subset)
            pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            seq=torch.tensor([[pad]*(width-len(r["ids"]))+r["ids"] for r in subset],device="cuda")
            mask=torch.tensor([[0]*(width-len(r["ids"]))+[1]*len(r["ids"]) for r in subset],device="cuda")
            pos=torch.full((len(subset),),width-1,device="cuda")
            msgs=torch.tensor(bits[offset:offset+len(subset)],device="cuda")
            ctx=nullcontext() if arm=="ancestor" else ports[arm].attached(model,pos,msgs,prefill_only=True)
            with ctx:
                out=model.generate(input_ids=seq,attention_mask=mask,use_cache=True,
                                   do_sample=False,max_new_tokens=CAP,pad_token_id=pad,
                                   eos_token_id=tok.eos_token_id)
            for r,field,completion in zip(subset,bits[offset:],out[:,width:].tolist()):
                end=completion.index(tok.eos_token_id) if tok.eos_token_id in completion else len(completion)
                ids=completion[:end]
                records.append(dict(id=r["id"],arm=arm,condition=cond,message=field,
                                    text=tok.decode(ids,skip_special_tokens=True),ids=ids,
                                    truncated=end==CAP,stop="length" if end==CAP else "eos"))
            save(records)
        print("completed",arm,cond,flush=True)
    return records
