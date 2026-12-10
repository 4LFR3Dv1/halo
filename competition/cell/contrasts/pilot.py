"""Five-arm pilot over a two-action executable edit space on one pinned Qwen4."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from run_probe import (Interface, AutoTokenizer, resolve_build_config, apply_family_patches,
                       auto_load_model, finalize_loaded_model)

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ["CELL_OUTPUT"])
SEED=260121
BATCH=2
G=8
RATE=0.0001
TEMP=1.5


def encode(tok,data):
    result=[]
    for row in data:
        for orientation in range(2):
            good_label="AB"[orientation]
            options=[row["good"],row["bad"]]
            if orientation:
                options.reverse()
            text=(f"Repository {row['repo']}. Request: {row['issue']}\nSource or tool observation:\n{row['window']}\n"
                  f"Choose the edit or anchor that satisfies this request.\nA: {options[0]}\nB: {options[1]}\nReturn only A or B.")
            def tokens(s):
                return tok.apply_chat_template([{"role":"user","content":s}],tokenize=True,return_dict=True,
                                               reasoning_effort="off",add_generation_prompt=True)["input_ids"]
            item=dict(id=row["id"],repo=row["repo"],answer=orientation,ids=tokens(text))
            if row["evidence"]:
                item["privileged"]=tokens(text+"\nPrivate verification for this training example: "
                                           +row["evidence"]+f" The verified action is {good_label}.")
            result.append(item)
    return result


def scores(model,port,batch,letters,field="ids"):
    width=max(len(x[field]) for x in batch)
    ids=torch.tensor([[0]*(width-len(x[field]))+x[field] for x in batch],device="cuda")
    mask=torch.tensor([[0]*(width-len(x[field]))+[1]*len(x[field]) for x in batch],device="cuda")
    pos=torch.full((len(batch),),width-1,device="cuda")
    ctx=nullcontext() if port is None else port.attached(model,pos,None)
    with ctx:
        logits=model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    return logits[:,letters],logits.detach().argmax(-1)


@torch.no_grad()
def evaluate(model,port,rows,letters):
    records=[]
    for i in range(0,len(rows),BATCH):
        batch=rows[i:i+BATCH]
        v,g=scores(model,port,batch,letters)
        for row,logit,token in zip(batch,v.cpu(),g.tolist(),strict=True):
            y=row["answer"]
            records.append(dict(id=row["id"],repo=row["repo"],order=y,correct=int(logit.argmax())==y,
                                unconstrained_next=token==letters[y],p=float(logit.softmax(-1)[y])))
    return records


def fresh(model):
    torch.manual_seed(SEED)
    return Interface(model,False).to("cuda")


@torch.no_grad()
def free_edits(model,port,tok,rows,cap=80):
    generations=[]
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for offset in range(0,len(rows),4):
        batch=rows[offset:offset+4]
        texts=[f"Implement this change in {r['repo']}: {r['issue']}\n{r['window']}\nReturn only the JavaScript source line replacing the placeholder comment. No markdown." for r in batch]
        seq=[tok.apply_chat_template([{"role":"user","content":s}],tokenize=True,return_dict=True,
                                     reasoning_effort="off",add_generation_prompt=True)["input_ids"] for s in texts]
        width=max(map(len,seq))
        ids=torch.tensor([[pad]*(width-len(x))+x for x in seq],device="cuda")
        mask=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in seq],device="cuda")
        ctx=nullcontext() if port is None else port.attached(model,torch.full((len(batch),),width-1,device="cuda"),None)
        with ctx:
            out=model.generate(input_ids=ids,attention_mask=mask,use_cache=True,do_sample=False,
                               max_new_tokens=cap,pad_token_id=pad,eos_token_id=tok.eos_token_id)
        for r,generated in zip(batch,out[:,width:].tolist(),strict=True):
            stopped=tok.eos_token_id in generated
            tokens=generated[:generated.index(tok.eos_token_id)] if stopped else generated
            generations.append({"id":r["id"],"text":tok.decode(tokens,skip_special_tokens=True),"stop":stopped})
    return generations


def train(model,port,train_rows,letters,epoch,method):
    optimizer=torch.optim.AdamW(port.parameters(),lr=RATE,weight_decay=0.)
    order=list(range(len(train_rows)))
    random.Random(SEED+epoch).shuffle(order)
    torch.manual_seed(SEED+epoch)
    metrics=[]
    for step in range(0,len(order),BATCH):
        group=[train_rows[k] for k in order[step:step+BATCH]]
        y=torch.tensor([r["answer"] for r in group],device="cuda")
        v,_=scores(model,port,group,letters)
        logp=F.log_softmax(v/TEMP,dim=-1)
        p=logp.exp()
        mixed=None
        if method=="sft":
            loss=F.nll_loss(logp,y)
        elif method=="psd":
            teacher=torch.tensor([r["teacher_logp"] for r in group],device="cuda")
            loss=(p*(logp-teacher)).sum(-1).mean()
        else:
            # One on-policy update per group. The importance ratio starts at one;
            # detaching old log-probabilities retains the GRPO policy gradient.
            with torch.no_grad():
                acts=torch.multinomial(p,G,replacement=True)
                rewards=(acts==y[:,None]).float()
                advantages=(rewards-rewards.mean(-1,keepdim=True))/rewards.std(-1,keepdim=True,unbiased=False).clamp_min(1e-6)
                old=logp.detach().gather(1,acts)
                mixed=int((rewards.std(-1)>0).sum())
            ratio=(logp.gather(1,acts)-old).exp()
            ref=torch.tensor([r["ref_logp"] for r in group],device="cuda")
            loss=-torch.minimum(ratio*advantages,ratio.clamp(0.8,1.2)*advantages).mean()+0.02*(p*(logp-ref)).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(port.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        metrics.append(dict(loss=float(loss.detach()),grad=float(norm),mixed=mixed))
    return metrics


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    path=os.environ["CELL_MODEL"]
    cfg=resolve_build_config(path,revision=None,trust_remote_code=False)
    attn=apply_family_patches(cfg,"sdpa") or "sdpa"
    model=auto_load_model(path,config=cfg,text_only=True,dtype=torch.bfloat16,
                          device_map={"":"cuda:0"},attn_implementation=attn)
    finalize_loaded_model(model,weights_dir=path)
    model.requires_grad_(False).eval()
    tok=AutoTokenizer.from_pretrained(path,subfolder="tokenizer-compat")
    letters=[tok.encode(x,add_special_tokens=False) for x in "AB"]
    assert all(len(x)==1 for x in letters)
    letters=[x[0] for x in letters]
    data=json.loads((HERE/"pairs.json").read_text())
    train_rows=encode(tok,data["train"]);test=encode(tok,data["transfer"])
    result={"seed":SEED,"letters":letters,"train_states":len(data["train"]),"transfer_states":len(data["transfer"]),"arms":{}}
    def record(arm,port,stages,parent=None):
        r=dict(transfer=evaluate(model,port,test,letters),stages=stages,parent=parent,
               edits=free_edits(model,port,tok,data["transfer"]))
        if port is not None:
            f=OUT/(arm+".safetensors")
            save_file({k:v.detach().cpu().contiguous() for k,v in port.state_dict().items()},str(f))
            r["sha256"]=hashlib.sha256(f.read_bytes()).hexdigest()
            restored=fresh(model)
            restored.load_state_dict(load_file(str(f)))
            assert evaluate(model,restored,test,letters)==r["transfer"]
        result["arms"][arm]=r
        (OUT/"results.json").write_text(json.dumps(result))
        print("arm",arm,"correct",sum(x["correct"] for x in r["transfer"]),flush=True)
    record("A",None,[])
    with torch.no_grad():
        for i in range(0,len(train_rows),BATCH):
            group=train_rows[i:i+BATCH]
            for field,dest in (("privileged","teacher_logp"),("ids","ref_logp")):
                v,_=scores(model,None,group,letters,field)
                for r,vals in zip(group,(v/TEMP).log_softmax(-1).tolist(),strict=True):
                    r[dest]=vals
    result["teacher_correct"]=sum(max(range(2),key=lambda j:r["teacher_logp"][j])==r["answer"] for r in train_rows)
    for arm,phases in (("B",["sft"]),("C",["psd"]),("D",["grpo"]),("E",["grpo","grpo"])):
        port=fresh(model)
        parent=None
        if arm=="D":
            f=OUT/"C.safetensors"
            parent=hashlib.sha256(f.read_bytes()).hexdigest()
            assert parent==result["arms"]["C"]["sha256"]
            port.load_state_dict(load_file(str(f)))
        stages=[]
        for i,method in enumerate(phases):
            begin=time.monotonic()
            metrics=train(model,port,train_rows,letters,i+int(arm=="D"),method)
            torch.cuda.synchronize()
            stages.append(dict(method=method,steps=metrics,seconds=time.monotonic()-begin))
        record(arm,port,stages,parent)
    assert evaluate(model,None,test,letters)==result["arms"]["A"]["transfer"]


if __name__=="__main__":
    main()
