"""Second-generation full-vocabulary training with isolated executable rewards."""
from contextlib import nullcontext
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from pilot import (AutoTokenizer,resolve_build_config,apply_family_patches,auto_load_model,
                   finalize_loaded_model,fresh,free_edits)
from reward import grade

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ["CELL_OUTPUT"])
CAP=192
GROUP=4
SEED=36017
TEMP=.85
RATE=.00006


def read(name):
    return json.loads((HERE/name).read_text())


def checksum(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def attach(model,port):
    # The ordinary LoRA port ignores residual position and message.
    return port.attached(model,None,None) if port is not None else nullcontext()


def encode(tok,text):
    return tok.apply_chat_template([{"role":"user","content":text}],tokenize=True,return_dict=True,
                                   add_generation_prompt=True,reasoning_effort="off")["input_ids"]


def prompt(task):
    return (f"Implement the entire JavaScript body of function run({task['args']}). "
            +task["issue"]+" Keep inputs unchanged. Return only the function body including its return statement. No wrappers or markdown.")


@torch.no_grad()
def sample(model,port,tok,requests,cap,stochastic=False):
    seq=[encode(tok,s) for s in requests]
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    width=max(map(len,seq))
    ids=torch.tensor([[pad]*(width-len(s))+s for s in seq],device="cuda")
    mask=torch.tensor([[0]*(width-len(s))+[1]*len(s) for s in seq],device="cuda")
    kw={"temperature":TEMP,"top_p":1.0,"top_k":0,"num_return_sequences":GROUP} if stochastic else {}
    with attach(model,port):
        out=model.generate(input_ids=ids,attention_mask=mask,use_cache=True,do_sample=stochastic,
                           repetition_penalty=1.,max_new_tokens=cap,pad_token_id=pad,eos_token_id=tok.eos_token_id,**kw)
    rec=[]
    for raw in out[:,width:].tolist():
        stop=tok.eos_token_id in raw
        ids=raw[:raw.index(tok.eos_token_id)+1] if stop else raw
        text=tok.decode(ids[:-1] if stop else ids,skip_special_tokens=True)
        rec.append(dict(ids=ids,text=text,stop=stop))
    return rec


def evaluate(model,port,tok,tasks):
    out=[]
    for k in range(0,len(tasks),4):
        subset=tasks[k:k+4]
        actions=sample(model,port,tok,[prompt(t) for t in subset],CAP)
        for t,a in zip(subset,actions,strict=True):
            out.append(dict(id=t["id"],text=a["text"],tokens=len(a["ids"]),stop=a["stop"],
                            **grade(t,a["text"],a["stop"])))
    return out


def distribution(model,port,pre,completion,width,pad):
    n=len(completion)
    ids=torch.tensor([pre+completion+[pad]*(width-n)],device="cuda")
    mask=torch.tensor([[1]*(len(pre)+n)+[0]*(width-n)],device="cuda")
    with attach(model,port):
        v=model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=width+1).logits[0,:n].float()
    return F.log_softmax(v/TEMP,dim=-1)


def save(port,name):
    file=OUT/(name+".safetensors")
    save_file({k:v.detach().cpu().contiguous() for k,v in port.state_dict().items()},str(file))
    return checksum(file)


def auxiliary(model,port,tok,example,active):
    pre=encode(tok,f"Implement this change in {example['repo']}: {example['issue']}\n{example['window']}\nReturn only the JavaScript source line replacing the placeholder comment. No markdown.")
    target=tok.encode(example["good"],add_special_tokens=False)+[tok.eos_token_id]
    if not active:
        # Identical shape and work, unrelated token IDs, zero contribution.
        filler=tok.encode("x",add_special_tokens=False)[0]
        pre=[filler]*len(pre);target=[filler]*len(target)
    logp=distribution(model,port,pre,target,len(target),tok.eos_token_id)
    loss=F.nll_loss(logp,torch.tensor(target,device="cuda"))
    (loss*(.25 if active else 0.)).backward()
    return len(pre),len(target),float(loss.detach()) if active else None


def update(model,port,tok,task,teacher_body,optimizer,arm,seed,replay):
    torch.manual_seed(seed)
    text=prompt(task)
    acts=sample(model,port,tok,[text],CAP,True)
    scores=[grade(task,a["text"],a["stop"]) for a in acts]
    rewards=torch.tensor([s["reward"] for s in scores],device="cuda")
    advantages=(rewards-rewards.mean())/rewards.std(unbiased=False).clamp_min(1e-6)
    pre=encode(tok,text)
    privileged=encode(tok,text+"\nPrivate reference body, independently executed for this training task:\n"+teacher_body)
    optimizer.zero_grad(set_to_none=True)
    stats=[]
    for i,a in enumerate(acts):
        target=a["ids"]
        indices=torch.tensor(target,device="cuda")[:,None]
        with torch.no_grad():
            q=distribution(model,None,privileged,target,CAP,tok.eos_token_id)
        p=distribution(model,port,pre,target,CAP,tok.eos_token_id)
        token_logp=p.gather(1,indices)
        ratio=(token_logp-token_logp.detach()).exp()
        policy_loss=-(ratio*advantages[i]).mean()
        kl=(p.exp()*(p-q)).sum(-1).mean()
        ((policy_loss+.15*kl)/GROUP).backward()
        stats.append(dict(tokens=len(target),text=a["text"],stop=a["stop"],kl=float(kl.detach()),**scores[i]))
        del p,q,kl,token_logp,ratio,policy_loss
    aux=auxiliary(model,port,tok,replay,arm=="I") if replay is not None else None
    norm=torch.nn.utils.clip_grad_norm_(port.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return dict(task=task["id"],seed=seed,actions=stats,gradient=float(norm),aux=aux,
                student_prefix_tokens=len(pre),teacher_prefix_tokens=len(privileged))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    arm=os.environ["ARM"];parent={"F":"A","G":"C","H":"D","I":"D"}[arm]
    rec=read("receipt.json");path=os.environ["CELL_MODEL"]
    cfg=resolve_build_config(path,revision=None,trust_remote_code=False)
    attn=apply_family_patches(cfg,"sdpa") or "sdpa"
    model=auto_load_model(path,config=cfg,text_only=True,dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation=attn)
    finalize_loaded_model(model,weights_dir=path);model.requires_grad_(False).eval()
    tok=AutoTokenizer.from_pretrained(path,subfolder="tokenizer-compat")
    port=fresh(model)
    parent_sha=rec["ancestor"]
    if parent!="A":
        source=Path("/cell/parents")/rec["prefix"]/(parent+".safetensors")
        assert checksum(source)==rec["per_arm"][parent]
        port.load_state_dict(load_file(str(source)));parent_sha=checksum(source)
    tasks=read("tasks.json");refs=read("teacher.json")
    tr=[t for t in tasks if t["split"]=="train"]
    ev=[t for t in tasks if t["split"]=="eval"]
    probe=[t for t in tasks if t["split"]=="probe_train"]
    pev=[t for t in tasks if t["split"]=="probe_eval"]
    pairs=read("pairs.json")
    bank=[r for r in pairs["train"] if r["kind"]=="preservation"]
    assert len(bank)==21 and len({r["id"] for r in bank})==21
    random.Random(SEED).shuffle(bank)
    result=dict(arm=arm,parent=parent,parent_sha=parent_sha,cap=CAP,group=GROUP,engine=version("quickjs"),updates=[],probe_updates=[])
    def persist():
        (OUT/"outcome.json").write_text(json.dumps(result))
    result["pre"]=evaluate(model,port,tok,ev)
    result["old_pre"]=free_edits(model,port,tok,pairs["transfer"],240)
    persist();print("parent evaluated",arm,flush=True)
    optimizer=torch.optim.AdamW(port.parameters(),lr=RATE,weight_decay=0.)
    begin=time.monotonic()
    for epoch in range(2):
        schedule=list(tr);random.Random(SEED+epoch).shuffle(schedule)
        for t in schedule:
            j=len(result["updates"])
            result["updates"].append(update(model,port,tok,t,refs[t["id"]],optimizer,arm,SEED+100+j,bank[j]))
        torch.cuda.synchronize()
        if epoch==0:
            result["mid"]=evaluate(model,port,tok,ev)
        persist();print("epoch completed",arm,epoch+1,flush=True)
    result["main_seconds_including_mid_eval"]=time.monotonic()-begin
    result["sha256"]=save(port,arm)
    restored=fresh(model);restored.load_state_dict(load_file(str(OUT/(arm+".safetensors"))))
    assert all(torch.equal(a,b) for a,b in zip(port.parameters(),restored.parameters(),strict=True))
    port=restored
    result["post"]=evaluate(model,port,tok,ev)
    result["old_post"]=free_edits(model,port,tok,pairs["transfer"],240)
    result["probe_pre"]=evaluate(model,port,tok,pev)
    persist();print("main checkpoint verified",arm,flush=True)
    optimizer=torch.optim.AdamW(port.parameters(),lr=RATE,weight_decay=0.)
    for j,t in enumerate(probe):
        result["probe_updates"].append(update(model,port,tok,t,refs[t["id"]],optimizer,arm,SEED+500+j,None))
    result["probe_sha256"]=save(port,arm+"-probe")
    result["probe_post"]=evaluate(model,port,tok,pev)
    persist();print("finished",arm,flush=True)


if __name__=="__main__":
    main()
