"""Offline PSD and group-relative reward updates on shared, executable repairs."""
import json
import os
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from transformers import LogitsProcessorList
from network import Network,checked
from runner import Update,persist,readout,save
from train import read


def chat(tok,message,effort="off"):
    return tok.apply_chat_template([{"role":"user","content":message}],tokenize=True,return_dict=True,
                                   reasoning_effort=effort,add_generation_prompt=True)["input_ids"]


def raw_logits(net,pre,selected):
    ids=torch.tensor([pre+selected[:-1]],device="cuda")
    logits=net.model(input_ids=ids,use_cache=False,logits_to_keep=len(selected)).logits[0]
    return logits.float()


def token_logps(net,pre,ids):
    logits=raw_logits(net,pre,ids)
    return F.log_softmax(logits,dim=-1).gather(1,torch.tensor(ids,device="cuda")[:,None])[:,0]


@torch.no_grad()
def sample(net,rows,name):
    tok=net.tok
    close=tok.convert_tokens_to_ids("</think>")
    assert close!=tok.unk_token_id
    out=[]
    for row in rows:
        pre=chat(tok,row["prompt"],"xhigh")
        bounded=name=="bounded"
        caps=(3072,) if bounded else (32768,65536)
        for retry,cap in enumerate(caps):
            torch.manual_seed(10673+int(row["id"][:6],16)+retry)
            batch=torch.tensor([pre]*4,device="cuda")
            if retry:
                batch=batch[pending]
            def close_reasoning(ids,scores):
                if ids.shape[-1]==len(pre)+2048:
                    open_reasoning=~(ids[:,len(pre):]==close).any(dim=-1)
                    scores[open_reasoning]=-torch.inf
                    scores[open_reasoning,close]=0
                return scores
            processors=LogitsProcessorList([close_reasoning]) if bounded else None
            generated=net.model.generate(input_ids=batch,attention_mask=torch.ones_like(batch),do_sample=True,
                                         temperature=.7,top_p=1.,top_k=0,max_new_tokens=cap,use_cache=True,
                                         pad_token_id=tok.eos_token_id,eos_token_id=tok.eos_token_id,
                                         logits_processor=processors)
            pending=[]
            for j,x in enumerate(generated[:,len(pre):].tolist()):
                rep=j if retry==0 else indices[j]
                finished=tok.eos_token_id in x
                body=x[:x.index(tok.eos_token_id)] if finished else x
                i=body.index(close) if close in body else None
                if not finished and retry==0 and not bounded:
                    pending.append(j)
                    continue
                out.append(dict(id=row["id"],variant=f"{net.arm}-{name}-{rep}",rep=rep,
                                stopped=finished and i is not None,
                                visible=tok.decode(body[i+1:],skip_special_tokens=True) if i is not None and finished else "",
                                reasoning=tok.decode(body[:i],skip_special_tokens=False) if i is not None else "",
                                tokens=len(body),cap=cap))
            if not pending:
                break
            indices=pending
        persist(name+"-panel.json",out)
        print("xhigh",net.arm,row["id"][:8],len(out),flush=True)


def fit(net):
    pack=read("repair-experiences.json")
    w=read("auxiliary-checkpoint.json")
    path=Path("/cell/aux")/w["prefix"]
    net.restore(checked(path/"auxiliary.safetensors",w["weights"]))
    if net.family is not None and "router" in w and w["router"]:
        router=checked(path/"auxiliary-router.safetensors",w["router"])
        for i,f in net.family.items():
            f.coef=router[f"{i}.coef"].cuda()
            f.bias=router[f"{i}.bias"].cuda()
    opt=Update(net)
    tok=net.tok
    order=list(pack)
    random.Random(7119).shuffle(order)
    examples=[]
    for row in order:
        neutral=chat(tok,row["prompt"])
        privileged=chat(tok,row["prompt"]+"\nA maintainer verified this replacement in execution:\n"+row["teacher"])
        trajectories=[]
        for r in row["neutral"]:
            ids=tok.encode(r["source"],add_special_tokens=False)
            if ids and len(ids)<=512:
                trajectories.append((ids+[tok.eos_token_id],r["reward"]))
        if trajectories:
            examples.append((row["id"],neutral,privileged,trajectories))
    result=dict(arm=net.arm,psd=[],grpo=[])
    # Use full distributions on the neutral proposals. The privileged teacher
    # observes the identical prefix of each proposed sequence and receives no gradient.
    for identity,neutral,privileged,trajectories in examples:
        opt.clear()
        value=0.
        tokens=0
        for ids,_ in trajectories:
            with torch.no_grad():
                teacher=F.log_softmax(raw_logits(net,privileged,ids),dim=-1)
            student=F.log_softmax(raw_logits(net,neutral,ids),dim=-1)
            term=(student.exp()*(student-teacher)).sum(dim=-1).mean()/len(trajectories)
            term.backward()
            value+=float(term.detach())
            tokens+=len(ids)
        norm=opt.step()
        result["psd"].append(dict(id=identity,kl=value,tokens=tokens,norm=norm))
    result["psd_checkpoint"]=save(net,"psd")
    persist("maintenance.json",result)
    print("PSD updates",len(result["psd"]),"tokens",sum(r["tokens"] for r in result["psd"]),flush=True)
    # A per-arm frozen reference for the offline importance ratios. The
    # completions were gathered on the hosted ancestor in the same context.
    mixed=[]
    with torch.no_grad():
        for identity,neutral,_,trajectories in examples:
            rewards=torch.tensor([r for _,r in trajectories],device="cuda")
            if len(rewards)<2 or float(rewards.std(unbiased=False))==0:
                continue
            advantage=(rewards-rewards.mean())/rewards.std(unbiased=False)
            refs=[token_logps(net,neutral,ids).cpu() for ids,_ in trajectories]
            mixed.append((identity,neutral,trajectories,advantage,refs))
    for identity,neutral,trajectories,advantage,refs in mixed:
        opt.clear()
        value=0.
        for j,((ids,_),ref) in enumerate(zip(trajectories,refs,strict=True)):
            current=token_logps(net,neutral,ids)
            ratio=(current-ref.cuda()).clamp(-8,8).exp()
            term=-torch.minimum(ratio*advantage[j],ratio.clamp(.8,1.2)*advantage[j]).mean()/len(trajectories)
            term.backward()
            value+=float(term.detach())
        norm=opt.step()
        result["grpo"].append(dict(id=identity,loss=value,group_size=len(trajectories),
                                   tokens=sum(len(x) for x,_ in trajectories),norm=norm))
    result["checkpoint"]=save(net,"maintenance")
    persist("maintenance.json",result)
    print("GRPO updates",len(result["grpo"]),"tokens",sum(r["tokens"] for r in result["grpo"]),flush=True)
    result["readout"]=readout(net)
    persist("maintenance.json",result)
    if os.environ.get("CELL_PHASE")=="publish":
        return
    sample(net,read("panel.json"),"maintenance")


if __name__=="__main__":
    net=Network(os.environ["CELL_MODEL"],os.environ["CELL_ARM"])
    with net.active():
        fit(net)
