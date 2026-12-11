"""Materialize Genesis and perform matched auxiliary code updates."""
import json
import os
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from network import Network,checked
from train import checksum,free_edits,read

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ["CELL_OUTPUT"])


class Update:
    def __init__(self,net):
        self.net=net
        self.weights=list(net.parts.parameters())
        self.master=[torch.nn.Parameter(p.detach().float().clone()) if p.dtype!=torch.float32 else p for p in self.weights]
        self.opt=torch.optim.AdamW(self.master,lr=1e-5,weight_decay=0.,foreach=False)

    def clear(self):
        self.opt.zero_grad(set_to_none=True)
        for p,m in zip(self.weights,self.master):
            if p is not m:
                p.grad=None

    @torch.no_grad()
    def step(self):
        for p,m in zip(self.weights,self.master):
            if p is not m and p.grad is not None:
                m.grad=p.grad.float()
                p.grad=None
        norm=float(torch.nn.utils.clip_grad_norm_(self.master,1.,error_if_nonfinite=True))
        self.opt.step()
        for p,m in zip(self.weights,self.master):
            if p is not m:
                p.copy_(m)
        self.net.sync()
        return norm


def loss(net,pre,target,reduce="mean"):
    ids=torch.tensor([pre+target[:-1]],device="cuda")
    logits=net.model(input_ids=ids,use_cache=False,logits_to_keep=len(target)).logits[0]
    return F.cross_entropy(logits.float(),torch.tensor(target,device="cuda"),reduction=reduce)


@torch.no_grad()
def readout(net):
    rows=read("scaling-code.json")["test"]
    values=[]
    for r in rows:
        pre=net.tok.encode(r["pre"],add_special_tokens=False)[-64:]
        target=net.tok.encode("\n"+r["target"],add_special_tokens=False)[:16]
        values.append(float(loss(net,pre,target)))
    return {"nll":sum(values)/len(values),"windows":values,
            "edits":free_edits(net.model,None,net.tok,read("pairs.json")["transfer"],240)}


def save(net,name):
    path=OUT/(name+".safetensors")
    save_file({k:v.detach().cpu().contiguous() for k,v in net.parts.state_dict().items()},str(path))
    routers=net.router()
    if routers:
        rpath=OUT/(name+"-router.safetensors")
        save_file(routers,str(rpath))
    return dict(weights=checksum(path),router=checksum(rpath) if routers else None)


def aux(net):
    source=HERE/"scaling-source-tokens.jsonl"
    assert checksum(source)==read("seal.json")["auxiliary"]["sha256"]
    choices=[json.loads(l)["ids"] for l in source.read_text().splitlines()]
    random.Random(6082).shuffle(choices)
    choices=choices[:int(os.environ.get("CELL_WINDOWS","512"))]
    upd=Update(net)
    results=dict(arm=net.arm,source_sha=checksum(source),windows=len(choices),tested_tokens=0,updates=[])
    start=time.monotonic()
    if net.family is not None:
        for f in net.family.values():
            f.mode="learned"
    for i in range(0,len(choices),8):
        batch=choices[i:i+8]
        n=sum(len(ids)-1 for ids in batch)
        upd.clear()
        v=0.
        for ids in batch:
            term=loss(net,ids[:1],ids[1:],reduce="sum")/n
            term.backward()
            v+=float(term.detach())
        norm=upd.step()
        results["tested_tokens"]+=n
        results["updates"].append(dict(nll=v,grad_norm=norm,tokens=n))
        if len(results["updates"])%8==0:
            print("aux",net.arm,"updates",len(results["updates"]),"tokens",results["tested_tokens"],"loss",v,flush=True)
    results["train_seconds"]=time.monotonic()-start
    results["checkpoint"]=save(net,"auxiliary")
    persist("auxiliary.json",results)
    results["after"]=readout(net)
    persist("auxiliary.json",results)


def persist(name,record):
    (OUT/name).write_text(json.dumps(record,indent=2)+"\n")


def integrated(net):
    if os.environ.get("CELL_PHASE")=="reintegrate":
        ck=read("auxiliary-checkpoints.json")
        root=Path("/cell/aux")
        state={}
        for arm in ("hereditary","deep"):
            row=ck[arm]
            state.update(checked(root/row["prefix"]/"auxiliary.safetensors",row["weights"]))
        net.restore(state)
        row=ck["hereditary"]
        router=checked(root/row["prefix"]/"auxiliary-router.safetensors",row["router"])
        for i,f in net.family.items():
            f.coef=router[f"{i}.coef"].cuda()
            f.bias=router[f"{i}.bias"].cuda()
    measures={}
    for mode in ("integrated","hereditary","D"):
        if mode!="integrated":
            net.depth.alpha.zero_()
        if mode=="D":
            for f in net.family.values():
                f.mode="parents"
        measures[mode]=readout(net)
        persist("integration.json",measures)
        print(mode,measures[mode]["nll"],flush=True)


if __name__=="__main__":
    n=Network(os.environ["CELL_MODEL"],os.environ["CELL_ARM"])
    with n.active():
        if n.arm=="integrated":
            with torch.no_grad():
                integrated(n)
        else:
            aux(n)
