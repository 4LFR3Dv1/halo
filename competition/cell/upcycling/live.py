"""Measure route inheritance, depth growth and zero-output LoRA expansion in the live descendant."""
import copy
import hashlib
import json
import os
from pathlib import Path
import traceback
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from pilot import (AutoTokenizer,resolve_build_config,apply_family_patches,auto_load_model,
                   finalize_loaded_model,fresh,free_edits)

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ["CELL_OUTPUT"])
LAYERS=[3,8,13,18,23,27,32,37]


def read(name):return json.loads((HERE/name).read_text())


from growth_loader import install_expert_delta


class Depth(nn.Module):
    def __init__(self,layer):
        super().__init__()
        self.block=copy.deepcopy(layer)
        assert self.block.self_attn.layer_idx==39
        self.block.self_attn.layer_idx=40
        self.alpha=nn.Parameter(torch.zeros((),device="cuda"))
        self.hits=0

    def forward(self,hidden_states,**kwargs):
        self.hits+=1
        transformed=self.block(hidden_states,**kwargs)
        return hidden_states+self.alpha.to(hidden_states.dtype)*(transformed-hidden_states)


@torch.no_grad()
def main():
    path=os.environ["CELL_MODEL"];cfg=resolve_build_config(path,revision=None,trust_remote_code=False)
    attn=apply_family_patches(cfg,"sdpa") or "sdpa"
    model=auto_load_model(path,config=cfg,text_only=True,dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation=attn)
    finalize_loaded_model(model,weights_dir=path);model.requires_grad_(False).eval()
    tok=AutoTokenizer.from_pretrained(path,subfolder="tokenizer-compat")
    rec=read("receipt.json");dpath=Path("/cell/parents")/rec["prefix"]/"D.safetensors"
    assert hashlib.sha256(dpath.read_bytes()).hexdigest()==rec["per_arm"]["D"]
    port=fresh(model);port.load_state_dict(load_file(str(dpath)))
    textmodel=next(m for m in model.modules() if hasattr(m,"layers") and isinstance(m.layers,nn.ModuleList) and len(m.layers)==40 and hasattr(m.layers[0],"mlp"))
    blocks={i:textmodel.layers[i].mlp for i in LAYERS}
    sources=read("capture-sources.json")
    retained=read("pairs.json")["transfer"]
    test=[r["source"] for r in sources if r["split"]=="eval"]+[retained[-1]["window"]]
    tensors=[tok(t,return_tensors="pt",max_length=256,truncation=True).input_ids.cuda() for t in test]
    def forward(x):
        return model(input_ids=x,use_cache=False,logits_to_keep=1).logits[0,-1].float().cpu()
    def capture_logits():return torch.stack([forward(x) for x in tensors])
    def edits():return free_edits(model,None,tok,retained,240)
    result={"parent_sha":rec["per_arm"]["D"],"layers":LAYERS,"errors":{}}
    def persist():(OUT/"results.json").write_text(json.dumps(result))
    def compare(x):
        return dict(exact=torch.equal(base,x),max_abs=float((x-base).abs().max()),relative_norm=float((x-base).norm()/base.norm()),
                    argmax_agreements=int((x.argmax(-1)==base.argmax(-1)).sum()),probes=len(base))
    with port.attached(model,None,None):
        base=capture_logits();result["D_edits"]=edits()
        def output():
            es=edits()
            return {"logits":compare(capture_logits()),"edits":es,"identical_text":sum(a==b for a,b in zip(es,result["D_edits"],strict=True))}
        # Widen the existing LoRA via separate zero-output branches. Remove them
        # before the depth and expert interventions, which both start from D.
        result["lora"]={}
        for rank in (105,379):
            hooks=[];new=nn.ModuleList()
            for key,name in port.paths.items():
                m=dict(model.named_modules())[name]
                down=nn.Linear(m.in_features,rank,bias=False,device="cuda",dtype=torch.float32)
                up=nn.Linear(rank,m.out_features,bias=False,device="cuda",dtype=torch.float32)
                nn.init.zeros_(up.weight);branch=nn.Sequential(down,up);new.append(branch)
                hooks.append(m.register_forward_hook(lambda mod,args,y,b=branch:y+b(args[0].float()).to(y.dtype)))
            try:
                result["lora"][str(rank)]={"total":302080+sum(p.numel() for p in new.parameters()),**output()}
            finally:
                for h in hooks:h.remove()
        persist();print("rank controls complete",flush=True)
        # Append a full independent decoder block. The original indices and
        # embeddings stay fixed. Its own attention cache is allocated at 40.
        cfgs=[]
        for c in [textmodel.config,model.config,getattr(model.config,"text_config",None)]:
            if c is not None and all(c is not t[0] for t in cfgs) and getattr(c,"num_hidden_layers",None)==40 and hasattr(c,"layer_types"):
                cfgs.append((c,c.num_hidden_layers,list(c.layer_types)))
        try:
            depth=Depth(textmodel.layers[39])
            for c,n,types in cfgs:c.num_hidden_layers=n+1;c.layer_types=types+[types[-1]]
            textmodel.layers.append(depth)
            result["depth"]={"source_layer":39,"index":40,"parameters":sum(p.numel() for p in depth.parameters()),"at_zero":output(),"forward_calls":depth.hits}
            depth.alpha.fill_(.01)
            result["depth"]["at_001"]=compare(capture_logits())
        except Exception:
            result["errors"]["depth"]=traceback.format_exc();print(result["errors"]["depth"],flush=True)
        finally:
            if len(textmodel.layers)==41:del textmodel.layers[-1]
            for c,n,types in cfgs:c.num_hidden_layers=n;c.layer_types=types
        assert torch.equal(base,capture_logits())
        persist();print("depth stage complete",flush=True)
        # Calibrate each independent parent and threshold on training source only.
        logs={i:[] for i in LAYERS}
        def observe(i):
            def hook(m,args,o):
                logs[i].append((o[0].detach().cpu(),o[2].detach().cpu()))
            return hook
        handles=[b.gate.register_forward_hook(observe(i)) for i,b in blocks.items()]
        try:
            for r in sources:
                if r["split"]=="train":
                    x=tok(r["source"],return_tensors="pt",truncation=True,max_length=256).input_ids.cuda()
                    forward(x)
        finally:
            for h in handles:h.remove()
        total0=sum(p.numel() for p in model.parameters())
        delta={};manifest={}
        for i,b in blocks.items():
            router=torch.cat([v[0] for v in logs[i]]);ids=torch.cat([v[1] for v in logs[i]])
            parent=int(ids.flatten().bincount(minlength=256).argmax())
            selected=(ids==parent).any(-1)
            cutoff=float(router[selected,parent].float().median())
            manifest[i]={"parent":parent,"threshold":cutoff,"calibration_tokens":len(ids),"parent_admissions":int(selected.sum())}
            for name in ("gate_up_proj","down_proj"):
                delta[f"{i}.{name}"]=getattr(b.experts,name)[parent].detach().cpu().contiguous()
            delta[f"{i}.router"]=b.gate.weight[parent:parent+1].detach().cpu().contiguous()
        f=OUT/"eight-experts.safetensors";save_file(delta,str(f))
        loaded=load_file(str(f));assert all(torch.equal(loaded[k],v) for k,v in delta.items())
        rules=install_expert_delta(blocks,manifest,loaded)
        result["experts"]={"parents":manifest,"added":sum(p.numel() for p in model.parameters())-total0,
                           "delta_sha256":hashlib.sha256(f.read_bytes()).hexdigest(),"modes":{}}
        assert result["experts"]["added"]==25182208
        for mode in ("dormant","family","flat"):
            for rule in rules.values():rule.mode=mode;rule.audit=True;rule.stats=[0]*4
            values=capture_logits()
            counters={i:r.stats[:] for i,r in rules.items()}
            for rule in rules.values():rule.audit=False
            es=edits()
            result["experts"]["modes"][mode]={"logits":compare(values),"routing":counters,"edits":es,
                        "identical_text":sum(a==b for a,b in zip(es,result["D_edits"],strict=True))}
            persist();print("routing",mode,"measured",flush=True)
        for rule in rules.values():rule.mode="family"
        before=capture_logits()
        for b in blocks.values():b.experts.down_proj[256].zero_()
        altered=capture_logits()
        result["experts"]["ablation_max_abs"]=float((altered-before).abs().max())
        persist()


if __name__=="__main__":main()
