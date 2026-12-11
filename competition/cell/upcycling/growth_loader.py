"""Restore an eight-block expert delta on the pinned, already loaded parent."""
import torch
from torch import nn
from torch.nn import functional as F


class ExtendedRouter:
    def __init__(self,idx,parent,cutoff):
        self.idx=idx;self.parent=parent;self.cutoff=cutoff
        self.mode="dormant";self.audit=False;self.stats=[0]*4

    def __call__(self,gate,args,outputs):
        logits,w,old=outputs
        x=args[0].reshape(-1,gate.hidden_dim)
        ids=old
        child_score=F.linear(x,gate.child_row).reshape(-1,1)
        if self.mode=="family":
            use=(old==self.parent)&(child_score>self.cutoff)
            ids=torch.where(use,256,old)
        elif self.mode=="flat":
            scores=torch.cat([logits,child_score],-1).softmax(-1,dtype=torch.float)
            w,ids=scores.topk(gate.top_k,dim=-1)
            if gate.norm_topk_prob:w=w/w.sum(-1,keepdim=True)
            w=w.to(logits.dtype)
        if self.audit:
            fam=torch.where(ids==256,self.parent,ids)
            lost=(~(old[:,:,None]==fam[:,None,:]).any(-1)).sum().item()
            self.stats=[a+b for a,b in zip(self.stats,[len(ids),int((old==self.parent).sum()),int((ids==256).sum()),int(lost)],strict=True)]
        # The block consumes weights and IDs. Flat and family modes expose their
        # effective logits to optional router observers as well.
        if self.mode=="dormant":extra=torch.full_like(child_score,-torch.inf)
        elif self.mode=="flat":extra=child_score
        else:
            take=child_score>self.cutoff
            extra=torch.where(take,logits[:,self.parent:self.parent+1],-torch.inf)
            logits=logits.clone()
            logits[:,self.parent:self.parent+1]=torch.where(take,-torch.inf,logits[:,self.parent:self.parent+1])
        return torch.cat([logits,extra],-1),w,ids


def install_expert_delta(blocks,manifest,tensors,mode="dormant"):
    if mode not in ("dormant","family","flat"):
        raise ValueError("Unknown expert routing mode")
    parents={int(k):v for k,v in manifest.items()}
    if set(blocks)!=set(parents):
        raise ValueError("Block indices do not match the growth manifest")
    expected={f"{i}.{name}" for i in blocks for name in ("gate_up_proj","down_proj","router")}
    if set(tensors)!=expected:
        raise ValueError("Incorrect set of incremental tensors")
    for i,b in blocks.items():
        parent=parents[i]["parent"]
        if b.experts.num_experts!=256 or not 0<=parent<256 or hasattr(b.gate,"child_row"):
            raise ValueError("The parent topology does not match")
        for name in ("gate_up_proj","down_proj","router"):
            ancestral=b.gate.weight[parent:parent+1] if name=="router" else getattr(b.experts,name)[parent]
            child=tensors[f"{i}.{name}"]
            if child.dtype!=ancestral.dtype or not torch.equal(ancestral.detach().cpu(),child.cpu()):
                raise ValueError(f"Bootstrap tensor does not match its declared parent: {i}.{name}")
    rules={}
    for i,b in blocks.items():
        for name in ("gate_up_proj","down_proj"):
            weight=getattr(b.experts,name)
            packed=torch.cat([weight,tensors[f"{i}.{name}"].to(weight).unsqueeze(0)],0)
            setattr(b.experts,name,nn.Parameter(packed,requires_grad=False))
        b.experts.num_experts=257
        b.gate.register_parameter("child_row",nn.Parameter(tensors[f"{i}.router"].to(b.gate.weight)))
        rule=ExtendedRouter(i,parents[i]["parent"],parents[i]["threshold"])
        rule.mode=mode
        b.gate.register_forward_hook(rule)
        rules[i]=rule
    return rules
