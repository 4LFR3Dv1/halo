"""Single-block expansion on actual Qwen4 router inputs; train only the new tensors."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def ffn(x, gate_up, down):
    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, down)


@torch.no_grad()
def capture(model, tok, sources):
    block = next(m for n,m in model.named_modules() if n.endswith("layers.27.mlp")
                 and hasattr(m,"gate") and tuple(m.gate.weight.shape)==(256,2048))
    captured = []
    def hook(module,args):
        captured.append(args[0].detach().reshape(-1,2048).float())
    h=block.gate.register_forward_pre_hook(hook)
    groups={"train":[],"eval":[]}
    try:
        for row in sources:
            captured.clear()
            ids=tok(row["source"],return_tensors="pt",truncation=True,max_length=1600).input_ids.to("cuda")
            model(input_ids=ids,use_cache=False,logits_to_keep=1)
            if len(captured)!=1:
                raise RuntimeError("Router hook did not run exactly once")
            x=captured[0]
            positions=torch.linspace(0,len(x)-1,min(len(x),160),device=x.device).long()
            groups[row["split"]].append(x[positions])
    finally:
        h.remove()
    return block,{k:torch.cat(v) for k,v in groups.items()}


@torch.no_grad()
def prepare(block,x,parent):
    logits=F.linear(x,block.gate.weight.float())
    ids=torch.argsort(logits,dim=1,descending=True,stable=True)[:,:8]
    top=logits.gather(1,ids)
    ex=block.experts
    assert ex.gate_up_proj.shape==(256,1024,2048) and ex.down_proj.shape==(256,2048,512)
    vec=torch.empty((len(x),8,2048),device=x.device)
    for expert in ids.unique().tolist():
        r,c=(ids==expert).nonzero(as_tuple=True)
        vec[r,c]=ffn(x[r],ex.gate_up_proj[expert].float(),ex.down_proj[expert].float())
    norm=bool(block.gate.norm_topk_prob)
    weights=top.softmax(-1) if norm else logits.softmax(-1).gather(1,ids)
    base=(weights[:,:,None]*vec).sum(1)
    return dict(x=x,top=top,vec=vec,base=base,lse=logits.logsumexp(1),
                target=base/weights.sum(1,keepdim=True),parent_selected=(ids==parent).any(1),
                parent_last=ids[:,-1]==parent)


class Copy(nn.Module):
    def __init__(self,b,parent):
        super().__init__()
        self.gate_up=nn.Parameter(b.experts.gate_up_proj[parent].detach().float().clone())
        self.down=nn.Parameter(b.experts.down_proj[parent].detach().float().clone())
        self.router=nn.Parameter(b.gate.weight[parent].detach().float().clone())

    def forward(self,d,alpha,normalize):
        y=ffn(d["x"],self.gate_up,self.down)
        if alpha==0:
            return d["base"],y,torch.zeros(len(y),device=y.device,dtype=torch.bool)
        score=d["x"]@self.router+math.log(alpha)
        use=score>d["top"][:,-1]
        last=torch.where(use,score,d["top"][:,-1])
        top=torch.cat((d["top"][:,:-1],last[:,None]),1)
        weights=top.softmax(-1) if normalize else (top-torch.logaddexp(d["lse"],score)[:,None]).exp()
        vals=torch.cat((d["vec"][:,:-1],torch.where(use[:,None],y,d["vec"][:,-1])[:,None,:]),1)
        return (vals*weights[:,:,None]).sum(1),y,use


def exposure(strategy,step):
    if strategy=="conventional":return 1.
    if strategy=="dormant":return float(step>=16)
    return step/16


def investigate(model,tok,sources,select_active=False):
    block,groups=capture(model,tok,sources)
    train_ids=F.linear(groups["train"],block.gate.weight.float()).argsort(dim=1,descending=True,stable=True)[:,:8]
    counts=train_ids.flatten().bincount(minlength=256)
    parent=int(counts.argmax()) if select_active else 0
    train,test=[prepare(block,groups[k],parent) for k in ("train","eval")]
    norm=bool(block.gate.norm_topk_prob)
    generator=torch.Generator(device="cpu").manual_seed(1917)
    batches=[torch.randint(len(train["x"]),(32,),generator=generator).cuda() for _ in range(16)]
    result={"n_train":len(train["x"]),"n_eval":len(test["x"]),"normalized":norm,
            "parent":parent,"train_parent_selected":int(counts[parent]),
            "eval_parent_selected":int(test["parent_selected"].sum()),"strategies":{}}
    for name in ("conventional","dormant","progressive"):
        child=Copy(block,parent)
        opt=torch.optim.AdamW(child.parameters(),lr=0.00003,weight_decay=0.)
        trajectory=[]
        def measure(step,alpha):
            with torch.no_grad():
                out,shadow,used=child(test,alpha,norm)
                return dict(step=step,alpha=alpha,admitted=int(used.sum()),
                            parent_displaced=int((used & test["parent_last"]).sum()),
                            exact=bool(torch.equal(out,test["base"])),
                            relative_rms=float((out-test["base"]).norm()/test["base"].norm()),
                            shadow_relative_rms=float((shadow-test["target"]).norm()/test["target"].norm()))
        trajectory.append(measure(0,exposure(name,0)))
        first_gradient=None
        for n,idx in enumerate(batches):
            batch={k:v[idx] for k,v in train.items()}
            pred,shadow,_=child(batch,exposure(name,n),norm)
            shadow_loss=F.mse_loss(shadow,batch["target"])/batch["target"].square().mean().clamp_min(1e-12)
            live_loss=F.mse_loss(pred,batch["base"])/batch["base"].square().mean().clamp_min(1e-12)
            opt.zero_grad(set_to_none=True)
            (shadow_loss+live_loss).backward()
            if n==0:first_gradient={"expert":float(child.gate_up.grad.norm()),"router":float(child.router.grad.norm()) if child.router.grad is not None else 0.}
            torch.nn.utils.clip_grad_norm_(child.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if n+1 in (4,8,12,15,16):trajectory.append(measure(n+1,exposure(name,n+1)))
        result["strategies"][name]={"trace":trajectory,"first_gradient":first_gradient}
    return result
