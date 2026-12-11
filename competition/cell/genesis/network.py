"""Load the pinned ancestral model and verified incremental Genesis components."""
from contextlib import contextmanager
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
from train import (read,checksum,AutoTokenizer,resolve_build_config,apply_family_patches,auto_load_model,
                   finalize_loaded_model,fresh,Depth,LowRank)
from restore import restore_families


def checked(path,digest):
    if checksum(path)!=digest:
        raise ValueError(f"Checkpoint digest mismatch: {path.name}")
    return load_file(str(path))


class Network:
    def __init__(self,path,arm):
        cfg=resolve_build_config(path,revision=None,trust_remote_code=False)
        attn=apply_family_patches(cfg,"sdpa") or "sdpa"
        self.model=auto_load_model(path,config=cfg,text_only=True,dtype=torch.bfloat16,
                                   device_map={"":"cuda:0"},attn_implementation=attn)
        finalize_loaded_model(self.model,weights_dir=path)
        self.model.requires_grad_(False).eval()
        self.tok=AutoTokenizer.from_pretrained(path,subfolder="tokenizer-compat")
        self.arm=arm
        self.parts=nn.ModuleDict()
        self.blocks={}
        self.family=None
        self.depth=None
        if arm=="ancestor":
            self.port=None
            return
        rec=read("receipt.json")
        self.port=fresh(self.model)
        self.port.load_state_dict(checked(Path("/cell/art")/rec["prefix"]/"D.safetensors",rec["per_arm"]["D"]))
        self.port.requires_grad_(False)
        m=read("measurements.json")
        scores=read("components.json")
        text=next(v for v in self.model.modules() if isinstance(getattr(v,"layers",None),nn.ModuleList)
                  and len(v.layers)==40 and hasattr(v.layers[0],"mlp"))
        def weights(k):
            r=scores[k]
            return checked(Path("/cell/art")/r["prefix"]/"weights.safetensors",r["weights_sha"])
        if arm=="parametric":
            branches=nn.ModuleDict()
            modules=dict(self.model.named_modules())
            for key,name in self.port.paths.items():
                mod=modules[name]
                branches[key]=LowRank(mod,379).cuda()
                mod.register_forward_hook(lambda m,args,y,b=branches[key]:y+b(args[0]).to(y.dtype))
            branches.load_state_dict(weights("lora10"))
            self.parts["parametric"]=branches
        if arm in ("hereditary","integrated"):
            self.blocks={i:text.layers[i].mlp for i in m["layers"]}
            delta=checked(Path("/cell/art")/m["receipt"]["prefix"]/"eight-experts.safetensors",m["experts"]["delta_sha256"])
            r=scores["experts"]
            router=checked(Path("/cell/art")/r["prefix"]/"router.safetensors",r["router_sha"])
            self.family=restore_families(self.blocks,m["experts"]["parents"],delta,weights("experts"),router)
            self.parts["hereditary"]=self.family
        if arm in ("deep","integrated"):
            self.depth=Depth(text.layers[-1])
            self.depth.load_state_dict(weights("depth"))
            cs={id(c):c for c in (self.model.config,text.config,getattr(self.model.config,"text_config",None))
                if c is not None and getattr(c,"num_hidden_layers",None)==40 and hasattr(c,"layer_types")}
            for c in cs.values():
                c.num_hidden_layers+=1
                c.layer_types=list(c.layer_types)+[c.layer_types[-1]]
            text.layers.append(self.depth)
            self.parts["deep"]=self.depth
        self.parts.requires_grad_(arm!="integrated")

    def sync(self):
        if self.family is not None:
            for i,b in self.blocks.items():
                self.family[str(i)].sync(b)

    def restore(self,state):
        self.parts.load_state_dict(state,strict=True)
        self.sync()

    def router(self):
        if self.family is None:
            return {}
        return {f"{i}.{key}":getattr(f,key).detach().cpu() for i,f in self.family.items() for key in ("coef","bias")}

    @contextmanager
    def active(self):
        if self.port is None:
            yield
        else:
            with self.port.attached(self.model,None,None):
                yield
