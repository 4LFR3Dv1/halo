"""Load one named Cell Genesis profile using the shipped incremental weights."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from bundle import in_bundle,read_json,sha256


class LoadedGenesis:
    def __init__(self,model,tokenizer,adapter,families,decoder,profile):
        self.model=model
        self.tokenizer=tokenizer
        self.adapter=adapter
        self.families=families
        self.decoder=decoder
        self.profile=profile

    @contextmanager
    def active(self):
        if self.adapter is None:
            yield
        else:
            with self.adapter.attached(self.model,None,None):
                yield

    def generate(self, prompt, effort="xhigh", max_new_tokens=4096, **settings):
        import torch
        ids=self.tokenizer.apply_chat_template([{"role":"user","content":prompt}],
            tokenize=True,return_dict=True,return_tensors="pt",reasoning_effort=effort,
            add_generation_prompt=True).to(self.model.device)
        with torch.inference_mode(),self.active():
            generated=self.model.generate(**ids,max_new_tokens=max_new_tokens,**settings)
        return generated[:,ids["input_ids"].shape[1]:]

    def code_window_nll(self,rows):
        import torch
        from torch.nn import functional as F
        result=[]
        with torch.inference_mode(),self.active():
            for row in rows:
                prefix=self.tokenizer.encode(row["pre"],add_special_tokens=False)[-64:]
                target=self.tokenizer.encode("\n"+row["target"],add_special_tokens=False)[:16]
                ids=torch.tensor([prefix+target[:-1]],device=self.model.device)
                logits=self.model(input_ids=ids,use_cache=False,logits_to_keep=len(target)).logits[0].float()
                result.append(float(F.cross_entropy(logits,torch.tensor(target,device=self.model.device))))
        return result


def load(root,model_name,profile_name=None,offline=False,*,resident=None):
    import torch
    from torch import nn
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    from halo.model_loading.finalization import finalize_loaded_model
    from halo.model_loading.model_preparation import apply_family_patches,auto_load_model,resolve_build_config
    from interface import Interface
    from depth import append_decoder
    from restore import restore_families
    from policy import NATIVE_BASE

    root=Path(root)
    lineage=read_json(root/"lineage.json")
    ancestor=model_name==NATIVE_BASE
    if ancestor:
        profile_name="base"
        profile={"active_artifacts":[]}
    else:
        selection=read_json(in_bundle(root,f"models/{model_name}/manifest.json"))
        if model_name not in lineage["models"] or selection["lineage_sha256"]!=sha256(root/"lineage.json"):
            raise ValueError("Model and lineage do not match")
        profile_name=profile_name or selection["default_profile"]
        profile=selection["profiles"][profile_name]
    supported={}
    for key in profile["active_artifacts"]:
        desc=lineage["artifacts"][key]
        path=in_bundle(root,desc["file"])
        if path.stat().st_size!=desc["bytes"] or sha256(path)!=desc["sha256"]:
            raise ValueError(f"Invalid weights: {key}")
        supported[key]=path
    def state(key):
        prefix=lineage["artifacts"][key]["state_prefix"]
        values=load_file(str(supported[key]))
        if any(not k.startswith(prefix) for k in values):
            raise ValueError(f"Unexpected state namespace: {key}")
        return {k[len(prefix):]:v for k,v in values.items()}

    if not torch.cuda.is_available():
        raise RuntimeError("Genesis requires CUDA; use bundle.py for CPU verification")
    base=lineage["base"]
    if resident is None:
        path=snapshot_download(base["repo"],revision=base["revision"],local_files_only=offline,token=False,
                               allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"])
        cfg=resolve_build_config(path,revision=None,trust_remote_code=False)
        attention=apply_family_patches(cfg,"sdpa") or "sdpa"
        model=auto_load_model(path,config=cfg,text_only=True,dtype=torch.bfloat16,
                              device_map={"":"cuda:0"},attn_implementation=attention)
        finalize_loaded_model(model,weights_dir=path)
        model.requires_grad_(False).eval()
        tok=AutoTokenizer.from_pretrained(path,subfolder=lineage["runtime"]["tokenizer_subfolder"],trust_remote_code=False)
    else:
        if ancestor or resident.profile!="base" or any(
            item is not None for item in (resident.adapter,resident.families,resident.decoder)
        ) or getattr(resident,"base_revision",None)!=base["revision"]:
            raise ValueError("The resident model must be the matching pristine ancestor")
        model,tok=resident.model,resident.tokenizer
        resident.profile="consumed-base"
    if ancestor:
        loaded=LoadedGenesis(model,tok,None,None,None,profile_name)
        loaded.base_revision=base["revision"]
        return loaded
    adapter=Interface(model,False).cuda()
    adapter.load_state_dict(state("D"),strict=True)
    adapter.requires_grad_(False)
    text=next(m for m in model.modules() if isinstance(getattr(m,"layers",None),nn.ModuleList)
              and len(m.layers)==40 and hasattr(m.layers[0],"mlp"))
    blocks={int(i):text.layers[int(i)].mlp for i in lineage["families"]}
    families=restore_families(blocks,lineage["families"],state("bootstrap"),state(profile["experts"]),state("router"))
    decoder=append_decoder(model,text,state(profile["decoder"])).requires_grad_(False) if profile["decoder"] else None
    return LoadedGenesis(model,tok,adapter,families,decoder,profile_name)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("model")
    a.add_argument("--bundle",type=Path,default=Path(__file__).resolve().parents[1])
    a.add_argument("--profile")
    a.add_argument("--offline",action="store_true")
    options=a.add_mutually_exclusive_group(required=True)
    options.add_argument("--prompt")
    options.add_argument("--check-nll",action="store_true")
    p=a.parse_args()
    model=load(p.bundle,p.model,p.profile,p.offline)
    if p.check_nll:
        from statistics import mean
        scores=model.code_window_nll(read_json(p.bundle/"dataset/evaluation/nll_windows.json"))
        print(json.dumps({"profile":model.profile,"mean_nll":mean(scores),"windows":len(scores)}))
    else:
        ids=model.generate(p.prompt,do_sample=False)[0]
        print(model.tokenizer.decode(ids,skip_special_tokens=False))


if __name__=="__main__":
    main()
