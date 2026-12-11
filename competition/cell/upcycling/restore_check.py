"""Reconstruct the expanded model in a fresh process without recalibration."""
import hashlib
import json
import os
from pathlib import Path
import torch
from safetensors.torch import load_file
from growth_loader import install_expert_delta
from pilot import (AutoTokenizer,resolve_build_config,apply_family_patches,auto_load_model,
                   finalize_loaded_model,fresh,free_edits)

here=Path(__file__).resolve().parent
def read(name):return json.loads((here/name).read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

@torch.no_grad()
def main():
    path=os.environ["CELL_MODEL"];cfg=resolve_build_config(path,revision=None,trust_remote_code=False)
    attn=apply_family_patches(cfg,"sdpa") or "sdpa"
    model=auto_load_model(path,config=cfg,text_only=True,dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation=attn)
    finalize_loaded_model(model,weights_dir=path);model.requires_grad_(False).eval()
    tokenizer=AutoTokenizer.from_pretrained(path,subfolder="tokenizer-compat")
    m=read("measurements.json");old=read("receipt.json");experts=m["experts"]
    d=Path("/cell/parents")/old["prefix"]/"D.safetensors"
    f=Path("/cell/delta")/m["receipt"]["prefix"]/"eight-experts.safetensors"
    assert digest(d)==m["parent_sha"] and digest(f)==experts["delta_sha256"]
    port=fresh(model);port.load_state_dict(load_file(str(d)))
    layers=next(v.layers for v in model.modules() if hasattr(v,"layers") and isinstance(v.layers,torch.nn.ModuleList) and len(v.layers)==40 and hasattr(v.layers[0],"mlp"))
    rows=read("pairs.json")["transfer"]
    source=[r["source"] for r in read("capture-sources.json") if r["split"]=="eval"]+[rows[-1]["window"]]
    ids=[tokenizer(s,return_tensors="pt",truncation=True,max_length=256).input_ids.cuda() for s in source]
    def logits():return torch.stack([model(input_ids=x,use_cache=False,logits_to_keep=1).logits[0,-1].cpu() for x in ids])
    with port.attached(model,None,None):
        baseline=logits();before=free_edits(model,None,tokenizer,rows,240)
        rules=install_expert_delta({i:layers[i].mlp for i in m["layers"]},experts["parents"],load_file(str(f)),mode="family")
        for r in rules.values():r.audit=True
        after=logits()
        counts={str(i):r.stats[:] for i,r in rules.items()}
        for r in rules.values():r.audit=False
        edits=free_edits(model,None,tokenizer,rows,240)
    result={"parent_sha":digest(d),"delta_sha":digest(f),"same_logits":torch.equal(baseline,after),
            "identical_edits":sum(a==b for a,b in zip(before,edits,strict=True)),"counts_match":counts==experts["modes"]["family"]["routing"],
            "child_admissions":sum(v[2] for v in counts.values())}
    (Path(os.environ["CELL_OUTPUT"])/"restored.json").write_text(json.dumps(result))
    assert result["same_logits"] and result["identical_edits"]==12 and result["counts_match"]


if __name__=="__main__":main()
