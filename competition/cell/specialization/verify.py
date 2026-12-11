"""Reload trained children and predict held-out tokens on an independent H200."""
import json
import os
from pathlib import Path
import torch
from safetensors.torch import load_file
from pilot import AutoTokenizer,resolve_build_config,apply_family_patches,auto_load_model,finalize_loaded_model,fresh
from restore import restore_families
from train import checksum,read

HERE=Path(__file__).resolve().parent


@torch.no_grad()
def main():
    m=read("measurements.json")
    scores=read("trained-receipt.json")
    receipt=read("receipt.json")
    path=os.environ["CELL_MODEL"]
    cfg=resolve_build_config(path,revision=None,trust_remote_code=False)
    attn=apply_family_patches(cfg,"sdpa") or "sdpa"
    model=auto_load_model(path,config=cfg,text_only=True,dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation=attn)
    finalize_loaded_model(model,weights_dir=path)
    model.requires_grad_(False).eval()
    tok=AutoTokenizer.from_pretrained(path,subfolder="tokenizer-compat")
    text=next(v for v in model.modules() if isinstance(getattr(v,"layers",None),torch.nn.ModuleList)
              and len(v.layers)==40 and hasattr(v.layers[0],"mlp"))
    blocks={i:text.layers[i].mlp for i in m["layers"]}
    base=Path("/cell/parents")/receipt["prefix"]/"D.safetensors"
    delta=Path("/cell/delta")/m["receipt"]["prefix"]/"eight-experts.safetensors"
    saved=Path("/cell/trained")/scores["prefix"]
    for file,sha in [(base,scores["parent_sha"]),(delta,m["experts"]["delta_sha256"]),
                     (saved/"weights.safetensors",scores["weights_sha"]),(saved/"router.safetensors",scores["router_sha"])]:
        assert checksum(file)==sha
    port=fresh(model)
    port.load_state_dict(load_file(str(base)))
    fam=restore_families(blocks,m["experts"]["parents"],load_file(str(delta)),load_file(str(saved/"weights.safetensors")),
                         load_file(str(saved/"router.safetensors")))
    output={}
    with port.attached(model,None,None):
        for mode,reference in (("parents","D"),("fixed","fixed"),("learned","learned")):
            for f in fam.values():
                f.mode=mode
            values=[]
            for row in read("scaling-code.json")["test"]:
                pre=tok.encode(row["pre"],add_special_tokens=False)[-64:]
                target=tok.encode("\n"+row["target"],add_special_tokens=False)[:16]
                ids=torch.tensor([pre+target[:-1]],device="cuda")
                logits=model(input_ids=ids,use_cache=False,logits_to_keep=len(target)).logits[0].float()
                values.append(float(torch.nn.functional.cross_entropy(logits,torch.tensor(target,device="cuda"))))
            output[mode]=sum(x==y for x,y in zip(values,scores["per_window"][reference],strict=True))
    (Path(os.environ["CELL_OUTPUT"])/"restore.json").write_text(json.dumps(output))
    assert all(v==64 for v in output.values())


if __name__=="__main__":
    main()
