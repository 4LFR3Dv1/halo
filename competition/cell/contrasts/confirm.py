"""Re-evaluate sealed weights without updates at an extended generation budget."""
import hashlib
import json
import os
from pathlib import Path
import torch
from safetensors.torch import load_file
from pilot import (HERE,OUT,AutoTokenizer,resolve_build_config,apply_family_patches,auto_load_model,
                   finalize_loaded_model,fresh,free_edits)

path=os.environ["CELL_MODEL"]
cfg=resolve_build_config(path,revision=None,trust_remote_code=False)
attn=apply_family_patches(cfg,"sdpa") or "sdpa"
model=auto_load_model(path,config=cfg,text_only=True,dtype=torch.bfloat16,
                      device_map={"":"cuda:0"},attn_implementation=attn)
finalize_loaded_model(model,weights_dir=path)
model.requires_grad_(False).eval()
tok=AutoTokenizer.from_pretrained(path,subfolder="tokenizer-compat")
receipt=json.loads((HERE/"receipt.json").read_text())
old=json.loads((HERE/"pairs.json").read_text())["transfer"]
new=json.loads((HERE/"confirmation.json").read_text())
assert len(old)==12 and len(new)==6 and not {r["repo"] for r in old}&{r["repo"] for r in new}
out={}
for arm in "ABCDE":
    port=None
    if arm!="A":
        file=Path("/cell/adapters")/receipt["prefix"]/(arm+".safetensors")
        assert hashlib.sha256(file.read_bytes()).hexdigest()==receipt["per_arm"][arm]
        port=fresh(model)
        port.load_state_dict(load_file(str(file)))
    out[arm]=free_edits(model,port,tok,old,240)+free_edits(model,port,tok,new,240)
    (OUT/"confirmation.json").write_text(json.dumps(out))
    print("evaluated",arm,flush=True)
