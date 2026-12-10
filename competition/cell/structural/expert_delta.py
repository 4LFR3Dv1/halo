"""Materialize one hereditary expert for a single Qwen4 block as an incremental artifact."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen
from huggingface_hub import HfApi
from safetensors import deserialize, serialize
from router_probe import MODEL, REV, URL, part


def make(out, layer, parent):
    if not 0<=layer<40 or not 0<=parent<256:
        raise ValueError("Invalid block or source expert")
    index=json.load(urlopen(URL+"model.safetensors.index.json",timeout=30))["weight_map"]
    files={}
    tensors={}
    sources={}
    for key in ("experts.gate_up_proj","experts.down_proj","gate.weight"):
        name=f"model.language_model.layers.{layer}.mlp.{key}"
        file=index[name]
        if file not in files:
            header=int.from_bytes(part(file,0,7),"little")
            meta=HfApi().parse_safetensors_file_metadata(MODEL,file,revision=REV)
            files[file]=(8+header,meta)
        start,meta=files[file]
        info=meta.tensors[name]
        assert info.dtype=="BF16" and info.shape[0]==256
        row_bytes=2*math.prod(info.shape[1:])
        assert row_bytes*256==info.data_offsets[1]-info.data_offsets[0]
        lo=start+info.data_offsets[0]+row_bytes*parent
        raw=part(file,lo,lo+row_bytes-1)
        tensors[key]={"dtype":"bfloat16","shape":[1,*info.shape[1:]],"data":raw}
        sources[key]={"ancestor_tensor":name,"source_sha256":hashlib.sha256(raw).hexdigest(),
                      "shape":tensors[key]["shape"]}
    out.mkdir(exist_ok=True,parents=True)
    path=out/"expert-delta.safetensors"
    path.write_bytes(serialize(tensors,metadata={"ancestor":REV,"layer":str(layer),"parent":str(parent),"new_id":"256"}))
    actual=dict(deserialize(path.read_bytes()))
    for key,expected in tensors.items():
        assert actual[key]["data"]==expected["data"] and actual[key]["shape"]==expected["shape"]
    receipt={"ancestor":REV,"layer":layer,"source_expert":parent,"new_expert":256,"top_k":8,
             "parameters":sum(math.prod(t["shape"]) for t in tensors.values()),
             "bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
             "tensors":sources,"scope":"single-block incremental artifact; requires ancestor and heterogeneous expert-count loader"}
    (out/"expert-receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(receipt["parameters"],receipt["sha256"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("destination",type=Path)
    p.add_argument("--layer",type=int,default=27);p.add_argument("--parent",type=int,default=0)
    a=p.parse_args();make(a.destination,a.layer,a.parent)
