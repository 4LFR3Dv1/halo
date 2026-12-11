"""Identify each parent and trained child by the effective BF16 FFN tensors."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
from huggingface_hub import hf_hub_download

HERE=Path(__file__).resolve().parent


def tensor_bank(path):
    with path.open("rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        header=json.loads(f.read(n))
        raw=f.read()
    return {k:(v["dtype"],np.frombuffer(raw[v["data_offsets"][0]:v["data_offsets"][1]],
                dtype={"BF16":"<u2","F32":"<f4"}[v["dtype"]]).reshape(v["shape"]))
            for k,v in header.items() if k!="__metadata__"}


def emit():
    metrics=json.loads((HERE.parent/"upcycling"/"measurements.json").read_text())
    child=json.loads((HERE/"results.json").read_text())["arms"]["experts"]
    corpus=json.loads((HERE/"corpus-receipt.json").read_text())
    rec=metrics["receipt"]
    def fetch(prefix,name,rev,expected):
        p=Path(hf_hub_download(rec["dataset"],prefix+name,repo_type="dataset",revision=rev))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
        return tensor_bank(p)
    parent=fetch(rec["prefix"],"eight-experts.safetensors",rec["result_revision"],metrics["experts"]["delta_sha256"])
    trained=fetch(child["prefix"],"weights.safetensors",child["revision"],child["weights_sha"])
    gate=fetch(child["prefix"],"router.safetensors",child["revision"],child["router_sha"])
    rows=[]
    for layer in metrics["layers"]:
        key=str(layer)
        src=metrics["experts"]["parents"][key]["parent"]
        row={"layer":layer,"parent_expert":src,"child_expert":256,"training_slots":child["admissions"][key]}
        parent_hash=hashlib.sha256()
        child_hash=hashlib.sha256()
        changed=0
        total=0
        for native,master in (("gate_up_proj","up"),("down_proj","down")):
            dt,bits=parent[f"{layer}.{native}"]
            dt2,fp=trained[f"{layer}.{master}"]
            assert dt=="BF16" and dt2=="F32" and fp.shape==bits.shape and np.isfinite(fp).all()
            u=fp.view("<u4")
            quantized=((u+0x7fff+((u>>16)&1))>>16).astype("<u2")
            parent_hash.update(bits.tobytes())
            child_hash.update(quantized.tobytes())
            changed+=int(np.count_nonzero(bits!=quantized))
            total+=bits.size
        c=gate[f"{layer}.coef"][1]
        b=gate[f"{layer}.bias"][1]
        assert c.size==2048 and b.size==1
        row.update(parent_bf16_sha256=parent_hash.hexdigest(),child_bf16_sha256=child_hash.hexdigest(),
                   gate_sha256=hashlib.sha256(c.tobytes()+b.tobytes()).hexdigest(),
                   changed_bf16_weights=changed,ffn_weights=total)
        rows.append(row)
    (HERE/"lineage.json").write_text(json.dumps({"ancestor_D":child["parent_sha"],
        "training_corpus_sha256":corpus["sha256"],"child_checkpoint":child["weights_sha"],
        "router_checkpoint":child["router_sha"],"families":rows},indent=2)+"\n")
    print("effective changes per child",[r["changed_bf16_weights"] for r in rows])


if __name__=="__main__":
    emit()
