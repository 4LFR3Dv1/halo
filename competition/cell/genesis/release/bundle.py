"""Verify Genesis manifests and tensor files without a model runtime."""
import hashlib
import json
from pathlib import Path
import struct
import sys
from math import prod


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def in_bundle(root,name):
    root=Path(root).resolve()
    path=(root/name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes bundle: {name}")
    return path


def tensors(path):
    with path.open("rb") as f:
        size=struct.unpack("<Q",f.read(8))[0]
        if not 0<size<=16*1024*1024:
            raise ValueError(f"Unexpected tensor header size: {path.name}")
        header=json.loads(f.read(size))
    total=path.stat().st_size-8-size
    data={k:v for k,v in header.items() if k!="__metadata__"}
    order=sorted(v["data_offsets"] for v in data.values())
    if not order or order[0][0]!=0 or order[-1][1]!=total or any(a[1]!=b[0] for a,b in zip(order,order[1:])):
        raise ValueError(f"Noncontiguous or invalid tensor offsets: {path.name}")
    types={"F32":4,"BF16":2,"F16":2,"I32":4,"I64":8}
    for v in data.values():
        a,b=v["data_offsets"]
        if b-a!=prod(v["shape"])*types[v["dtype"]]:
            raise ValueError(f"Tensor size mismatch: {path.name}")
    return data


def verify(root):
    root=Path(root)
    lineage=read_json(root/"lineage.json")
    if lineage["format"]!=2:
        raise ValueError("Unknown Genesis manifest version")
    schemas={}
    for name,spec in lineage["artifacts"].items():
        path=in_bundle(root,spec["file"])
        if path.stat().st_size!=spec["bytes"] or sha256(path)!=spec["sha256"]:
            raise ValueError(f"Hash or length mismatch: {name}")
        info=tensors(path)
        prefix=spec.get("state_prefix","")
        if any(not k.startswith(prefix) for k in info):
            raise ValueError(f"Unexpected state namespace: {name}")
        schema={k[len(prefix):]:tuple(v["shape"]) for k,v in info.items()}
        count=sum(prod(v) for v in schema.values())
        if count!=spec["values"]:
            raise ValueError(f"Unexpected parameter count: {name}")
        schemas[name]=schema
    blocks=list(lineage["families"])
    boot={f"{i}.{name}":shape for i in blocks for name,shape in
          (("gate_up_proj",(1024,2048)),("down_proj",(2048,512)),("router",(1,2048)))}
    experts={f"{i}.{name}":shape for i in blocks for name,shape in (("up",(1024,2048)),("down",(2048,512)))}
    router={f"{i}.{name}":shape for i in blocks for name,shape in (("coef",(2048,)),("bias",()))}
    if schemas["bootstrap"]!=boot or schemas["router"]!=router:
        raise ValueError("Invalid hereditary bootstrap or router shapes")
    if any(v!=experts for k,v in schemas.items() if k.startswith("experts-")):
        raise ValueError("Invalid child expert shapes")
    depth=schemas["decoder-auxiliary"]
    if depth.get("alpha")!=() or not any(k.startswith("block.self_attn.") for k in depth):
        raise ValueError("Invalid appended decoder state")
    verified={k:sum(prod(s) for s in v.values()) for k,v in schemas.items()}
    dataset_path=root/"dataset"/"manifest.json"
    for name in lineage["models"]:
        model=read_json(in_bundle(root,f"models/{name}/manifest.json"))
        if model["lineage_sha256"]!=sha256(root/"lineage.json"):
            raise ValueError(f"Lineage hash mismatch: {name}")
        if model["dataset_manifest_sha256"]!=sha256(dataset_path):
            raise ValueError(f"Dataset manifest hash mismatch: {name}")
        for profile in model["profiles"].values():
            if sum(lineage["artifacts"][k].get("active_values",verified[k]) for k in profile["active_artifacts"])!=model["added_parameters"]:
                raise ValueError(f"Invalid parameter accounting: {name}")
    dataset=read_json(dataset_path)
    for name,spec in dataset["files"].items():
        path=in_bundle(root,name)
        if path.stat().st_size!=spec["bytes"] or sha256(path)!=spec["sha256"]:
            raise ValueError(f"Dataset mismatch: {name}")
    runtime=read_json(root/"reproduction"/"files.json")
    for name,digest in runtime.items():
        if sha256(in_bundle(root,name))!=digest:
            raise ValueError(f"Runtime mismatch: {name}")
    return verified


if __name__=="__main__":
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent
    print(json.dumps(verify(folder),indent=2))
