"""Offline top-8 duplication diagnostic with released router weights and synthetic inputs."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen
import numpy as np
from huggingface_hub import HfApi

MODEL="Qwen/Qwen4-35B-A3B"
REV="c93e56b88723044caa5fb44d752795e41f7a0cc8"
URL=f"https://huggingface.co/{MODEL}/resolve/{REV}/"
HERE=Path(__file__).resolve().parent


def part(file, start, end):
    req=Request(URL + file + f"?cell_range={start}-{end}",headers={"Range":f"bytes={start}-{end}"})
    with urlopen(req,timeout=40) as response:
        if response.status != 206 or not response.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
            raise RuntimeError("Expected exactly the requested checkpoint byte range")
        result=response.read(end-start+2)
    assert len(result)==end-start+1
    return result


def main():
    with urlopen(URL+"model.safetensors.index.json",timeout=20) as response:
        files=json.load(response)["weight_map"]
    out=[]
    for layer in (3,27,35):
        key=f"model.language_model.layers.{layer}.mlp.gate.weight"
        file=files[key]
        size=int.from_bytes(part(file,0,7),"little")
        metadata=HfApi().parse_safetensors_file_metadata(MODEL,file,revision=REV).tensors[key]
        assert metadata.dtype=="BF16" and tuple(metadata.shape)==(256,2048)
        a,b=metadata.data_offsets
        blob=part(file,8+size+a,8+size+b-1)
        w=(np.frombuffer(blob,dtype="<u2").astype("<u4")<<16).view("<f4").reshape(256,2048)
        rng=np.random.default_rng(19043+layer)
        x=rng.standard_normal((1024,2048),dtype=np.float32)
        logits=x @ w.T
        base=np.argsort(-logits,kind="stable")[:,:8]
        order=rng.permutation(len(w))
        for n in (1,16,128):
            parents=np.concatenate((np.arange(len(w)),order[:n]))
            score=np.concatenate((logits, logits[:,order[:n]]),axis=1)
            idx=np.argsort(-score,kind="stable")[:,:8]
            represented=parents[idx]
            missing=np.array([len(set(a)-set(b)) for a,b in zip(base,represented)])
            out.append(dict(layer=layer,seed=19043+layer,contexts=len(x),experts=len(parents),
                            omitted_any=int((missing>0).sum()),mean_parents_lost=float(missing.mean()),
                            top_k=8,tensor_sha256=hashlib.sha256(blob).hexdigest()))
    path=HERE/"router-results.json"
    path.write_text(json.dumps({"revision":REV,"input":"seeded iid normal; stable ties favor original rows","rows":out},indent=2)+"\n")
    print([(r["layer"],r["experts"],r["omitted_any"]) for r in out])


if __name__=="__main__":
    main()
