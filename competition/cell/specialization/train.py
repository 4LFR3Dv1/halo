"""Train matched descendants of D on free next-token sequences from public code."""
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from pilot import (AutoTokenizer, resolve_build_config, apply_family_patches, auto_load_model,
                   finalize_loaded_model, fresh, free_edits)
from live import Depth
from interface import LowRank
from families import Family
from counterfactual import compare
from growth_loader import install_expert_delta

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ["CELL_OUTPUT"])


def read(name):
    return json.loads((HERE / name).read_text())


def checksum(path):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def train(arm):
    torch.manual_seed(6037)
    path = os.environ["CELL_MODEL"]
    cfg = resolve_build_config(path, revision=None, trust_remote_code=False)
    attn = apply_family_patches(cfg, "sdpa") or "sdpa"
    model = auto_load_model(path, config=cfg, text_only=True, dtype=torch.bfloat16,
                            device_map={"":"cuda:0"}, attn_implementation=attn)
    finalize_loaded_model(model, weights_dir=path)
    model.requires_grad_(False).eval()
    tok = AutoTokenizer.from_pretrained(path, subfolder="tokenizer-compat")
    receipt = read("receipt.json")
    dpath = Path("/cell/parents") / receipt["prefix"] / "D.safetensors"
    assert checksum(dpath) == receipt["per_arm"]["D"]
    port = fresh(model)
    port.load_state_dict(load_file(str(dpath)))
    port.requires_grad_(arm == "D")
    assert checksum(HERE / "scaling-code.json") == read("corpus-receipt.json")["sha256"]
    corpus = read("scaling-code.json")
    def encode(row):
        pre = tok.encode(row["pre"], add_special_tokens=False)[-64:]
        target = tok.encode("\n"+row["target"], add_special_tokens=False)[:16]
        return (pre, target)
    data = {k:[encode(row) for row in v] for k,v in corpus.items()}
    def loss(row):
        pre, target = row
        ids = torch.tensor([pre + target[:-1]],device="cuda")
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(target)).logits[0]
        return F.cross_entropy(logits.float(), torch.tensor(target, device="cuda"))
    def evaluate():
        with torch.no_grad():
            return [float(loss(row)) for row in data["test"]]
    def edits():
        return free_edits(model,None,tok,read("pairs.json")["transfer"],240)
    text = next(m for m in model.modules() if isinstance(getattr(m,"layers",None),nn.ModuleList)
                and len(m.layers)==40 and hasattr(m.layers[0],"mlp"))
    new = nn.ModuleDict()
    ms = read("measurements.json")
    blocks = {i:text.layers[i].mlp for i in ms["layers"]}
    families = {}
    steps = []
    results = {"arm":arm, "parent_sha":checksum(dpath), "inherited_D":302080,
               "train_windows":len(data["train"]), "train_tokens":sum(len(t) for _,t in data["train"]),
               "target_lengths":[len(t) for _,t in data["test"]], "steps":steps}
    def persist():
        (OUT/"result.json").write_text(json.dumps(results))
    with port.attached(model,None,None):
        results["before"] = evaluate()
        if arm == "D":
            trainable = port
        elif arm in ("lora3", "lora10"):
            for k, name in port.paths.items():
                projection = dict(model.named_modules())[name]
                branch = LowRank(projection, 105 if arm == "lora3" else 379).cuda()
                new[k] = branch
                projection.register_forward_hook(lambda m,args,y,b=branch:y+b(args[0]).to(y.dtype))
            trainable = new
        elif arm == "depth":
            depth = Depth(text.layers[-1])
            configs = {id(c):c for c in (model.config,text.config,getattr(model.config,"text_config",None))
                       if c is not None and getattr(c,"num_hidden_layers",None)==40 and hasattr(c,"layer_types")}
            for c in configs.values():
                c.num_hidden_layers += 1
                c.layer_types = list(c.layer_types) + [c.layer_types[-1]]
            text.layers.append(depth)
            trainable = depth.requires_grad_(True)
        elif arm == "experts":
            delta = Path("/cell/delta")/ms["receipt"]["prefix"]/"eight-experts.safetensors"
            assert checksum(delta) == ms["experts"]["delta_sha256"]
            rules = install_expert_delta(blocks,ms["experts"]["parents"],load_file(str(delta)))
            for i,block in blocks.items():
                block.gate.child_row.requires_grad_(False)
                families[i] = Family(block,rules[i])
                new[str(i)] = families[i]
            # A non-zero initialization contrast invalidates the counterfactual.
            initial, _ = compare(families,data["router"][:2],loss,True)
            results["initial_delta_max"] = max(abs(r["delta"]) for r in initial)
            assert results["initial_delta_max"] == 0
            for f in families.values():
                f.mode = "fixed"
            trainable = new
        else:
            raise ValueError(arm)
        results["trainable"] = sum(p.numel() for p in trainable.parameters())
        assert results["trainable"] == {"D":302080,"lora3":2688000,"lora10":9702400,
                                         "experts":25165824,"depth":846023425}[arm]
        assert float(loss(data["test"][0]).detach()) == results["before"][0]
        working = list(trainable.parameters())
        master = [nn.Parameter(p.detach().float().clone()) if p.dtype!=torch.float32 else p for p in working]
        opt = torch.optim.AdamW(master,lr=3e-5,weight_decay=0.,foreach=False)
        if arm=="depth":
            # The identity gate opens via its own gradient on the first update.
            gate_idx = next(i for i,p in enumerate(working) if p is depth.alpha)
            opt = torch.optim.AdamW([{"params":[p for i,p in enumerate(master) if i!=gate_idx]},
                                     {"params":[master[gate_idx]],"lr":.001}],lr=3e-5,weight_decay=0.,foreach=False)
        t0 = time.monotonic()
        for start in range(0,len(data["train"]),4):
            batch = data["train"][start:start+4]
            opt.zero_grad(set_to_none=True)
            for p,m in zip(working, master):
                if p is not m:
                    p.grad = None
            value = 0.
            for row in batch:
                term = loss(row)
                value += float(term.detach()) / len(batch)
                (term/len(batch)).backward()
            for p,m in zip(working,master):
                if p is not m and p.grad is not None:
                    m.grad = p.grad.float()
                    p.grad = None
            norm = float(torch.nn.utils.clip_grad_norm_(master,1.,error_if_nonfinite=True))
            opt.step()
            with torch.no_grad():
                for p,m in zip(working,master):
                    if p is not m:
                        p.copy_(m)
                for i,f in families.items():
                    f.sync(blocks[i])
            steps.append([value,norm])
            if len(steps)%10==0:
                print("updates",len(steps),"loss",value,flush=True)
        results["train_seconds"] = time.monotonic()-t0
        results["after"] = evaluate()
        results["edits"] = {"fixed":edits()}
        state = {k:v.detach().cpu().contiguous() for k,v in trainable.state_dict().items()}
        save_file(state,str(OUT/"weights.safetensors"))
        results["weights_sha"] = checksum(OUT/"weights.safetensors")
        persist()
        if arm=="depth":
            results["alpha"] = float(depth.alpha.detach())
        if arm=="experts":
            results["training_slots"] = {i:f.training_slots for i,f in families.items()}
            for f in families.values():
                f.mode="parents"
            assert evaluate()==results["before"]
            results["edits"]["parents"] = edits()
            print("controlled specialization complete; calibrating family gates", flush=True)
            results["fit"], _ = compare(families,data["router"],loss,True)
            results["test_cf"],results["interactions"] = compare(families,data["test"],loss,False)
            router = {}
            for i,f in families.items():
                f.mode = "learned"
                router[f"{i}.coef"] = f.coef.cpu()
                router[f"{i}.bias"] = f.bias.cpu()
            save_file(router,str(OUT/"router.safetensors"))
            results["router_sha"] = checksum(OUT/"router.safetensors")
            results["adaptive"] = evaluate()
            results["edits"]["adaptive"] = edits()
        persist()


if __name__=="__main__":
    train(os.environ["CELL_ARM"])
