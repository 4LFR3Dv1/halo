"""Run one frozen-backbone writer qualification on a pinned Qwen4 release."""
import hashlib
import json
import os
from pathlib import Path
import random

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import AutoTokenizer
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config

from interface import Interface

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ["CELL_OUTPUT"])
MODEL = os.environ["CELL_MODEL"]
SEED = 19043
BATCH = 4


def encode(tok, row):
    checks = [f"{name}: {['failed', 'passed'][bit]}" for name, bit in zip(row["checks"], row["bits"])]
    msg = f"Repository {row['repo']}. Public test report: " + "; ".join(checks)
    msg += f". Do these two test results {row['rule']}? Answer Yes or No."
    return tok.apply_chat_template([{"role":"user","content":msg}], tokenize=True, return_dict=True,
                                   reasoning_effort="off", add_generation_prompt=True)["input_ids"]


def logits(model, port, batch, messages, tokens):
    lengths = torch.tensor([len(row["ids"]) for row in batch], device="cuda")
    ids = torch.zeros((len(batch), int(lengths.max())), dtype=torch.long, device="cuda")
    for i, row in enumerate(batch):
        ids[i, :len(row["ids"])] = torch.tensor(row["ids"], device="cuda")
    mask = torch.arange(ids.shape[1], device="cuda")[None, :] < lengths[:, None]
    def forward():
        vals = model(input_ids=ids, attention_mask=mask.long(), use_cache=False).logits
        vals = vals[torch.arange(ids.shape[0], device="cuda"), lengths - 1]
        return vals[:, tokens].float(), vals.detach().argmax(-1)
    if port is None:
        return forward()
    with port.attached(model, lengths - 1, torch.tensor(messages, device="cuda")):
        return forward()


def messages_for(rows, arm):
    bits = [[2*x-1 for x in r["bits"]] for r in rows]
    if arm == "correct":
        return bits
    if arm == "zero":
        return [[0,0] for _ in rows]
    shifted = list(bits)
    for group in sorted({(r["repo"],r["rule"]) for r in rows}):
        idx = [i for i,r in enumerate(rows) if (r["repo"],r["rule"]) == group]
        random.Random(str(group)+str(SEED)).shuffle(idx)
        for i,j in zip(idx, idx[1:]+idx[:1]):
            shifted[i] = bits[j]
    return shifted


@torch.no_grad()
def measure(model, port, rows, arm, tokens):
    both, greedy = [], []
    msgs = messages_for(rows, arm)
    for i in range(0, len(rows), BATCH):
        v, g = logits(model, port, rows[i:i+BATCH], msgs[i:i+BATCH], tokens)
        both.extend(v.cpu().tolist())
        greedy.extend(g.cpu().tolist())
    return {"binary_correct":sum((b>a)==r["yes"] for (a,b),r in zip(both,rows)),
            "greedy_correct":sum(g==tokens[int(r["yes"])] for g,r in zip(greedy,rows)),
            "answers":both,"greedy":greedy,"n":len(rows)}


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    data = json.loads((HERE/"probe.json").read_text())
    cfg = resolve_build_config(MODEL, revision=None, trust_remote_code=False)
    attn = apply_family_patches(cfg,"sdpa") or "sdpa"
    model = auto_load_model(MODEL, config=cfg, text_only=True, dtype=torch.bfloat16,
                            device_map={"":"cuda:0"}, attn_implementation=attn)
    finalize_loaded_model(model, weights_dir=MODEL)
    model.requires_grad_(False).eval()
    tok = AutoTokenizer.from_pretrained(MODEL,subfolder="tokenizer-compat")
    answer_ids = [tok.encode(x,add_special_tokens=False) for x in ("No","Yes")]
    if any(len(ids)!=1 for ids in answer_ids):
        raise RuntimeError(f"Unexpected answer tokens {answer_ids}")
    tokens = [ids[0] for ids in answer_ids]
    for rows in data.values():
        for row in rows:
            row["ids"] = encode(tok,row)
    train, test = data["train"], data["eval"]
    result = {"base":measure(model,None,test,"correct",tokens),"tokens":tokens,
              "seed":SEED, "test": [{k:v for k,v in r.items() if k!="ids"} for r in test]}
    for arm in ("structural","lora"):
        torch.manual_seed(SEED)
        port = Interface(model, arm=="structural").to("cuda")
        before = measure(model,port,test,"correct",tokens)
        if before != result["base"]:
            raise RuntimeError("Installing the zero-initialized module changed answers")
        opt = torch.optim.AdamW(port.parameters(),lr=0.0002,weight_decay=0)
        losses = []
        for i in range(0,len(train),BATCH):
            batch=train[i:i+BATCH]
            opt.zero_grad(set_to_none=True)
            v,_=logits(model,port,batch,messages_for(batch,"correct"),tokens)
            target=torch.tensor([int(r["yes"]) for r in batch],device="cuda")
            loss=F.cross_entropy(v,target)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(port.parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            losses.append([float(loss.detach()),float(norm)])
        scores={condition:measure(model,port,test,condition,tokens) for condition in
                (("correct","zero","shuffle") if arm=="structural" else ("correct",))}
        f=OUT/(arm+".safetensors")
        save_file({k:v.detach().cpu().contiguous() for k,v in port.state_dict().items()},str(f))
        restored=Interface(model,arm=="structural").to("cuda")
        restored.load_state_dict(load_file(str(f)))
        assert measure(model,restored,test,"correct",tokens)==scores["correct"]
        assert measure(model,None,test,"correct",tokens)==result["base"]
        result[arm]={"scores":scores,"updates":len(losses),"loss_grad":losses,
                     "parameters":sum(p.numel() for p in port.parameters()),"sha256":hashlib.sha256(f.read_bytes()).hexdigest(),
                     "identity_before":True,"identity_removed":True,"reload_matches":True}
        (OUT/"result.json").write_text(json.dumps(result))
        print(arm,{k:(v["binary_correct"],v["greedy_correct"]) for k,v in scores.items()},flush=True)
        del opt,port,restored
    assert not any(p.grad is not None for p in model.parameters())


if __name__=="__main__":
    main()
