"""Measure conditional token entropy on identical prefixes across Hereditary checkpoints."""
import hashlib
import json
import os
from pathlib import Path
import sys


def prepare(lab):
    p=lab/"genesis"
    answers={r["id"]:r for r in json.loads((p/"train.json").read_text(encoding="utf8"))}
    attempts=json.loads((p/"bounded-all.json").read_text(encoding="utf8"))
    scores=json.loads((p/"bounded-all-scores.json").read_text())
    contexts=[]
    for identity in sorted({r["id"] for r in attempts}):
        task=answers[identity]
        contexts.append(dict(id=identity,kind="reference-answer",prompt=task["prompt"],continuation=task["answer"]))
        for arm in ("ancestor","hereditary"):
            reps=[r for r in attempts if r["id"]==identity and r["variant"].startswith(arm+"-") and r["reasoning"]]
            if reps:
                source=min(reps,key=lambda x:x["rep"])
                contexts.append(dict(id=identity,kind=arm+"-reasoning",prompt=task["prompt"],
                                     continuation=source["reasoning"],rep=source["rep"]))
        candidates={}
        for attempt in attempts:
            if attempt["id"]!=identity or not attempt["stopped"]:
                continue
            score=scores[identity+"_"+attempt["variant"]]
            if score and len(score)==5 and score[0]==task["test_count"] and len(score[4])==score[0]:
                candidates[attempt["source"]]=(score[1]/score[0],hashlib.sha256(repr(sorted(score[4])).encode()).hexdigest())
        for source,(reward,outcome) in candidates.items():
            contexts.append(dict(id=identity,kind="executable-answer",prompt=task["prompt"],continuation=source,
                                 reward=reward,outcome=outcome,candidate=hashlib.sha256(source.encode()).hexdigest()))
    (p/"entropy-contexts.json").write_text(json.dumps(contexts,ensure_ascii=True),encoding="utf8")
    print("fixed contexts",len(contexts))


def run():
    import torch
    from network import Network,checked
    from maintenance_train import chat,raw_logits
    from runner import persist
    from train import read

    n=Network(os.environ["CELL_MODEL"],"hereditary")
    refs=read("entropy-components.json")
    contexts=read("entropy-contexts.json")
    rows=[]
    for r in contexts:
        p=chat(n.tok,r["prompt"],"xhigh")
        if r["kind"].endswith("-answer"):
            p+=n.tok.encode("</think>\n\n",add_special_tokens=False)
        y=n.tok.encode(r["continuation"],add_special_tokens=False)
        if r["kind"]=="executable-answer" and len(y)>512:
            continue
        y=y if r["kind"]=="executable-answer" else y[:192]
        if y:
            rows.append((r,p,y))
    summary={}
    with torch.no_grad(),n.active():
        for name,ck in {"initial-hereditary":None,**refs}.items():
            if ck is not None:
                root=Path("/cell/entropy")/ck["prefix"]
                n.restore(checked(root/ck["file"],ck["weights"]))
                router=checked(root/ck["router_file"],ck["router"])
                for i,f in n.family.items():
                    f.coef=router[f"{i}.coef"].cuda()
                    f.bias=router[f"{i}.bias"].cuda()
            readings=[]
            for r,p,y in rows:
                logits=raw_logits(n,p,y)/.7
                lp=torch.log_softmax(logits,dim=-1)
                entropy=-(lp*lp.exp()).sum(-1)
                token_ids=torch.tensor(y,device="cuda")
                chosen=lp.gather(1,token_ids[:,None]).squeeze(1)
                readings.append({k:v for k,v in r.items() if k in ("id","kind","rep","reward","outcome","candidate")} |
                                {"token_count":len(y),"entropy_nats":entropy.tolist(),
                                 "target_nll":float(-chosen.mean())})
            summary[name]=readings
            persist("entropy.json",summary)
            print("entropy",name,len(readings),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare(Path(sys.argv[2]))
    else:
        run()
