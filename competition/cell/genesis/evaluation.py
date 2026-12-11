"""Assemble comparable test attempts and summarize the preselected repository panel."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from collect import extract
from experiences import qualified,reward

HERE=Path(__file__).resolve().parent


def prepare(lab,phase):
    p=lab/"genesis"
    if phase=="panel":
        source=json.loads((p/"test-attempts.json").read_text(encoding="utf8"))
        for f in p.glob("local-*.json"):
            for r in json.loads(f.read_text(encoding="utf8")):
                source.append({"id":r["id"],"variant":r["variant"],"stopped":r["stopped"],
                               "source":extract(r["visible"]),"tokens":r["tokens"],"cap":r["cap"]})
    else:
        source=[]
        import hashlib
        ids=set(json.loads((HERE/"seal.json").read_text())["evaluation_panel"])
        for f in (p/"trajectories").glob("*.json"):
            r=json.loads(f.read_text(encoding="utf8"))
            if r["id"] not in ids or r["privileged"]:
                continue
            response=r["history"][-1]["response"]
            choice=response["choices"][0]
            stop=choice["finish_reason"]=="stop"
            source.append(dict(id=r["id"],variant=f"{r['model']}-{r['rep']}-free",stopped=stop,
                               source=extract(choice["message"].get("content") or "") if stop else "",
                               cost=sum((h["response"].get("usage") or {}).get("cost",0) or 0 for h in r["history"]),
                               receipt_sha=hashlib.sha256(f.read_bytes()).hexdigest()))
    (p/(phase+".json")).write_text(json.dumps(source,ensure_ascii=True),encoding="utf8")
    print(phase,len(source))


def report(lab,phase):
    p=lab/"genesis"
    if phase=="train":
        file="train-attempts"
        split="train"
    elif phase=="self":
        file=phase
        split="train"
    else:
        file=phase
        split="test"
    attempts=json.loads((p/(file+".json")).read_text(encoding="utf8"))
    scores=json.loads((p/(phase+"-scores.json")).read_text())
    rows={r["id"]:r for r in json.loads((p/(split+".json")).read_text(encoding="utf8"))
          if r["id"]+"_reference" in scores}
    results=defaultdict(lambda:defaultdict(list))
    for a in attempts:
        row=rows[a["id"]]
        x=scores[a["id"]+"_"+a["variant"]]
        arm=a["variant"].split("-")[0]
        if a["variant"].endswith("-priv"):
            arm+="-privileged"
        results[a["id"]][arm].append({"variant":a["variant"],"finished":a["stopped"],
                                     "reward":reward(row,x),"tests":x,"tokens":a.get("tokens"),"cost":a.get("cost")})
    report={k:dict(repo=rows[k]["repo"],qualified=qualified(rows[k],scores),attempts=v) for k,v in results.items()}
    (HERE/(phase+"-results.json")).write_text(json.dumps(report,indent=2)+"\n")
    for name in sorted({k for variants in results.values() for k in variants}):
        xs=[a for k,d in report.items() if d["qualified"] for a in d["attempts"].get(name,[])]
        print(name,sum(a["reward"]==1 for a in xs),len(xs))
    print("qualified",sum(r["qualified"] for r in report.values()),"/",len(report))
    if phase=="self":
        groups=[sorted(r["attempts"]["hereditary"],key=lambda a:int(a["variant"].rsplit("-",1)[1]))
                for r in report.values() if r["qualified"]]
        print("mixed among first two and all four",*[sum(len({a["reward"] for a in g[:n]})>1 for g in groups) for n in (2,4)])


if __name__=="__main__":
    lab=Path(sys.argv[1])
    (prepare if sys.argv[2]=="prepare" else report)(lab,sys.argv[3])
