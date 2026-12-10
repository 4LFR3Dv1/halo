"""Read costs, experimental outcomes and the predeclared pilot gate from saved evidence."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def technical_gate(root,tasks):
    completed=0
    toolchain=False
    forks=True
    pairs=0
    capped=0
    baselines=True
    for t in tasks:
        b=root.parent/"baseline"/(t["id"]+".json")
        if not b.exists(): baselines=False
        else:
            d=read(b)
            baselines &= d.get("public",{}).get("exit")==0 and d.get("hidden",{}).get("exit")==1 and " passed" in d["public"]["output"]
        for rep in range(1,5):
            p=root/(t["id"]+"-"+str(rep))
            first=p/"initial"/"submitted.json"
            if not first.exists(): continue
            d=read(first)
            capped+=int(d["stop"]!="finish")
            if not (p/"initial"/"grade.json").exists(): continue
            completed+=1
            ops=set()
            for step in (p/"initial").glob("step-*.json"):
                msgs=read(step)["messages"]
                calls=msgs[0].get("tool_calls") or []
                for c, response in zip(calls,msgs[1:]):
                    name=c["function"]["name"]
                    try: v=json.loads(response["content"])
                    except ValueError: continue
                    if isinstance(v,dict) and "error" in v: continue
                    if name=="pytest" and not isinstance(v,dict): continue
                    ops.add(name)
            toolchain |= bool(ops & {"files","find","read"} and ops & {"write","replace"} and {"pytest","finish"}<=ops)
            if d["bytes"]:
                paths=[p/a/"submitted.json" for a in ["control","intervention"]]
                if not all(f.exists() and (f.parent/"grade.json").exists() for f in paths):
                    forks=False
                else:
                    ca,ia=map(read,paths)
                    pairs+=1
                    digest=read(p/"initial"/"grade.json")["sha256"]
                    forks &= ca["starting_patch"]==ia["starting_patch"]==digest and ca["parent_history"]==ia["parent_history"]
    ready=completed==len(tasks)*4 and toolchain and baselines and forks and pairs>0
    return dict(ready=bool(ready),initials=completed,baselines=bool(baselines),technical_toolchain=bool(toolchain),complete_forks=pairs,identical_starts=bool(forks),capped_initial=capped)


def summarize(root):
    rows=[]
    costs={}
    incomplete=0
    for task in read(ROOT/"tasks.json"):
        for rep in range(1,5):
            folder=root/f"{task['id']}-{rep}"
            item={"repo":task["repo"],"rep":rep}
            for arm in ("initial","control","intervention"):
                dest=folder/arm
                for f in dest.glob("turn-*.json"):
                    u=read(f)["usage"]
                    c=costs.setdefault(arm,{"usd":0,"calls":0,"tokens_in":0,"tokens_out":0,"unpriced_calls":0})
                    c["calls"]+=1
                    c["usd"]+=u.get("cost") or 0
                    c["unpriced_calls"]+=int(u.get("cost") is None)
                    c["tokens_in"]+=u["prompt_tokens"]
                    c["tokens_out"]+=u["completion_tokens"]
                if (dest/"grade.json").exists():
                    g=read(dest/"grade.json")
                    item[arm]={"pass":g["pass"],"bytes":g["bytes"],"public":g["public"]["exit"],"hidden":g["hidden"]["exit"],"stop":read(dest/"submitted.json")["stop"]}
            rows.append(item)
    counts=Counter()
    for r in rows:
        if "initial" not in r: continue
        initial=r["initial"]
        counts["graded_initial"]+=1
        if not initial["bytes"]:
            counts["empty"]+=1
            continue
        if "control" not in r or "intervention" not in r:
            incomplete+=1
            continue
        counts["graded_pairs"]+=1
        outcome=("initial_pass" if initial["pass"] else "initial_fail")
        counts[outcome]+=1
        states=(r["control"]["pass"],r["intervention"]["pass"])
        counts[outcome+"_"+{(True,True):"both_pass",(False,False):"both_fail",(True,False):"control_only",(False,True):"intervention_only"}[states]]+=1
    return dict(run="cell-review-dev02",gate=technical_gate(root,read(ROOT/"tasks.json")[:6]),counts=dict(counts),missing_review_pairs=incomplete,costs=costs,rows=rows)


if __name__=="__main__":
    report=summarize(Path(sys.argv[1]))
    if len(sys.argv)>2:
        Path(sys.argv[2]).write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2))
