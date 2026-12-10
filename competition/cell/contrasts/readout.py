"""Execute free edits in isolated QuickJS and summarize paired gains and regressions."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

from build import save_candidate, score
from qualify import HERE, read


def line(edit):
    if not edit["stop"]:
        return None
    s=edit["text"].strip()
    fence=re.fullmatch(r"```(?:js|javascript)?\s*\n(.+?)\n```",s,re.S|re.I)
    if fence:
        s=fence[1].strip()
    return s if s and len(s.splitlines())==1 else None


def measure(lab,result=None,*,new=False,edits_only=False):
    specs=read(HERE/("confirmation-cases.json" if new else "transfer-cases.json"))
    grid={s["repo"]:s["grid"] for s in specs} if new else read(HERE/"verification-grid.json")
    data=read(lab/"generation-one"/"pairs.json")
    assert hashlib.sha256((lab/"generation-one"/"pairs.json").read_bytes()).hexdigest()==read(HERE/"seal.json")["sha256"]
    if new:
        data["transfer"]=read(lab/"generation-one"/"confirmation.json")
    with tempfile.TemporaryDirectory(dir=lab) as tmp:
        work=Path(tmp);raw=work/"raw";raw.mkdir();shutil.copy(lab/"grade.cjs",work)
        sources=[]
        for spec in specs:
            with urlopen(f"https://raw.githubusercontent.com/{spec['repo']}/{spec['sha']}/index.js",timeout=30) as r:
                sources.append(r.read().decode())
        (work/"sources.json").write_text(json.dumps([{"repo":s["repo"]} for s in specs]))
        assert set(grid)=={s["repo"] for s in specs}
        (work/"contracts.json").write_text(json.dumps([{"tests":[["contract",s["test"],True],["grid",grid[s["repo"]],True]]} for s in specs]))
        def submit(state,arm,replacement):
            _,i,j=state["id"].split("/")
            base=specs[int(i)]["code"].splitlines()
            assert sum(x==state["good"] for x in base)==1
            base[base.index(state["good"])]=replacement
            save_candidate(raw,f"{i}-{j}-{arm}.json",sources[int(i)]+"\n"+"\n".join(base))
        for state in data["transfer"]:
            submit(state,"reference",state["good"])
            submit(state,"mutation",state["bad"])
        if result:
            for arm,r in result["arms"].items():
                edits={e["id"]:e for e in r["edits"]}
                assert len(edits)==len(data["transfer"])
                for state in data["transfer"]:
                    submitted=line(edits[state["id"]])
                    submit(state,arm,submitted if submitted is not None else "/* invalid */ !")
        grades=score(work)
        for k,r in grades.items():
            if "reference" in k:
                assert r["tests"]==[True,True],k
            elif "mutation" in k:
                assert not r["tests"][0],k
        if not result:
            print("Validated reference and mutation on",len(data["transfer"]),"states.")
            return
        if edits_only:
            return {arm:[dict(id=s["id"],repo=s["repo"],
                              tests=grades["-".join(s["id"].split("/")[1:])+"-"+arm+".json"]["tests"],
                              stop=next(e["stop"] for e in r["edits"] if e["id"]==s["id"]))
                         for s in data["transfer"]] for arm,r in result["arms"].items()}
        summary={}
        details={}
        for arm,r in result["arms"].items():
            records=[]
            for state in data["transfer"]:
                _,i,j=state["id"].split("/")
                ans=[o for o in r["transfer"] if o["id"]==state["id"]]
                assert len(ans)==2 and set(o["order"] for o in ans)=={0,1}
                edit=next(e for e in r["edits"] if e["id"]==state["id"])
                checks=grades[f"{i}-{j}-{arm}.json"]["tests"]
                records.append(dict(id=state["id"],repo=state["repo"],primary=checks[0],both=all(checks),
                                    valid_line=line(edit) is not None,stop=edit["stop"],robust=all(o["correct"] for o in ans),
                                    order_scores=[o["correct"] for o in ans],next_scores=[o["unconstrained_next"] for o in ans]))
            details[arm]=records
            summary[arm]={k:sum(x[k] for x in records) for k in ("primary","both","valid_line","robust","stop")}
            summary[arm]["choice_presentations"]=sum(sum(x["order_scores"]) for x in records)
            summary[arm]["unconstrained_choice_presentations"]=sum(sum(x["next_scores"]) for x in records)
            summary[arm]["stages"]=[dict(method=s["method"],updates=len(s["steps"]),seconds=s["seconds"],
                                         mixed_groups=sum(x["mixed"] or 0 for x in s["steps"])) for s in r["stages"]]
            summary[arm]["sha256"]=r.get("sha256");summary[arm]["parent"]=r.get("parent")
        contrasts={}
        for a,b in (("B","A"),("C","A"),("C","B"),("D","C"),("D","E"),("D","A"),("E","A")):
            changes={}
            for metric in ("primary","both","robust"):
                pairs=list(zip(details[a],details[b],strict=True))
                gain=[r["id"] for r,q in pairs if r[metric] and not q[metric]]
                loss=[r["id"] for r,q in pairs if q[metric] and not r[metric]]
                changes[metric]={"gain":gain,"loss":loss}
            contrasts[a+"-"+b]=changes
        return {"arms":summary,"contrasts":contrasts,"states":details,"train_states":result["train_states"],
                "teacher_correct":result["teacher_correct"],"seed":result["seed"]}


if __name__=="__main__":
    lab=Path(sys.argv[1])
    if len(sys.argv)==2:
        measure(lab)
    else:
        out=measure(lab,read(Path(sys.argv[2])))
        (HERE/"scores.json").write_text(json.dumps(out,indent=2)+"\n")
        print({k:(r["primary"],r["both"],r["robust"]) for k,r in out["arms"].items()})
