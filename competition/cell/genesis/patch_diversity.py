"""Compare structural and executable diversity after applying each generated region."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def main(lab,phase):
    p=lab/"genesis"
    cases={r["id"]:r for r in json.loads((p/"train.json").read_text(encoding="utf8"))}
    attempts=json.loads((p/(phase+".json")).read_text(encoding="utf8"))
    comp=json.loads((HERE/(phase+"-comparison.json")).read_text())
    repo=lab/"maintenance-history"/"ramda--ramda"
    cache={}
    mapped=[]
    for a in attempts:
        if not a["stopped"] or not a["source"].strip():
            continue
        r=cases[a["id"]]
        if r["id"] not in cache:
            data=subprocess.check_output(["git","-C",str(repo),"show",r["id"]+":"+r["file"]])
            cache[r["id"]]=data.decode("utf8").splitlines(keepends=True)
        old=cache[r["id"]]
        code="".join(old[:r["start"]])+a["source"]+"".join(old[r["end"]:])
        mapped.append(dict(key=a["id"]+"_"+a["variant"],code=code))
    result=subprocess.run(["node",str(HERE/"patch_structure.cjs"),str(p/"parser"/"node_modules"/"acorn")],
                          check=True,input=json.dumps(mapped).encode(),capture_output=True)
    ast=json.loads(result.stdout)
    report={}
    for arm,rows in comp["by_task"].items():
        groups=defaultdict(set)
        parseable=0
        equivalent=0
        for a in attempts:
            if not a["variant"].startswith(arm+"-") or a["id"] not in rows:
                continue
            h=ast.get(a["id"]+"_"+a["variant"])
            groups[a["id"]]
            if h:
                groups[a["id"]].add(h)
                parseable+=1
                equivalent+=int(any(x["rep"]==a["rep"] and x["reward"]==1 for x in rows[a["id"]]))
        report[arm]=dict(structural_patterns_mean=mean(len(x) for x in groups.values()),
                         multiple_structural_patterns=sum(len(x)>1 for x in groups.values()),parseable=parseable,
                         passed_among_parseable=equivalent,by_task={k:sorted(v) for k,v in groups.items()})
    (HERE/(phase+"-patch-diversity.json")).write_text(json.dumps(report,indent=2)+"\n")
    print({a:{k:v for k,v in r.items() if k!="by_task"} for a,r in report.items()})


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
