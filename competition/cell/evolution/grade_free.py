"""Apply free submissions and run the frozen maintenance suites in isolated QuickJS."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import shutil
import subprocess


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def apply(row, result):
    if result["truncated"]:
        return "truncated",None
    text=result["text"].strip()
    fence=re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```",text,flags=re.S)
    if fence:
        text=fence[1].strip()
    if text=="KEEP":
        return "keep",row["code"]
    try:
        edit=json.loads(text)
    except ValueError:
        return "invalid",None
    if not isinstance(edit,dict) or set(edit)!={"old","new"} or not all(isinstance(v,str) for v in edit.values()):
        return "invalid",None
    if not edit["old"] or row["code"].count(edit["old"])!=1:
        return "unmatched",None
    return "edit",row["code"].replace(edit["old"],edit["new"],1)


def grade(root,struct,results):
    review=root/"harder"/"review"
    work=root/"writer-free-grade"
    raw=work/"raw"
    raw.mkdir(exist_ok=True,parents=True)
    for f in ("sources.json","contracts.json"):
        shutil.copy(review/f,work/f)
    shutil.copy(root/"grade.cjs",work/"grade.cjs")
    inputs={r["id"]:r for r in read(struct/"transfer.json")}
    generations=read(results)
    assert len(generations)==80 and len({(r["id"],r["arm"],r["condition"]) for r in generations})==80
    receipts={}
    def submit(filename,code):
        (raw/filename).write_text(json.dumps({"choices":[{"message":{"content":code}}],"usage":{"cost":0}}))
    for name,r in inputs.items():
        submit(name.replace(".json","-original.json"),r["code"])
    for g in generations:
        r=inputs[g["id"]]
        status,code=apply(r,g)
        filename=g["id"].replace(".json",f"-{g['arm']}-{g['condition']}.json")
        receipts[filename]={k:g[k] for k in ("id","arm","condition","message","stop")}
        receipts[filename].update(status=status,original=r["yes"])
        submit(filename,code if code is not None else "export {};")
    subprocess.run(["node","grade.cjs","score"],cwd=work,stdout=subprocess.DEVNULL,check=True)
    grades={r["file"]:r for r in read(work/"grades.json")}
    for key,r in inputs.items():
        assert grades[key.replace(".json","-original.json")]["pass"]==r["yes"]
    for key,r in receipts.items():
        r["tests"]=grades[key]["tests"]
        r["pass"]=r["status"] in ("keep","edit") and all(r["tests"])
    comp={}
    def get(r,arm,cond):
        return next(g for g in generations if g["id"]==r and g["arm"]==arm and g["condition"]==cond)
    for cond in ("zero","shuffle"):
        pairs=[(get(k,"structural","correct"),get(k,"structural",cond)) for k in inputs]
        comp[cond]=dict(changed_message=sum(a["message"]!=b["message"] for a,b in pairs),
                        changed_tokens=sum(a["ids"]!=b["ids"] for a,b in pairs),
                        changed_verdict=sum(receipts[a["id"].replace(".json","-structural-correct.json")]["pass"]!=
                                            receipts[b["id"].replace(".json",f"-structural-{cond}.json")]["pass"] for a,b in pairs))
    return {"cases":list(receipts.values()),"controls":comp}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("lab","structural","generations","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(grade(a.lab,a.structural,a.generations),indent=2))
