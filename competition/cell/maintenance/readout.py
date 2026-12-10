"""Derive the trial table from the controller's private evidence without exporting model text."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from statistics import median

from models import ROUTES
from sandbox import ROOT, TASKS


def load(file):
    return json.loads(file.read_text(encoding="utf8"))


def interaction_counts(path, turns):
    stats=Counter()
    for n,response in enumerate(turns,1):
        choice=response["choices"][0]
        if choice["finish_reason"]=="tool_calls":
            stats["native_tool_replies"]+=1
        observed=path/f"observation-{n:02}.json"
        if not observed.exists(): continue
        feedback=load(observed)
        if isinstance(feedback,dict):
            if str(feedback.get("error","")).startswith("Invalid action JSON:"):
                stats["invalid_action_replies"]+=1
            continue
        text=(choice["message"].get("content") or "").rsplit("</think>",1)[-1].strip()
        text=re.sub(r"^```(?:json)?\s*|\s*```$","",text)
        try:
            actions=json.loads(text)["actions"]
            outputs=json.loads(feedback.strip().splitlines()[-1])
        except (ValueError,TypeError,KeyError,IndexError):
            stats["unparsed_tool_batches"]+=1
            continue
        for action,response in zip(actions,outputs):
            if not isinstance(action,dict): continue
            op=action.get("op")
            if op in ("write","replace") and response=="written": stats["applied_edits"]+=1
            if op=="pytest" and isinstance(response,dict) and "exit" in response: stats["executed_test_calls"]+=1
    return dict(stats)


def summarize(root):
    data = []
    for t in TASKS:
        for arm in ROUTES:
            for rep in range(1,5):
                key=f"{t['id']}-{arm}-{rep}"
                path=root/key
                row=dict(id=key,task=t["id"],arm=arm,rep=rep)
                result=path/"result.json"
                if result.is_file():
                    r=load(result)
                    row.update(r,status="graded")
                    patch=path/"submission.patch"
                    if r.get("patch_sha256") and hashlib.sha256(patch.read_bytes()).hexdigest()!=r["patch_sha256"]:
                        raise ValueError("patch hash mismatch: "+key)
                    if r["pass"] and (r.get("contract")!=0 or r.get("regression")!=0 or not r.get("bytes")):
                        raise ValueError("inconsistent grade: "+key)
                elif (path/"infra.json").is_file():row["status"]="infrastructure"
                elif (path/"session.json").is_file():row["status"]="running"
                else:row["status"]="pending"
                turns=[load(f) for f in sorted(path.glob("turn-*.json"))]
                row["received"]=len(turns)
                row["interaction_counts"]=interaction_counts(path,turns)
                row["usage_usd"]=round(sum(float(t["usage"].get("cost") or 0) for t in turns),8)
                row["completion_tokens_observed"]=sum(t["usage"]["completion_tokens"] for t in turns)
                row["valid_reasoning_text"]=sum(bool((m:=t["choices"][0]["message"]).get("reasoning")
                                    or m.get("reasoning_content") or any(x.get("text") for x in (m.get("reasoning_details") or []))) for t in turns)
                row["length_stops"]=sum(t["choices"][0]["finish_reason"]=="length" for t in turns)
                row["providers"]=sorted({t.get("provider","unknown") for t in turns})
                row["recoveries"]=int((path/"recovery.json").is_file())
                grade=path/"grade.json"
                if grade.is_file():
                    row["failed_tests"]={suite:re.findall(r"^FAILED\s+([^\n]+?)(?:\s+-\s+|$)",entry["output"],flags=re.M)
                                         for suite,entry in load(grade).items()}
                data.append(row)
    return data


def report(rows):
    arms={}
    for arm in ROUTES:
        group=[r for r in rows if r["arm"]==arm]
        done=[r for r in group if r["status"]=="graded"]
        arms[arm]={"scheduled":len(group),"graded":len(done),"passed":sum(r["pass"] for r in done),
                   "applicable":sum(r.get("applicable",False) for r in done),
                   "public_pass":sum(r.get("regression")==0 for r in done),
                   "hidden_pass":sum(r.get("contract")==0 for r in done),
                   "turns":sum(r["received"] for r in group),
                   "with_reasoning_text":sum(r["valid_reasoning_text"] for r in group),
                   "cost_usd":round(sum(r["usage_usd"] for r in group),6),
                   "completion_tokens":sum(r["completion_tokens_observed"] for r in group),
                   "median_tokens_per_graded":median(r["completion_tokens_observed"] for r in done) if done else None,
                   "stops":dict(Counter(r["stop"] for r in done)), "statuses":dict(Counter(r["status"] for r in group))}
    return {"arms":arms,"tasks":[{"id":t["id"],**{a:sum(bool(r.get("pass")) for r in rows if r["arm"]==a and r["task"]==t["id"]) for a in ROUTES}} for t in TASKS],"attempts":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("evidence",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    value=report(summarize(args.evidence))
    if args.output: args.output.write_text(json.dumps(value,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(value["arms"],ensure_ascii=True))
