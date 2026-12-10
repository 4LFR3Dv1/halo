"""Record paired results and itemized costs without putting raw transcripts in the ledger."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
from report import ROOT, read, summarize

RUN = "cell-review-dev02"


def record(key, title, data):
    event={"key":RUN+"/"+key,"run":RUN,"type":"observation","data":{"title":title,**data}}
    subprocess.run(["node",str(ROOT.parent/"ledger"/"server.cjs"),"append"],
                   input=json.dumps(event),text=True,check=True,capture_output=True)


def main(root,stage):
    report=summarize(root)
    tasks=read(ROOT/"tasks.json")
    selected=tasks[:6] if stage=="pilot" else tasks
    repos={t["repo"] for t in selected}
    rows=[r for r in report["rows"] if r["repo"] in repos]
    if not all("initial" in r and (not r["initial"]["bytes"] or ("control" in r and "intervention" in r)) for r in rows):
        raise SystemExit("Stage incomplete")
    out=ROOT/("pilot-results.json" if stage=="pilot" else "results.json")
    out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    lines=["# Cell paired maintenance review", "",f"Stage: {stage}. Route: Qwen4 35B-A3B xhigh via Hugging Face / Prime Intellect.","",
           "| Repository | Attempt | Initial | Free review | Prediction and checks |","|---|---:|---|---|---|"]
    for row in rows:
        def label(arm):
            if arm not in row: return "—"
            d=row[arm]
            return ("Pass" if d["pass"] else ("Empty" if not d["bytes"] else "Fail"))+" ("+d["stop"]+")"
        lines.append("| "+" | ".join([row["repo"],str(row["rep"]),label("initial"),label("control"),label("intervention")])+" |")
        record(row["repo"]+"/"+str(row["rep"]),row["repo"]+" · tentativa "+str(row["rep"]),row)
    lines.extend(["","## Inference usage","","| Stage | Responses | Input tokens | Output tokens | Reported USD |","|---|---:|---:|---:|---:|"])
    for arm,c in report["costs"].items():
        lines.append(f"| {arm} | {c['calls']} | {c['tokens_in']} | {c['tokens_out']} | {c['usd']:.6f} |")
    (ROOT/("PILOT.md" if stage=="pilot" else "RESULTS.md")).write_text("\n".join(lines)+"\n",encoding="utf8")
    record(stage,stage+" · resultados e consumo de inferência",{k:v for k,v in report.items() if k!="rows"})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=["pilot","final"])
    a=p.parse_args()
    main(a.root,a.stage)
