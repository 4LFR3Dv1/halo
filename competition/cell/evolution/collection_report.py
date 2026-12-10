"""Summarize provider receipts, artifacts and controlled replays without exporting private text."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarize(p):
    rows=[]
    for grade in read(p/"grades.json"):
        f=p/"raw"/grade["file"]
        response=read(f)
        choice=response["choices"][0]
        content=choice["message"].get("content") or ""
        fence=re.fullmatch(r"\s*```(?:js|javascript|mjs)?\s*\n(.*?)\n```\s*",content,re.S|re.I)
        code=fence[1] if fence else re.sub(r"^\s*```(?:js|javascript|mjs)?\s*\n","",content,count=1,flags=re.I)
        syntax=None
        if content:
            parsed=subprocess.run(["node","--input-type=module","--check"],input=code,encoding="utf8",capture_output=True)
            syntax=parsed.returncode==0
        passed=grade["pass"] and choice["finish_reason"]=="stop"
        if choice["finish_reason"]=="error":
            category="provider-error"
        elif not content:
            category="no-delivered-module"
        elif not syntax:
            category="fragment" if choice["finish_reason"]=="length" else "non-parsing-module"
        elif passed:
            category="preservation-candidate"
        elif all(grade["tests"][:2]):
            category="secondary-failure"
        else:
            category="other-executable"
        rows.append(dict(id=f.stem,repo=grade["repo"],finish=choice["finish_reason"],category=category,
                         characters=len(content),parses=syntax,checks=grade["tests"],passed=passed,
                         sha256=sha(f),cost_usd=response["usage"]["cost"]))
    return dict(rows=rows,categories=dict(Counter(r["category"] for r in rows)),
                cost_usd=round(sum(r["cost_usd"] for r in rows),9))


def main(lab,out):
    v2=lab/"partial-v2"
    v3=lab/"partial-v3"
    groups={"collection1":v2,"collection2_original":v3,"collection2_audit":v3/"contract-audit",
            "interruption_replay":v2/"replay-interruption","syntax_replay":v3/"contract-audit"/"replay-syntax",
            "partial_replay":v2/"replay-recovered-partial","witness_replay":v2/"replay-witness"}
    result={k:summarize(p) for k,p in groups.items()}
    for label in ("interruption_replay","syntax_replay","partial_replay","witness_replay"):
        result[label]["manifest"]=read(groups[label]/"manifest.json")
    for label,root in (("collection1",v2),("collection2_original",v3)):
        result[label]["protocol"]=read(root/"protocol.json")
        result[label]["reference_checks"]=read(root/"validation.json")
    result["collection2_audit"]["contract_hash"]=sha(groups["collection2_audit"]/"contracts.json")
    result["unique_inference_cost_usd"]=round(sum(result[k]["cost_usd"] for k in result if k!="collection2_audit"),9)
    out.write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
