"""Export autonomous passing modules to the private lab with separate evaluation receipts."""
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def export(lab,summary):
    rows=[]
    for run,folder in (("collection1","partial-v2"),("collection2_audit","partial-v3")):
        root=lab/folder
        sources=read(root/"sources.json")
        contracts=read(root/"contracts.json")
        for row in summary[run]["rows"]:
            if not row["passed"]:
                continue
            task=int(row["id"].split("-")[0])
            source=sources[task]
            raw=root/"raw"/(row["id"]+".json")
            assert hashlib.sha256(raw.read_bytes()).hexdigest()==row["sha256"]
            content=read(raw)["choices"][0]["message"]["content"]
            messages=[
                {"role":"system","content":"You maintain a JavaScript library. Return only the complete revised index.js ESM source. Preserve its other public behavior."},
                {"role":"user","content":f"Repository: {source['repo']} at {source['sha']}\nChange requested: {contracts[task]['issue']}\nCurrent index.js:\n{source['source']}"},
                {"role":"assistant","content":content},
            ]
            rows.append({"purpose":"preservation-candidate","source":folder+"/"+row["id"],
                         "trace_sha256":row["sha256"],"messages":messages})
    out=lab/"evolution-preservation.jsonl"
    out.write_bytes(b"".join(json.dumps(r,ensure_ascii=True).encode()+b"\n" for r in rows))
    return {"rows":len(rows),"distinct_completions":len({r["messages"][-1]["content"] for r in rows}),
            "sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"file":out.name}


if __name__=="__main__":
    print(json.dumps(export(Path(sys.argv[1]),read(Path(sys.argv[2])))))
