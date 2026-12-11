"""Freeze disjoint repositories and localized source repair tasks before sampling."""
import difflib
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/"specialization"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,obj):
    path.write_bytes((json.dumps(obj,ensure_ascii=True,indent=2)+"\n").encode())


def main(lab):
    dest=lab/"genesis"
    dest.mkdir(exist_ok=True)
    pool=lab/"maintenance-history"
    assert sha(pool/"verified.jsonl")==json.loads((SPEC/"verified-corpus.json").read_text())["sha256"]
    source=lab/"scaling-source-tokens.jsonl"
    assert sha(source)==json.loads((SPEC/"code-pool.json").read_text())["sha256"]
    splits={"train":[],"test":[]}
    for raw in (pool/"verified.jsonl").read_text(encoding="utf8").splitlines():
        r=json.loads(raw)
        if r["split"]!="candidate":
            continue
        split={"ramda/ramda":"train","simple-statistics/simple-statistics":"test"}[r["repo"]]
        repo=pool/r["repo"].replace("/","--")
        options=[]
        for name,old in r["parent_sources"].items():
            if not name.endswith(".js"):
                continue
            result=subprocess.run(["git","-C",str(repo),"show",r["commit"]+":"+name],capture_output=True)
            if result.returncode:
                continue
            new=result.stdout.decode().splitlines(keepends=True)
            before=(old or "").splitlines(keepends=True)
            for kind,i,j,k,l in difflib.SequenceMatcher(None,before,new,autojunk=False).get_opcodes():
                body="".join(new[k:l])
                if kind=="equal" or not body.strip() or not any(re.search(r"\w",line) and not line.lstrip().startswith(("*","/","import ","export {")) for line in new[k:l]):
                    continue
                # Prefer actual executable changes in an existing function to a complete new file.
                score=(bool(old),len(body)<=800,min(120,len(body)),name,-k)
                options.append((score,name,new,k,l,body,"".join(before[i:j])))
        if not options:
            raise ValueError(r["commit"])
        _,name,lines,k,l,body,old=max(options,key=lambda x:x[0])
        prefix="".join(lines[:k]);suffix="".join(lines[l:])
        visible=prefix[-2600:]+"\n/* INSERT REPLACEMENT HERE */\n"+suffix[:1800]
        prompt=(f"Maintain {r['repo']} in {name}. Request: {r['title']}.\n"
                f"The surrounding edits are already applied. Replace the marked region. Previous contents of that region:\n{old[:1100]}\n"
                f"Current surrounding code:\n{visible}\nReturn only the replacement JavaScript or TypeScript lines.")
        splits[split].append(dict(id=r["commit"],parent=r["parent"],repo=r["repo"],file=name,prompt=prompt,
                        start=k,end=l,answer=body,previous=old,tests=r["tests"],test_count=r["qualification"]["reference"]["tests"]))
    assert all(len(s)==24 for s in splits.values())
    out={}
    for k,rows in splits.items():
        rows.sort(key=lambda r:r["id"])
        write(dest/(k+".json"),rows)
        out[k]=dict(repo=rows[0]["repo"],ids=[r["id"] for r in rows],sha256=sha(dest/(k+".json")))
    # Select the primary development readout before any model generation. Preserve the other 20.
    out["evaluation_panel"]=random.Random(8047).sample(out["test"]["ids"],4)
    tokens=[len(json.loads(line)["ids"]) for line in source.read_text().splitlines()]
    out["auxiliary"]=dict(sha256=sha(source),sequences=len(tokens),raw=sum(tokens),targets=sum(n-1 for n in tokens))
    write(HERE/"seal.json",out)
    print(out["auxiliary"])


if __name__=="__main__":
    main(Path(sys.argv[1]))
