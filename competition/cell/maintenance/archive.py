"""Verify all scheduled attempts and create a portable private evidence archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile

from readout import load, summarize

ALLOWED=re.compile(r"(?:session|result|grade|infra|recovery|resume-history|turn-\d{2}|observation-\d{2})\.json|submission\.patch")


def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def archive(root, target, receipt):
    rows=summarize(root)
    if len(rows)!=48 or any(r["status"]!="graded" for r in rows):
        raise ValueError("Expected all 48 graded attempts")
    sessions=set()
    generations=set()
    sources={}
    indices={}
    for r in rows:
        folder=root/r["id"]
        sid=load(folder/"session.json")["sandbox"]
        if sid in sessions: raise ValueError("Initial sandbox reused: "+sid)
        sessions.add(sid)
        if r["calls"]!=r["received"] or r["calls"]>14 or r["completion_tokens_observed"]>32768:
            raise ValueError("Turn count or budget mismatch: "+r["id"])
        for n in range(1,r["calls"]+1):
            t=load(folder/f"turn-{n:02}.json")
            if t["id"] in generations: raise ValueError("Provider receipt reused")
            generations.add(t["id"])
        index={}
        for file in sorted(folder.iterdir()):
            if file.is_file() and ALLOWED.fullmatch(file.name):
                name=r["id"]+"/"+file.name
                index[file.name]=digest(file)
                sources[name]=file
        indices[r["id"]]=index
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp=target.with_suffix(".tmp")
    with tarfile.open(tmp,"w:gz",compresslevel=6) as tar:
        for name,file in sorted(sources.items()):tar.add(file,arcname=name,recursive=False)
    with tarfile.open(tmp,"r:gz") as tar:
        for item in tar:
            trial,name=item.name.split("/",1)
            if hashlib.sha256(tar.extractfile(item).read()).hexdigest()!=indices[trial][name]:
                raise ValueError("Archive mismatch: "+item.name)
    os.replace(tmp,target)
    value=dict(attempts=len(rows),initial_sandboxes=len(sessions),unique_responses=len(generations),
               files=len(sources),archive_bytes=target.stat().st_size,archive_sha256=digest(target),indices=indices)
    receipt.write_text(json.dumps(value,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps({k:v for k,v in value.items() if k!="indices"}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("evidence","archive","receipt"):p.add_argument(arg,type=Path)
    args=p.parse_args()
    archive(args.evidence,args.archive,args.receipt)
