"""Build a source-only continued-pretraining pool with exact ancestral tokenizer counts."""
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
REV="c93e56b88723044caa5fb44d752795e41f7a0cc8"
NO_CODE={"ramda/ramda","simple-statistics/simple-statistics"}
EXCLUDE=re.compile(r"(?:^|/)(?:tests?|__tests__|fixtures?|examples?|benchmarks?|generated|vendor|node_modules)(?:/|\.)|(?:\.test|\.spec|-test)\.|(?:\.min|\.d)\.(?:js|ts)$",re.I)


def build(lab):
    root=lab/"maintenance-history"
    pins=json.loads((HERE/"pool-receipt.json").read_text())["revisions"]
    path=Path(hf_hub_download("Qwen/Qwen4-35B-A3B","tokenizer-compat/tokenizer.json",revision=REV))
    tok=Tokenizer.from_file(str(path))
    duplicate=set()
    seen_files=set()
    by_repo={}
    target=lab/"scaling-source-tokens.jsonl"
    out_sha=hashlib.sha256()
    with target.open("wb") as output:
        for name,rev in sorted(pins.items()):
            if name in NO_CODE:
                continue
            repo=root/name.replace("/","--")
            def git(*args):
                return subprocess.check_output(["git","-C",str(repo),*args])
            entries=git("ls-tree","-r",rev).decode().splitlines()
            eligible=[]
            licenses={}
            for entry in entries:
                attr,file=entry.split("\t",1)
                mode,typ,blob=attr.split()
                if typ!="blob" or mode!="100644":
                    continue
                if re.fullmatch(r"(?:LICEN[CS]E|COPYING)(?:\.[A-Za-z]+)?",file,re.I):
                    licenses[file]=blob
                source_path=re.match(r"^(?:(?:pkgs|packages)/[^/]+/)?(?:src|source|lib)/",file)
                if source_path and file.endswith((".js",".ts",".mjs")) and not EXCLUDE.search(file):
                    eligible.append((file,blob))
            random.Random(name+rev).shuffle(eligible)
            windows=tokens=files=0
            proc=subprocess.Popen(["git","-C",str(repo),"cat-file","--batch"],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
            try:
                for file,blob in eligible:
                    if tokens>=400000:
                        break
                    if blob in seen_files:
                        continue
                    seen_files.add(blob)
                    proc.stdin.write((blob+"\n").encode())
                    proc.stdin.flush()
                    h=proc.stdout.readline().split()
                    data=proc.stdout.read(int(h[-1]))
                    assert proc.stdout.read(1)==b"\n"
                    if len(data)>300000 or b"\x00" in data or re.search(b"@generated|automatically generated|auto-generated",data[:700],re.I):
                        continue
                    source=data.decode("utf8","replace")
                    if max(map(len,source.splitlines()),default=0)>1500:
                        continue
                    ids=tok.encode(source,add_special_tokens=False).ids
                    used=False
                    for start in range(0,len(ids),384):
                        chunk=ids[start:start+384]
                        if len(chunk)<32:
                            continue
                        raw=json.dumps(chunk,separators=(",",":")).encode()
                        key=hashlib.sha256(raw).hexdigest()
                        if key in duplicate:
                            continue
                        duplicate.add(key)
                        row=json.dumps(dict(repo=name,commit=rev,file=file,blob=blob,offset=start,ids=chunk),
                                       ensure_ascii=True,separators=(",",":")).encode()+b"\n"
                        output.write(row)
                        out_sha.update(row)
                        windows+=1
                        tokens+=len(chunk)
                        used=True
                    files+=int(used)
            finally:
                proc.stdin.close()
                proc.wait()
            by_repo[name]=dict(windows=windows,tokens=tokens,files=files,license_blobs=licenses)
    result=dict(sha256=out_sha.hexdigest(),tokenizer_revision=REV,tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                repos=by_repo,windows=sum(r["windows"] for r in by_repo.values()),tokens=sum(r["tokens"] for r in by_repo.values()),
                files=sum(r["files"] for r in by_repo.values()))
    (HERE/"code-pool.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["windows"],result["tokens"],result["files"])


if __name__=="__main__":
    build(Path(sys.argv[1]))
