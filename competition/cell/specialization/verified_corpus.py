"""Materialize source, reference edit and execution receipt for each qualified change."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent


def main(lab):
    root=lab/"maintenance-history"
    pool=json.loads((root/"tasks.json").read_text())
    receipts={}
    for f in HERE.glob("pool-qualification*.json"):
        run=json.loads(f.read_text())
        for sha,r in run["rows"].items():
            if r["qualified"]:
                assert sha not in receipts
                receipts[sha]=(run["job"],r)
    exposure={r["commit"] for r in json.loads((HERE/"repo-ceiling-job.json").read_text())["receipts"]}
    tok=Tokenizer.from_file(hf_hub_download("Qwen/Qwen4-35B-A3B","tokenizer-compat/tokenizer.json",
                            revision="c93e56b88723044caa5fb44d752795e41f7a0cc8"))
    result=[]
    tokens={}
    for r in pool:
        sha=r["commit"]
        if sha not in receipts:
            continue
        repo=root/r["repo"].replace("/","--")
        def git(*args):
            return subprocess.check_output(["git","-C",str(repo),*args],encoding="utf8",errors="replace")
        before={}
        for file in r["source"]:
            if git("ls-tree","--name-only",r["parent"],"--",file).strip():
                before[file]=git("show",r["parent"]+":"+file)
            else:
                before[file]=None
        diff=git("diff","--no-ext-diff",r["parent"],sha,"--",*r["source"])
        assert hashlib.sha256(diff.encode()).hexdigest()==r["patch_sha256"]
        split="exposed_diagnostic" if sha in exposure else "candidate"
        dt=len(tok.encode(diff,add_special_tokens=False).ids)
        tokens[split]=tokens.get(split,0)+dt
        result.append(dict(**r,split=split,parent_sources=before,reference_patch=diff,patch_tokens=dt,
                           execution_job=receipts[sha][0],qualification=receipts[sha][1]))
    assert len(result)==len(receipts)
    target=root/"verified.jsonl"
    with target.open("wb") as out:
        for row in result:
            out.write(json.dumps(row,ensure_ascii=True,separators=(",",":")).encode()+b"\n")
    rec=dict(qualified=len(result),exposed=len(exposure),candidate=len(result)-len(exposure),reference_patch_tokens=tokens,
             sha256=hashlib.sha256(target.read_bytes()).hexdigest(),by_repo={r:sum(i['repo']==r for i in result)
                        for r in sorted({i['repo'] for i in result})},
             entries=[{k:r[k] for k in ("repo","commit","parent","split","patch_sha256","patch_tokens","execution_job")} for r in result])
    (HERE/"verified-corpus.json").write_text(json.dumps(rec,indent=2)+"\n")
    print(rec["qualified"],rec["candidate"],tokens)


if __name__=="__main__":
    main(Path(sys.argv[1]))
