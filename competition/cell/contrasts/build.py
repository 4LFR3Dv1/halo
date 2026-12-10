"""Build paired executable edit choices, then seal the training and transfer manifests."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

from qualify import HERE, EVO, digest, read


def source_text(text):
    lines=text.strip().splitlines()
    if lines[0].startswith("```") and lines[-1].strip()=="```":
        text="\n".join(lines[1:-1])
    return text


def save_candidate(raw,name,code):
    data={"choices":[{"message":{"content":code}}],"usage":{"cost":0}}
    (raw/name).write_text(json.dumps(data))


def score(work):
    subprocess.run(["node","grade.cjs","score"],cwd=work,check=True,stdout=subprocess.DEVNULL)
    return {r["file"]:r for r in read(work/"grades.json")}


def excerpt(code,line):
    # The two actions replace exactly the displayed line, in this source window.
    parts=code.splitlines()
    window=parts[max(0,line-12):line]+["/* choose the implementation here */"]+parts[line+1:line+13]
    return "\n".join(window)


def append_state(rows,identity,repo,issue,window,good,bad,evidence,kind):
    rows.append(dict(id=identity,repo=repo,issue=issue,window=window,good=good,bad=bad,evidence=evidence,kind=kind))


def collect_modules(lab,records):
    rng=random.Random(19817)
    ops={"===":"!==","!==":"===","<=":"<",">=":">","<":"<=",">":">=","&&":"||","||":"&&"}
    pattern=re.compile(r"===|!==|<=|>=|&&|\|\||(?<!=)[<>](?!=)")
    rows=[]
    for group in ("partial-v2","partial-v3"):
        root=lab/group
        specs=read((root if group=="partial-v2" else root/"contract-audit")/"contracts.json")
        with tempfile.TemporaryDirectory(dir=lab) as tmp:
            work=Path(tmp);raw=work/"raw";raw.mkdir()
            for name in ("sources.json","grade.cjs"):
                shutil.copy(root/name,work)
            extra=read(HERE/"qualification-tests.json")[group]
            for s,tests in zip(specs,extra,strict=True):
                s["tests"].extend(read(EVO/"unseen-windows.json") if t[1]=="@unseen-windows" else t for t in tests)
            (work/"contracts.json").write_text(json.dumps(specs))
            candidates=defaultdict(list)
            for idx,r in enumerate(records):
                if not r["source"].startswith(group+"/"):
                    continue
                task=int(r["task"].split("/")[1]);code=source_text(r["target"]);lines=code.splitlines()
                positions=[(i,m) for i,line in enumerate(lines) if len(line)<240 and not line.strip().startswith(("*","/","@")) and ("if" in line or "while" in line or "for" in line or "return" in line) for m in pattern.finditer(line)]
                rng.shuffle(positions)
                for n,(i,match) in enumerate(positions[:10]):
                    old=lines[i]
                    new=old[:match.start()]+ops[match.group()]+old[match.end():]
                    name=f"{task}-{idx}-{n}.json"
                    save_candidate(raw,name,"\n".join(lines[:i]+[new]+lines[i+1:]))
                    candidates[idx].append((name,old,new,excerpt(code,i)))
            grades=score(work)
            for idx,variants in candidates.items():
                r=records[idx];s=specs[int(r["task"].split("/")[1])]
                for name,good,bad,window in variants:
                    checks=grades[name]["tests"]
                    if not checks[0] or not any(checks[1:]) or all(checks):
                        continue
                    failed=", ".join(t[0] for t,x in zip(s["tests"],checks,strict=True) if not x)
                    append_state(rows,r["source"],r["repo"],s["issue"],window,good,bad,"The qualified implementation passes every check; the alternative fails "+failed+".",r["kind"])
                    break
    return rows


def recovery_actions(corpus):
    rows=[]
    for trace,t,issue in [
        ("addict-2",22,"Insert the missing get_path unit tests into the current file using a unique anchor."),
        ("sortedcontainers-3",21,"Correct the new range test to respect the custom descending sort key and preserve the existing assertions.")]:
        folder=corpus/"initials"/trace/"initial"
        grade=read(folder/"grade.json")
        assert grade["pass"] and hashlib.sha256((folder/"submission.patch").read_bytes()).hexdigest()==grade["sha256"]
        def step(i):
            return read(folder/f"step-{i:02}.json")["messages"]
        def args(i):
            return json.loads(step(i)[0]["tool_calls"][0]["function"]["arguments"])
        assert json.loads(step(t)[1]["content"])=="written"
        if trace=="addict-2":
            assert "error" in json.loads(step(20)[1]["content"])
            good=args(t)["old"];bad=args(20)["old"]
            window=json.loads(step(21)[1]["content"])
            issue+=" Select the text to use as the replacement anchor."
            evidence="The longer anchor was rejected. The subsequent read and the shorter anchor produced a successful edit."
        else:
            good=args(t)["new"];bad=args(t)["old"]
            assert json.loads(step(20)[1]["content"])["exit"]==1 and json.loads(step(22)[1]["content"])["exit"]==0
            text=args(19)["text"]
            pos=text.index(bad)
            window=text[max(0,pos-650):pos]+"/* choose the assertions here */"
            evidence="The ascending expectation failed; all nine tests passed after the descending expectation was applied."
        repo="mewwts/addict" if trace=="addict-2" else "grantjenks/python-sortedcontainers"
        append_state(rows,trace+f"/{t}",repo,issue,window,good,bad,evidence,"historical-action")
    return rows


def transfer(lab,case_file="transfer-cases.json",prefix="transfer"):
    rows=[]
    with tempfile.TemporaryDirectory(dir=lab) as tmp:
        work=Path(tmp);raw=work/"raw";raw.mkdir();shutil.copy(lab/"grade.cjs",work)
        specs=read(HERE/case_file)
        (work/"sources.json").write_text(json.dumps([{"repo":s["repo"]} for s in specs]))
        (work/"contracts.json").write_text(json.dumps([{"tests":[["contract",s["test"],True]]} for s in specs]))
        for i,s in enumerate(specs):
            url=f"https://raw.githubusercontent.com/{s['repo']}/{s['sha']}/index.js"
            with urlopen(url,timeout=30) as response:
                src=response.read().decode()
            code=src+"\n"+s["code"]
            save_candidate(raw,f"{i}-base.json",code)
            for j,(good,bad) in enumerate(s["edits"]):
                assert s["code"].count(good)==1
                save_candidate(raw,f"{i}-{j}.json",src+"\n"+s["code"].replace(good,bad))
                line=next(n for n,l in enumerate(s["code"].splitlines()) if good in l)
                winner=s["code"].splitlines()[line]
                append_state(rows,f"{prefix}/{i}/{j}",s["repo"],s["issue"],excerpt(s["code"],line),winner,winner.replace(good,bad),"","unseen")
        grades=score(work)
        mismatches=[k for k,r in grades.items() if r["pass"]!=k.endswith("-base.json")]
        if mismatches:
            raise ValueError(f"Invalid reference or undetected transfer mutation: {mismatches}")
    return rows


def main(lab,corpus):
    rows=collect_modules(lab,read(lab/"generation-one"/"qualified.json"))+recovery_actions(corpus)
    held=transfer(lab)
    assert not set(r["repo"] for r in rows)&set(r["repo"] for r in held)
    data={"train":rows,"transfer":held}
    out=lab/"generation-one"/"pairs.json"
    out.write_text(json.dumps(data))
    summary={"sha256":hashlib.sha256(out.read_bytes()).hexdigest(),"train":[[r["id"],r["repo"],r["kind"]] for r in rows],"transfer":[[r["id"],r["repo"]] for r in held]}
    (HERE/"seal.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(len(rows),len(held),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
