"""Validate preservation and neutral recovery artifacts using frozen and additional suites."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVO = HERE.parent / "evolution"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=True,sort_keys=True).encode()).hexdigest()


def main(lab):
    frozen=read(EVO/"collection.json")
    extra=read(HERE/"qualification-tests.json")
    original=[json.loads(s) for s in (lab/"evolution-preservation.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(original)==21
    eligible={r["source"]:r for r in original}
    rows=[]
    results=[]
    prompts={}
    for group,initial,later,mode in [("partial-v2","collection1","interruption_replay","interruption"),("partial-v3","collection2_audit","syntax_replay","syntax")]:
        root=lab/group
        suite=root if mode=="interruption" else root/"contract-audit"
        sources,contracts=read(root/"sources.json"),read(suite/"contracts.json")
        for spec,tests in zip(contracts,extra[group],strict=True):
            for test in tests:
                spec["tests"].append(read(EVO/"unseen-windows.json") if test[1]=="@unseen-windows" else test)
        with tempfile.TemporaryDirectory(dir=lab) as tmp:
            work=Path(tmp)
            (work/"raw").mkdir()
            shutil.copy(lab/"grade.cjs",work)
            shutil.copy(root/"sources.json",work)
            (work/"contracts.json").write_text(json.dumps(contracts))
            subprocess.run(["node","grade.cjs","validate"],cwd=work,check=True,stdout=subprocess.DEVNULL)
            for coll in (initial,later):
                for r in frozen[coll]["rows"]:
                    if not r["passed"]:
                        continue
                    key=r["id"]
                    task=int(key.split("-")[0])
                    base=group+"/"+key
                    if coll==initial:
                        item=eligible[base]
                        ctx=item["messages"][:-1]
                        kind="preservation"
                        file=root/"raw"/(key+".json")
                    else:
                        if key.split("-")[2] not in ("control","budget"):
                            continue
                        run=suite/("replay-"+mode)
                        file=run/"raw"/(key+".json")
                        parent="-".join(key.split("-")[:2])
                        src=sources[task]
                        ctx=[{"role":"system","content":original[0]["messages"][0]["content"]},
                             {"role":"user","content":f"Repository: {src['repo']} at {src['sha']}\nChange requested: {contracts[task]['issue']}\nCurrent index.js:\n{src['source']}"}]
                        fragment=read(root/"raw"/(parent+".json"))["choices"][0]["message"].get("content")
                        if fragment:
                            ctx.append({"role":"assistant","content":fragment})
                        neutral=("The previous response reached its generation limit. Return the complete revised ESM module." if mode=="interruption" else "Review the submitted module against the original contract and return the complete revised ESM module. Preserve working behavior.")
                        ctx.append({"role":"user","content":neutral})
                        assert digest(ctx)==next(x["context"] for x in read(run/"manifest.json") if x["id"]==key)
                        kind="neutral-"+mode
                    assert hashlib.sha256(file.read_bytes()).hexdigest()==r["sha256"]
                    answer=read(file)["choices"][0]
                    assert answer["finish_reason"]=="stop"
                    target=answer["message"]["content"]
                    if coll==initial:
                        assert target==item["messages"][-1]["content"]
                    shutil.copy(file,work/"raw"/(key+".json"))
                    prompts[key]=dict(source=base,repo=r["repo"],task=f"{group}/{task}",kind=kind,
                                      context=ctx,target=target,sha256=r["sha256"])
            subprocess.run(["node","grade.cjs","score"],cwd=work,check=True,stdout=subprocess.DEVNULL)
            for grade in read(work/"grades.json"):
                row=prompts[Path(grade["file"]).stem]
                task=int(row["task"].split("/")[1])
                failed=[t[0] for t,passed in zip(contracts[task]["tests"],grade["tests"],strict=True) if not passed]
                results.append(dict(source=row["source"],kind=row["kind"],sha256=row["sha256"],failed=failed))
                if grade["pass"]:
                    rows.append(row)
    dest=lab/"generation-one"
    dest.mkdir(exist_ok=True)
    (dest/"qualified.json").write_text(json.dumps(rows))
    (HERE/"qualification.json").write_text(json.dumps(results,indent=2)+"\n")
    return rows


if __name__=="__main__":
    main(Path(sys.argv[1]))
