"""Score bundled simple-statistics snapshots locally, with no provider account."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from bundle import in_bundle,read_json,sha256

HERE=Path(__file__).resolve().parent
EXPECTED_NODE="v22.24.0"
TAG="CELL_LOCAL_SCORE "
SHORT_ENV=("PATH","SYSTEMROOT","WINDIR","TMP","TEMP","LANG","LC_ALL")


def unpack(root,entry,dest):
    path=in_bundle(root,entry["path"])
    if sha256(path)!=entry["sha256"]:
        raise ValueError("Source snapshot hash mismatch")
    with ZipFile(path) as zipped:
        for name in zipped.namelist():
            in_bundle(dest,name)
        zipped.extractall(dest)


def call(work,files,node,docker):
    env={k:os.environ[k] for k in SHORT_ENV if k in os.environ}
    if docker:
        # The host invokes each candidate in a read-only container without network or project credentials.
        command=["docker","run","--rm","--network","none","--read-only","--cap-drop","ALL",
                 "--pids-limit","64","--memory","1024m","--cpus","1",
                 "--mount",f"type=bind,source={work},target=/suite,readonly","-w","/suite",
                 "node:22.24.0-bookworm","node","--permission","--allow-fs-read=/suite",
                 ".cell-test.cjs"]
    else:
        command=[node,"--permission",f"--allow-fs-read={work}",".cell-test.cjs"]
    records=[]
    for file in files:
        name="cell-local-"+uuid4().hex if docker else None
        run=[*command[:2],"--name",name,*command[2:]] if docker else command
        try:
            result=subprocess.run([*run,file],cwd=work,env=env,encoding="utf8",
                                  errors="replace",capture_output=True,timeout=90)
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            if name:
                subprocess.run(["docker","rm","-f",name],env=env,capture_output=True,timeout=10)
            raise
        matches=[line[len(TAG):] for line in result.stdout.splitlines() if line.startswith(TAG)]
        if len(matches)!=1 or result.returncode:
            return None
        record=json.loads(matches[0])
        records.append(record)
    return [sum(r[k] for r in records) for k in ("tests","passed","failed","assertions")]+[
            [v for r in records for v in r["outcomes"]]]


def grade(root,rows,attempts,node="node",docker=False,compatible_node=False):
    root=Path(root).resolve()
    if not docker:
        version=subprocess.check_output([node,"--version"],text=True).strip()
        if version!=EXPECTED_NODE and not compatible_node:
            raise ValueError(f"Expected Node {EXPECTED_NODE}, found {version}")
    index=read_json(root/"dataset/evaluation/source_snapshots.json")
    def one(row):
        commit=row["id"]
        assert row["repo"]=="simple-statistics/simple-statistics"
        with tempfile.TemporaryDirectory(prefix="cell-statistics-") as tmp:
            work=Path(tmp).resolve()
            unpack(root,index[commit],work)
            runner=work/".cell-test.cjs"
            runner.write_bytes((HERE/"local_test_runner.cjs").read_bytes())
            source=in_bundle(work,row["file"])
            original=source.read_bytes().decode("utf8").replace("\r\n","\n").splitlines(keepends=True)
            i,j=row["start"],row["end"]
            if "".join(original[i:j])!=row["answer"].replace("\r\n","\n"):
                raise ValueError(f"Patch range does not match pinned source: {commit}")
            refs=[("reference",row["answer"]),("previous",row["previous"])]
            candidates=[(r["variant"],r["source"] if r["stopped"] and r["source"].strip() else "/* incomplete */ !")
                        for r in attempts if r["id"]==commit]
            out={}
            files=[name for name in row["tests"] if name.endswith(".js")]
            if not files:
                raise ValueError(f"No executable tests for {commit}")
            for variant,body in refs+candidates:
                if not re.fullmatch(r"[A-Za-z0-9_-]+",variant):
                    raise ValueError("Unexpected variant identifier")
                source.write_bytes(("".join(original[:i])+body+"".join(original[j:])).encode("utf8"))
                try:
                    out[commit+"_"+variant]=call(work,files,node,docker)
                except subprocess.TimeoutExpired:
                    out[commit+"_"+variant]=None
            return out
    workers=2 if docker else 4
    results={}
    with ThreadPoolExecutor(workers) as pool:
        for r in pool.map(one,rows):
            results.update(r)
    return results
