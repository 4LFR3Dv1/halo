"""Mine bounded, revision-pinned maintenance changes with accompanying tests."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REPOS=("ramda/ramda","d3/d3-geo","d3/d3-shape","d3/d3-scale","d3/d3-selection","d3/d3-interpolate",
       "gka/chroma.js","simple-statistics/simple-statistics","mljs/matrix","d3/d3-hierarchy",
       "date-fns/date-fns","vega/vega-lite")
EXT=(".js",".ts",".mjs",".cjs")
TEST=re.compile(r"(?:^|/)(?:tests?|__tests__|spec)(?:/|\.)|(?:\.test|\.spec|-test)\.",re.I)
SRC=re.compile(r"^(?:src|source|lib)/")
EXCLUDE=re.compile(r"security|vulnerab|exploit|inject|pollution|denial.of.service|\bcve\b|xss|redos|sandbox.escape",re.I)


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args],encoding="utf8",errors="replace")


def collect_repo(lab,repo,pin):
    dest=lab/"maintenance-history"/repo.replace("/","--")
    if not dest.exists():
        subprocess.run(["git","clone","--quiet","--no-checkout","--depth=512","https://github.com/"+repo+".git",str(dest)],check=True)
    if pin and subprocess.run(["git","-C",str(dest),"cat-file","-e",pin+"^{commit}"],capture_output=True).returncode:
        subprocess.run(["git","-C",str(dest),"fetch","--quiet","--depth=512","origin",pin],check=True)
    rev=pin or git(dest,"rev-parse","HEAD").strip()
    records=git(dest,"log","--first-parent","-n","480","--format=%x1e%H%x1f%P%x1f%s","--name-only",rev)
    rows=[]
    for record in records.split("\x1e"):
        if not record.strip():
            continue
        header,*names=record.strip().splitlines()
        sha,parents,title=header.split("\x1f",2)
        if len(parents.split())!=1 or EXCLUDE.search(title+" "+" ".join(names)):
            continue
        tests=[f for f in names if f.endswith(EXT) and TEST.search(f)]
        src=[f for f in names if f.endswith(EXT) and SRC.search(f) and f not in tests]
        if not 1<=len(src)<=5 or not 1<=len(tests)<=4:
            continue
        if any(not re.fullmatch(r"[a-zA-Z0-9_/.@-]+",p) for p in src+tests):
            continue
        delta=git(dest,"diff","--no-ext-diff",parents,sha,"--",*src)
        if not delta or len(delta)>14000 or EXCLUDE.search(delta):
            continue
        testdiff=git(dest,"diff",parents,sha,"--",*tests)
        if len(testdiff)>20000 or not any(l.startswith("+") and re.search(r"assert|expect|\bit\(|\btest\(",l)
                                           for l in testdiff.splitlines()):
            continue
        added=[l[1:].strip() for l in delta.splitlines() if l.startswith("+") and not l.startswith("+++")]
        if not any(re.search(r"\w",l) for l in added):
            continue
        normalized="\n".join(l for l in delta.splitlines() if l[:1] in ("+","-") and not l.startswith(("+++","---")))
        rows.append(dict(repo=repo,parent=parents,commit=sha,title=title,source=src,tests=tests,
                         patch_sha256=hashlib.sha256(delta.encode()).hexdigest(),
                         content_sha256=hashlib.sha256(normalized.encode()).hexdigest()))
    return repo,rev,rows


def main(lab):
    root=lab/"maintenance-history"
    root.mkdir(exist_ok=True)
    pins_file=HERE/"pool-receipt.json"
    pins=json.loads(pins_file.read_text())["revisions"] if pins_file.exists() else {}
    with ThreadPoolExecutor(4) as pool:
        groups=list(pool.map(lambda r:collect_repo(lab,r,pins.get(r)),REPOS))
    seen=set()
    rows=[]
    counts={}
    for repo,rev,items in groups:
        counts[repo]=0
        for row in items:
            if row["content_sha256"] in seen:
                continue
            seen.add(row["content_sha256"])
            rows.append(row)
            counts[repo]+=1
    raw=json.dumps(rows,ensure_ascii=True,indent=2).encode()
    (root/"tasks.json").write_bytes(raw)
    receipt=dict(revisions={r:v for r,v,_ in groups},counts=counts,total=len(rows),sha256=hashlib.sha256(raw).hexdigest(),
                 status="candidates with co-changed tests; require red/green execution and autonomous ceiling qualification")
    pins_file.write_text(json.dumps(receipt,indent=2)+"\n")
    print(counts,"total",len(rows))


if __name__=="__main__":
    main(Path(sys.argv[1]))
