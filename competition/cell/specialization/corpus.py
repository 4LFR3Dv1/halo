"""Build repo-disjoint, pinned, plain-code continuation windows for scale qualification."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import tarfile
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
SPLITS={
    "train":["ramda/ramda","d3/d3-geo","d3/d3-shape","d3/d3-selection","d3/d3-interpolate","d3/d3-scale",
             "gka/chroma.js","d3/d3-force","d3/d3-hierarchy","d3/d3-transition","d3/d3-ease","d3/d3-time"],
    "router":["d3/d3-quadtree","d3/d3-color","d3/d3-format","d3/d3-zoom"],
    "test":["d3/d3-contour","d3/d3-brush","d3/d3-dsv","d3/d3-random"]}
LIMIT={"train":28,"router":12,"test":16}


def fetch(repo,rev=None):
    if rev is None:
        rev=subprocess.check_output(["gh","api","repos/"+repo+"/commits/HEAD","--jq",".sha"],text=True).strip()
    with urlopen(f"https://codeload.github.com/{repo}/tar.gz/{rev}",timeout=90) as stream:
        data=stream.read()
    windows=[]
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for entry in tar:
            path="/".join(entry.name.split("/")[1:])
            if not entry.isfile() or not path.startswith(("src/","source/")) or not path.endswith(".js") or entry.size>200000:
                continue
            contents=tar.extractfile(entry).read().decode("utf8","replace").splitlines()
            # Remove standalone comments before slicing. Keep public code in original order.
            clean=[];inside=False
            for number,line in enumerate(contents,1):
                line=line.rstrip()
                if inside or line.lstrip().startswith("/*"):
                    inside="*/" not in line;continue
                if not line.strip() or line.lstrip().startswith("//") or len(line)>350:continue
                clean.append((number,line))
            if len(clean)<6:continue
            for i in range(4,len(clean)-1,7):
                pre="\n".join(l for _,l in clean[max(0,i-14):i])[-1100:]
                target="\n".join(l for _,l in clean[i:i+3])[:400]
                if len(pre)<36 or len(target)<18 or not re.search(r"[a-zA-Z]{3}",target):continue
                windows.append({"repo":repo,"rev":rev,"path":path,"line":clean[i][0],"pre":pre,"target":target})
    return repo,rev,windows


def main(lab):
    repos=[r for group in SPLITS.values() for r in group]
    assert len(set(repos))==len(repos)
    seal=HERE/"corpus-receipt.json"
    pinned=json.loads(seal.read_text())["repositories"] if seal.exists() else {}
    with ThreadPoolExecutor(5) as pool:
        downloaded={r:(v,ws) for r,v,ws in pool.map(lambda r:fetch(r,pinned.get(r,{}).get('commit')),repos)}
    result={};manifest={};seen=set()
    for split,repos in SPLITS.items():
        rows=[]
        for repo in repos:
            rev,ws=downloaded[repo];random.Random("cell-scaling-01:"+repo).shuffle(ws)
            chosen=[]
            for row in ws:
                key=re.sub(r"\s+"," ",row["target"]).strip()
                if key in seen:continue
                seen.add(key);chosen.append(row)
                if len(chosen)==LIMIT[split]:break
            assert len(chosen)>0,repo
            rows.extend(chosen);manifest[repo]={"split":split,"commit":rev,"windows":len(chosen)}
        random.Random("cell-scaling-01:"+split).shuffle(rows)
        result[split]=rows
    out=lab/"scaling-code.json";out.write_text(json.dumps(result,ensure_ascii=True),encoding="utf8")
    (HERE/"corpus-receipt.json").write_text(json.dumps({"sha256":hashlib.sha256(out.read_bytes()).hexdigest(),
              "repositories":manifest,"counts":{k:len(v) for k,v in result.items()}},indent=2)+"\n")
    print({k:len(v) for k,v in result.items()})


if __name__=="__main__":main(Path(sys.argv[1]))
