"""Create matched patch-review items whose labels are independently executable."""
import argparse
import json
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
MUTATIONS=[
    [("const total = i2 - i1 + 1;", "const total = 1 + (i2 - i1);","const total = i2 - i1;"),
     ("const rest = total - offset;", "const rest = total + (-offset);","const rest = total;"),
     ("(i2 - (offset + i)) / -inc","(i2 - offset - i) / -inc","(i2 - i) / -inc"),
     ("offset === 0 && limit > 0","limit > 0 && offset === 0","limit > 0 || offset === 0")],
    [("rank < left || rank > right","left > rank || right < rank","left >= rank || right < rank"),
     ("quickselect(arr, rank, lo, right, compare);","quickselect(arr, rank, lo, right, (x,y) => compare(x,y));","quickselect(arr, rank, lo, right);"),
     ("for (const rank of requested) result.push(selected.get(rank));",
      "for (const k of requested) result.push(selected.get(k));",
      "for (const k of unique) result.push(selected.get(k));"),
     (".sort((a, b) => a - b);",".sort((x, y) => x - y);",".sort();")]
]
SMOKE=[
    [["short-page","const p=m.tickPage(0,4,4,{limit:2});return p.values",[0,1]],
     ["reverse-fraction","const p=m.tickPage(1,0,4,{offset:1,limit:2});return p.values",[.8,.6]]],
    [["single","const a=[5,3,8];return m.quickselectMany(a,[1])",[5]],
     ["cut","const a=[9,2,1,6];return m.quickselectMany(a,[1],1,2)",[1]]]
]


def main(lab):
    work=lab/"review"
    (work/"raw").mkdir(parents=True,exist_ok=True)
    sources=json.loads((lab/"sources.json").read_text())
    contracts=json.loads((lab/"contracts.json").read_text())
    (work/"sources.json").write_bytes((lab/"sources.json").read_bytes())
    ext=json.loads((lab/"followup-tests.json").read_text())
    for i,spec in enumerate(contracts):
        spec["tests"] += ext[i]+SMOKE[i]
    (work/"contracts.json").write_text(json.dumps(contracts))
    samples=[]
    for i,edits in enumerate(MUTATIONS):
        source=json.loads((lab/"raw"/f"{i}-1.json").read_text())["choices"][0]["message"]["content"]
        source=re.sub(r"^\s*`{3}(?:js|javascript)?\s*\n|\n`{3}\s*$","",source)
        for n,(anchor,clean,bug) in enumerate(edits):
            assert source.count(anchor)==1,anchor
            for state,new in enumerate((clean,bug)):
                code=source.replace(anchor,new)
                ident=f"{i}-{n}-{state}.json"
                (work/"raw"/ident).write_text(json.dumps({"choices":[{"message":{"content":code}}],"usage":{"cost":0}}))
                # The proposed text contains product code only. Labels remain in the verifier.
                text=re.sub(r"/\*.*?\*/|//[^\n]*","",code,flags=re.S)
                text="\n".join(x.rstrip() for x in text.splitlines() if x.strip())
                samples.append(dict(id=ident,repo=sources[i]["repo"],issue=contracts[i]["issue"],code=text,
                                    checks=[s[0] for s in SMOKE[i]]))
    subprocess.run(["node",str(lab/"grade.cjs"),"score"],cwd=work,check=True,capture_output=True)
    grades={r["file"]:r for r in json.loads((work/"grades.json").read_text())}
    for r in samples:
        tests=grades[r["id"]]["tests"]
        # Only the two public probes are supplied; remaining checks determine the label.
        r["bits"]=list(map(int,tests[-2:]))
        r["yes"]=all(tests[:-2])
        assert r["yes"]==r["id"].endswith("-0.json"),r["id"]
    (HERE/"transfer.json").write_text(json.dumps(samples,indent=2)+"\n",encoding="utf8")
    print(len(samples),"verified review cases")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("lab",type=Path)
    main(p.parse_args().lab.resolve())
