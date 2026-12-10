"""Apply the non-disclosed input grid to both revisions and the source patch."""
import json
from pathlib import Path
import shutil
import subprocess
import sys


def grade(root, out):
    work=root/"grid-grades"
    raw=work/"raw"
    raw.mkdir(parents=True,exist_ok=True)
    for name in ("sources.json","grade.cjs"):
        shutil.copy(root/name,work/name)
    specs=json.loads((root/"contracts.json").read_text())
    specs[0]["tests"].append(json.loads(Path(__file__).with_name("unseen-windows.json").read_text()))
    (work/"contracts.json").write_text(json.dumps(specs))
    current=root/"replay-interruption"/"raw"/"0-1-budget-1.json"
    shutil.copy(current,raw/"0-parent.json")
    for tag in ("recovered-partial","witness"):
        for f in (root/("replay-"+tag)/"raw").glob("*.json"):
            shutil.copy(f,raw/(f.stem+"-"+tag+".json"))
    for stage in ("validate","score"):
        subprocess.run(["node","grade.cjs",stage],cwd=work,stdout=subprocess.DEVNULL,check=True)
    report=json.loads((work/"grades.json").read_text())
    assert len(report)==9 and all(len(row["tests"])==7 for row in report)
    out.write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    grade(*map(Path,sys.argv[1:]))
