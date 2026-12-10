"""File and test tools in the public checkout. The evaluation materials stay on the controller."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path.cwd().resolve()
PYTHON = str(ROOT.parent/"env"/"bin"/"python")


def path_for(name):
    path = (ROOT/name).resolve()
    if not path.is_relative_to(ROOT) or ".git" in path.parts:
        raise ValueError("Use a path inside the checkout")
    return path


def command(args, timeout=35):
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return {"exit":p.returncode,"output":p.stdout.decode("utf8","replace")[-6500:]}
    except subprocess.TimeoutExpired:
        return {"error":"Command timed out"}


def execute(a):
    op = a["op"]
    if op == "files":
        rows = subprocess.check_output(["git","ls-files","--cached","--others","--exclude-standard"]).decode().splitlines()
        return [r for r in rows if a.get("match","").lower() in r.lower()][:150]
    if op == "find":
        return command(["git","grep","-n","-F","-e",a["text"],"--",a.get("glob","*.py")])
    if op == "read":
        lines = path_for(a["path"]).read_text(encoding="utf8").splitlines()
        start = max(1,int(a.get("start",1)))
        return "\n".join(f"{i+1}: {lines[i]}" for i in range(start-1,min(len(lines),start+min(199,int(a.get("lines",80)))-1)))[:12000]
    if op in ("replace","write"):
        p = path_for(a["path"])
        if op == "replace":
            content=p.read_text(encoding="utf8")
            if not a["old"] or content.count(a["old"]) != 1:
                raise ValueError("Expected one exact occurrence")
            content=content.replace(a["old"],a["new"],1)
        else:
            content=a["text"]
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(content,encoding="utf8")
        return "written"
    if op == "pytest":
        args=[PYTHON,"-m","pytest","-c","/dev/null","-q","--disable-warnings"]
        if a.get("k"): args += ["-k",a["k"]]
        for name in a["paths"]:
            bare,*selector=name.split("::",1)
            args.append(str(path_for(bare))+("::"+selector[0] if selector else ""))
        return command(args)
    if op == "diff": return command(["git","diff","HEAD"])
    raise ValueError("Unknown operation")


if __name__ == "__main__":
    actions=json.loads(Path(sys.argv[1]).read_text())
    results=[]
    for action in actions[:6]:
        try: results.append(execute(action))
        except Exception as e: results.append({"error":str(e)[:500]})
    print(json.dumps(results,ensure_ascii=True))
