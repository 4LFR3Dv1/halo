"""Run the executable Cell judge on the lab's Daytona account."""
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from daytona import Daytona,DaytonaConfig
from daytona.v0 import CreateSandboxFromImageParams,Image


def client():
    if os.name=="nt" and not os.environ.get("DAYTONA_API_KEY") and os.environ.get("LOCALAPPDATA"):
        store=Path(os.environ["LOCALAPPDATA"])/"Cell"/"daytona-project.dpapi"
        if store.is_file():
            script="""
$ErrorActionPreference = 'Stop'
$TokenPath = Join-Path $env:LOCALAPPDATA 'Cell/daytona-project.dpapi'
$Secret = ConvertTo-SecureString (Get-Content -Raw -LiteralPath $TokenPath).Trim()
[System.Net.NetworkCredential]::new('', $Secret).Password
"""
            temporary=subprocess.check_output(["pwsh","-NoProfile","-NonInteractive","-Command",script],text=True).strip()
            return Daytona(DaytonaConfig(api_key=temporary)).v0
    return Daytona().v0


def run(case_dir,name,jobs,parse):
    daytona=client()
    raw=case_dir/"daytona-judge"/name
    raw.mkdir(parents=True,exist_ok=True)
    collected={}
    receipts=[]
    for number,(script,env,keys) in enumerate(jobs):
        sandbox=daytona.create(CreateSandboxFromImageParams(
            image=Image.base("node:22-bookworm"),env_vars=env,labels={"experiment":"cell-genesis-judge","suite":name},
            ephemeral=True,public=False,auto_stop_interval=5,ttl_minutes=35),timeout=180)
        try:
            sandbox.fs.upload_file(script.encode(),"/tmp/cell-judge.sh")
            result=sandbox.process.exec("bash /tmp/cell-judge.sh",timeout=900)
            log=result.result
            (raw/f"{number}.log").write_text(log,encoding="utf8")
            if result.exit_code:
                raise RuntimeError(f"Daytona judge {sandbox.id} exited with {result.exit_code}; see {raw}")
            collected.update(parse(log.splitlines(),keys))
            receipts.append(dict(sandbox=sandbox.id,backend="daytona",keys=len(keys),
                                 completed=datetime.now(timezone.utc).isoformat(),
                                 stdout_sha256=sha256(log.encode()).hexdigest()))
        finally:
            daytona.delete(sandbox)
    (case_dir/f"{name}-scores.json").write_text(json.dumps(collected,indent=2)+"\n")
    (raw/"receipt.json").write_text(json.dumps(receipts,indent=2)+"\n")
    return receipts


if __name__=="__main__":
    c=client()
    c.list()
    print("Daytona API authenticated")
