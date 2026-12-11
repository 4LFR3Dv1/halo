"""Launch the single-sandbox CG-01 qualification on Daytona."""
import argparse
from contextlib import suppress
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import time
import uuid
from zipfile import ZIP_DEFLATED, ZipFile

HERE=Path(__file__).resolve().parent

IMAGE="public.ecr.aws/whitecircle/halo:hopper-1.3.1"
TTL=18
PRICE=4.29
ROOT="/tmp/cell-cg01"
STAGE='''from pathlib import Path
import json,os,time
from huggingface_hub import hf_hub_download,snapshot_download
from bundle import read_json,sha256

root=Path("/tmp/cell-cg01")
token_file=root/"private-token"
if token_file.exists():
    token=token_file.read_text().strip()
    token_file.unlink()
else:
    token=os.environ.pop("HF_TOKEN")
lineage=read_json(root/"lineage.json")
required=set()
selection=json.loads(os.environ["CELL_STAGE_PROFILES"]) if "CELL_STAGE_PROFILES" in os.environ else None
if selection is not None and not set(selection)<=set(lineage["models"]):
    raise ValueError("Unknown model in staged profile selection")
for model in lineage["models"]:
    if selection is not None and model not in selection:
        continue
    m=read_json(root/"models"/model/"manifest.json")
    status=selection[model] if selection is not None else (
        "post-grpo" if "post-grpo" in m["profiles"] else m["default_profile"]
    )
    required.update(m["profiles"][status]["active_artifacts"])
start=time.monotonic()
for key in sorted(required):
    a=lineage["artifacts"][key]
    path=Path(hf_hub_download(a["repo"],a["path"],repo_type="dataset",revision=a["revision"],token=token)).resolve(strict=True)
    if sha256(path)!=a["sha256"]:
        raise ValueError(f"Digest mismatch for {key}")
    dst=root/a["file"]
    dst.parent.mkdir(parents=True,exist_ok=True)
    os.link(path,dst)
    print("WEIGHT",key,dst.stat().st_size,flush=True)
token=None
base=lineage["base"]
cached=os.environ.get("CELL_BASE_VOLUME")
if cached:
    model=Path(cached)/base["revision"]
    index=read_json(model/"model.safetensors.index.json")
    for shard in set(index["weight_map"].values()):
        if not (model/shard).is_file():
            raise FileNotFoundError(model/shard)
    key="models--"+base["repo"].replace("/","--")
    dst=Path(os.environ["HF_HOME"])/"hub"/key/"snapshots"/base["revision"]
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.symlink_to(model,target_is_directory=True)
    print("BASE_VOLUME",base["repo"],base["revision"],flush=True)
else:
    print("BASE_DOWNLOAD",base["repo"],base["revision"],flush=True)
    snapshot_download(base["repo"],revision=base["revision"],token=False,max_workers=8,
                      allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"])
(root/"downloads.json").write_text(json.dumps({"seconds":round(time.monotonic()-start,3),"cached_base":bool(cached)}))
print("DOWNLOAD_COMPLETE",round(time.monotonic()-start,3),flush=True)
'''
SCRIPT=r'''set -euo pipefail
cd /tmp/cell-cg01
python -m zipfile -e bundle.zip .
export HF_HOME=/tmp/cell-cg01/hf
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PYTHONPATH=/tmp/cell-cg01/runtime:/tmp/cell-cg01/halo
mkdir -p halo
if [ -n "${CELL_HALO_SOURCE:-}" ]; then
    export PYTHONPATH="/tmp/cell-cg01/runtime:$CELL_HALO_SOURCE"
else
    curl -fsSL --retry 2 https://codeload.github.com/whitecircle/halo/tar.gz/f46dfdbb0bd1217101ed308fd449485d0602d01e | tar -xz -C halo --strip-components=1
fi
python -u stage.py
unset HF_TOKEN
exec python -u h100_probe.py /tmp/cell-cg01 /tmp/cell-cg01/result.json
'''


def archive(bundle, *, extra_files=None, run_script=SCRIPT):
    packed=io.BytesIO()
    with ZipFile(packed,"w",ZIP_DEFLATED) as z:
        z.write(bundle/"lineage.json","lineage.json")
        for manifest in (bundle/"models").glob("*/manifest.json"):
            z.write(manifest,manifest.relative_to(bundle).as_posix())
        for file in (bundle/"runtime").glob("*.py"):
            name=file.relative_to(bundle).as_posix()
            if extra_files is None or name not in extra_files:
                z.write(file,name)
        z.write(HERE/"h100_probe.py","h100_probe.py")
        z.writestr("stage.py",STAGE)
        z.writestr("run.sh",run_script)
        for name,content in (extra_files or {}).items():
            z.writestr(name,content)
    return packed.getvalue()


def store(run,state):
    (run/"daytona-receipt.json").write_text(json.dumps(state,indent=2)+"\n",encoding="utf8")


def run_probe(bundle,run,from_snapshot=False):
    from daytona import DaytonaNotFoundError
    from daytona.v0 import CreateSandboxFromImageParams, GpuType, Resources, SessionExecuteRequest

    sys.path.insert(0,str(HERE.parent))
    from daytona_judge import client

    api=client()
    token=os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is needed only to read the existing private delta artifacts")
    payload=archive(bundle)
    run.mkdir(parents=True,exist_ok=False)
    label="cell-cg01-"+uuid.uuid4().hex[:9]
    kwargs=dict(name=label,public=False,ttl_minutes=TTL,auto_stop_interval=0,auto_delete_interval=0,
                labels={"experiment":"cell-cg01-h100","purpose":"qualification"},queue_timeout=90)
    print("Creating",label,"H100 through the frozen Halo image",flush=True)
    state=dict(stage="CG-01",name=label,started=datetime.now(timezone.utc).isoformat(),
               ttl_minutes=TTL,price_reference_usd_per_gpu_hour=PRICE,image=IMAGE)
    store(run,state)
    sandbox=None
    try:
        if from_snapshot:
            from daytona.v0 import CreateSandboxFromSnapshotParams
            params=CreateSandboxFromSnapshotParams(snapshot="cell-cg01-h100-halo131",**kwargs)
        else:
            params=CreateSandboxFromImageParams(image=IMAGE,resources=Resources(cpu=16,memory=100,disk=400,gpu=1,gpu_type=GpuType.H100),**kwargs)
        sandbox=api.create(params,timeout=240)
        started=time.monotonic()
        state.update(sandbox=sandbox.id,allocated=datetime.now(timezone.utc).isoformat())
        store(run,state)
        gpu=sandbox.process.exec("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -BG /tmp | tail -n1",timeout=25)
        if gpu.exit_code or "H100" not in gpu.result:
            raise RuntimeError("Provisioned sandbox did not return an H100")
        state["gpu"]=gpu.result.strip()
        print(state["gpu"],flush=True)
        state["gpu_estimate_scope"]="Estimated from active wall time and public on-demand GPU rate; storage and compute surcharges separate"
        store(run,state)
        setup=sandbox.process.exec(f"umask 077; mkdir -p {ROOT}",timeout=20)
        if setup.exit_code:
            raise RuntimeError("Sandbox did not create the private probe folder")
        sandbox.fs.upload_file(payload,ROOT+"/bundle.zip")
        sandbox.fs.upload_file(token.encode(),ROOT+"/private-token")
        ensure=sandbox.process.exec(f"chmod 600 {ROOT}/private-token; cd {ROOT}; python -m zipfile -e bundle.zip .",timeout=20)
        if ensure.exit_code:
            raise RuntimeError("Unable to stage the probe shell")
        sandbox.process.create_session("cell-cg01")
        task=sandbox.process.execute_session_command("cell-cg01",SessionExecuteRequest(
              command=f"timeout --kill-after=30s 15m bash {ROOT}/run.sh >{ROOT}/probe.log 2>&1",run_async=True))
        while time.monotonic()-started<16*60:
            info=sandbox.process.get_session_command("cell-cg01",task.cmd_id)
            if info.exit_code is not None:
                state["exit_code"]=info.exit_code
                break
            time.sleep(20)
            info=sandbox.process.exec(f"tail -n 3 {ROOT}/probe.log",timeout=15)
            print(info.result.strip(),flush=True)
        for name in ("result.json","downloads.json","probe.log"):
            with suppress(Exception):
                data=sandbox.fs.download_file(ROOT+"/"+name)
                if isinstance(data,bytes):
                    (run/name).write_bytes(data)
        seconds=time.monotonic()-started
        state["active_wall_seconds"]=round(seconds,2)
        state["gpu_estimate_usd"]=round(seconds*PRICE/3600,4)
        state["complete"]=(run/"result.json").is_file() and state.get("exit_code")==0
    except Exception as error:
        state["error"]=f"{type(error).__name__}: {error}"
        raise
    finally:
        try:
            if sandbox is None:
                with suppress(DaytonaNotFoundError):
                    sandbox=api.get(label)
            if sandbox is not None:
                sandbox.delete()
                with suppress(DaytonaNotFoundError):
                    api.get(label)
                    raise RuntimeError("Sandbox still visible after deletion")
                state["sandbox_deleted"]=True
        except Exception as error:
            state["cleanup_error"]=f"{type(error).__name__}: {error}"
        store(run,state)
    print(json.dumps(state),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("bundle",type=Path)
    a.add_argument("run_dir",type=Path)
    a.add_argument("--snapshot",action="store_true",help="Use the prebuilt Halo 1.3.1 H100 snapshot")
    cfg=a.parse_args()
    run_probe(cfg.bundle,cfg.run_dir,cfg.snapshot)
