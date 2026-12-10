"""Modal execution for the private counterexample pilot, on the pinned public Halo source."""
from pathlib import Path
import os
import subprocess
import sys
import modal

HERE = Path(__file__).resolve().parent
BASE = "f46dfdbb0bd1217101ed308fd449485d0602d01e"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
app = modal.App("cell-halo-counterexample-v1")
volume = modal.Volume.from_name("cell-halo-qwen4-dev01")
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
         .entrypoint([])
         .run_commands("curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/"+BASE+
                       " -o /tmp/cell-halo.tgz && tar -xzf /tmp/cell-halo.tgz -C /workspace --strip-components=1 && rm /tmp/cell-halo.tgz")
         .env({"PYTHONPATH":"/workspace","HF_HUB_OFFLINE":"1","TOKENIZERS_PARALLELISM":"false","WANDB_DISABLED":"true"})
         .add_local_dir(HERE/"frozen",remote_path="/cell/frozen")
         .add_local_file(HERE/"worker.py",remote_path="/cell/worker.py"))

@app.function(image=image,timeout=300)
def inspect_runtime():
    import halo,torch,transformers
    print(halo.__file__,torch.__version__,transformers.__version__,sys.executable,flush=True)

@app.function(image=image,gpu="H200",cpu=8,memory=196608,volumes={"/vol":volume},timeout=10800,retries=0)
def pipeline():
    import json, hashlib
    tag=json.loads(Path("/cell/frozen/protocol.json").read_text())['run_id']
    out=Path('/vol')/tag
    out.mkdir(exist_ok=True)
    model=Path('/vol/model')/REV
    if not (model/'model.safetensors.index.json').is_file():raise FileNotFoundError(model)
    env=dict(os.environ,CELL_MODEL=str(model),CELL_OUTPUT=str(out),PYTHONUNBUFFERED='1')
    for stage in ('base','train','active','removed'):
        try:
            subprocess.run([sys.executable,'/cell/worker.py',stage],env=env,cwd='/workspace',check=True)
        finally:
            volume.commit()
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.jsonl')}

@app.local_entrypoint()
def main(check:bool=False):
    if check:inspect_runtime.remote()
    else:print(pipeline.remote())
