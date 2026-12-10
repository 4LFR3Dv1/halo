"""Stage the pinned public model using CPU before allocating a GPU."""
from pathlib import Path
import modal

REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
app = modal.App("cell-halo-checkpoint")
volume = modal.Volume.from_name("cell-halo-qwen4-dev01", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub==1.19.0")

@app.function(image=image, volumes={"/vol": volume}, cpu=4, memory=12288, timeout=3600)
def stage():
    from huggingface_hub import snapshot_download
    import json
    folder = Path("/vol/model") / REVISION
    snapshot_download(repo_id="Qwen/Qwen4-35B-A3B", revision=REVISION, local_dir=folder,
                      allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"],max_workers=4)
    index=json.loads((folder/"model.safetensors.index.json").read_text())
    for name in set(index["weight_map"].values()):
        assert (folder/name).stat().st_size>0
    volume.commit()
    print("Checkpoint ready",REVISION,sum(p.stat().st_size for p in folder.glob("*.safetensors")))

@app.local_entrypoint()
def main():
    stage.remote()
