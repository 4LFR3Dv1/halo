"""Submit and run the two bounded architecture probes on one private H200."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
from huggingface_hub import HfApi, get_token, snapshot_download

HERE = Path(__file__).resolve().parent
STRUCT = HERE.parent / "structural"
if STRUCT.is_dir():
    sys.path.append(str(STRUCT))
from job import DATA, MODEL, REV, HALO


def submit(stage):
    api = HfApi()
    assert api.dataset_info(DATA).private
    files = {HERE: ["expert.py", "free.py", "experiment_job.py", "capture-sources.json", "PROTOCOL.md"],
             STRUCT: ["job.py", "run_probe.py", "interface.py", "transfer.json", "receipt.json"]}
    with tempfile.TemporaryDirectory() as folder:
        for base, names in files.items():
            for name in names:
                shutil.copy(base / name, folder)
        rev = api.upload_folder(repo_type="dataset", repo_id=DATA, folder_path=folder,
                                path_in_repo="parallel-input").oid
    command = """set -eu
mkdir -p /cell/out
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/$CELL_HALO -o /tmp/halo.tar.gz
tar -xzf /tmp/halo.tar.gz -C /workspace --strip-components=1
python -c "from huggingface_hub import snapshot_download;import os;snapshot_download(os.environ['CELL_DATA'],repo_type='dataset',revision=os.environ['CELL_INPUT'],local_dir='/cell',allow_patterns=['parallel-input/*'])"
export PYTHONPATH=/workspace
exec python -u /cell/parallel-input/experiment_job.py remote"""
    job = api.run_job(image="public.ecr.aws/whitecircle/halo:hopper-1.3.1",
                      command=["bash","-lc",command], flavor="h200", timeout="45m", scheduling_timeout="20m",
                      secrets={"HF_TOKEN":get_token()}, attempts=1, name="cell-parallel-probes",
                      env={"CELL_INPUT":rev,"CELL_HALO":HALO,"CELL_DATA":DATA,"STAGE":stage,
                           "CELL_MODEL":"/tmp/cell-model","CELL_OUTPUT":"/cell/out"})
    print(json.dumps({"job":job.id,"input":rev,"stage":stage}),flush=True)


def remote():
    import torch
    from run_probe import resolve_build_config, apply_family_patches, auto_load_model, finalize_loaded_model, AutoTokenizer
    path = snapshot_download(MODEL,revision=REV,local_dir=os.environ["CELL_MODEL"],
                             allow_patterns=["*.json","tokenizer-compat/*","*.safetensors"],max_workers=8)
    cfg = resolve_build_config(path,revision=None,trust_remote_code=False)
    attn = apply_family_patches(cfg,"sdpa") or "sdpa"
    model = auto_load_model(path,config=cfg,text_only=True,dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation=attn)
    finalize_loaded_model(model, weights_dir=path)
    model.requires_grad_(False).eval()
    tok = AutoTokenizer.from_pretrained(path,subfolder="tokenizer-compat")
    api = HfApi()
    def save(name,obj):
        local = Path(os.environ["CELL_OUTPUT"]) / name
        local.write_text(json.dumps(obj,ensure_ascii=True))
        api.upload_file(repo_id=DATA,repo_type="dataset",path_or_fileobj=str(local),
                        path_in_repo=f"parallel-results/{os.environ['CELL_INPUT']}/{name}")
    errors = {}
    for stage in ("expert","active","free"):
        if os.environ["STAGE"]!=stage and not (os.environ["STAGE"]=="all" and stage!="active"):
            continue
        try:
            if stage in ("expert","active"):
                from expert import investigate
                save("experts.json",investigate(model,tok,json.loads((HERE/"capture-sources.json").read_text()),stage=="active"))
            else:
                from free import generate
                def checkpoint(rows):
                    if len(rows)%16==0:
                        save("generations.json",rows)
                generate(model,tok,json.loads((HERE/"transfer.json").read_text()),checkpoint)
        except Exception:
            errors[stage] = traceback.format_exc()
            print(errors[stage],flush=True)
    if errors:
        save("errors.json",errors)
        raise RuntimeError(list(errors))


if __name__=="__main__":
    if sys.argv[1]=="remote":
        remote()
    else:
        submit(sys.argv[2] if len(sys.argv)>2 else "all")
