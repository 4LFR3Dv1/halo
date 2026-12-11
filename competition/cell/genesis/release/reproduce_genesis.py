"""Restore or evaluate the Halo GRPO Cell against its pinned Qwen4 ancestor."""
import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from bundle import read_json,sha256,tensors
from evaluate import native_generate,write
from halo_grpo_panel import JUDGE,grade
from policy import HALO_LOW_GENERATION,HALO_LOW_SEEDS,NATIVE_BASE,checkpoint,digest

CELL="Cell-Genesis-35B-Hereditary"
PROFILE="halo-grpo"
HERE=Path(__file__).resolve().parent


def load_assets(repo,revision,kind,paths,output):
    return Path(snapshot_download(repo,revision=revision,repo_type=kind,token=False,
                                  allow_patterns=paths,local_dir=output))


def run_local_judge(panel, matrix):
    if sha256(panel/"fixtures.zip")!=read_json(panel/"panel.json")["fixture_sha256"]:
        raise ValueError("The frozen judge fixture changed")
    paths=subprocess.check_output(["node","-p","require.resolve('tape')"],text=True).strip()
    modules=Path(paths).resolve().parent.parent
    with TemporaryDirectory(prefix="cell-judge-") as directory:
        root=Path(directory)
        shutil.copyfile(panel/"fixtures.zip",root/"fixtures.zip")
        write(root/"matrix.json",matrix)
        (root/"judge.py").write_text(JUDGE.replace('pathlib.Path("/tmp/cell-panel")','pathlib.Path(__file__).parent')
            .replace('"--allow-fs-read=" + str(root),','"--allow-fs-read=" + str(root), "--allow-fs-read=" + os.environ["CELL_TAPE_MODULES"],')
            .replace('str(root/"node_modules")','os.environ["CELL_TAPE_MODULES"]'),encoding="utf8")
        env={**os.environ,"CELL_TAPE_MODULES":str(modules)}
        outcome=subprocess.check_output([sys.executable,str(root/"judge.py")],env=env,text=True)
    scores={}
    for line in outcome.splitlines():
        if line.startswith("CELL_SCORE "):
            _,key,value=line.split(" ",2)
            if key in scores:
                raise ValueError(f"Duplicate executable result {key}")
            scores[key]=json.loads(value)
    return dict(backend="local-node",scores=scores)


def verify(model):
    lineage=read_json(model/"lineage.json")
    for a in lineage["artifacts"].values():
        path=model/a["file"]
        if path.stat().st_size!=a["bytes"] or sha256(path)!=a["sha256"]:
            raise ValueError(f"Artifact digest differs for {path.name}")
        tensors(path)
    return checkpoint(model,CELL,PROFILE)[1]


def run(model, panel, output):
    import torch
    from cell_genesis import load

    identity=verify(model)
    tasks=read_json(panel/"panel.json")["tasks"]
    records=[]
    for name,profile in ((NATIVE_BASE,"base"),(CELL,PROFILE)):
        config=load(model,name,profile)
        for seed in HALO_LOW_SEEDS:
            for case in tasks:
                value, _, info=native_generate(config,case["prompt"],3072,seed+int(case["id"][:6],16),
                                               generation=HALO_LOW_GENERATION)
                records.append(dict(id=case["id"],model=name,root_seed=seed,raw_response=value,
                                    stopped=info["finish"]=="stop"))
        del config
        gc.collect()
        torch.cuda.empty_cache()
    write(output/"generations.json",records)
    grade(panel,output/"generations.json",output/"scores.json",judge_fn=run_local_judge)
    print("Verified Cell checkpoint",identity)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","verify","replay"))
    p.add_argument("--model",type=Path)
    p.add_argument("--panel",type=Path)
    p.add_argument("--archive",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    lock=read_json(HERE/"submission-artifacts.json")
    if args.action=="replay":
        if args.archive is None:
            p.error("Provide the archived responses")
        panel=args.panel or load_assets(lock["data"]["repo"],lock["data"]["revision"],"dataset",
                                        ["evaluation/**"],args.out/"dataset")/"evaluation"
        grade(panel,args.archive,args.out/"scores.json",judge_fn=run_local_judge)
        return
    model=args.model or load_assets(lock["model"]["repo"],lock["model"]["revision"],"model",
                                    ["lineage.json","models/**","weights/**"],args.out/"model")
    if args.action=="verify":
        print(verify(model))
    else:
        panel=args.panel or load_assets(lock["data"]["repo"],lock["data"]["revision"],"dataset",
                                        ["evaluation/**"],args.out/"dataset")/"evaluation"
        run(model,panel,args.out)


if __name__=="__main__":
    main()
