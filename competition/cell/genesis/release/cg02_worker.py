"""Generate the first repetition of the independent panel on one GPU."""

import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from huggingface_hub import HfApi
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from bundle import read_json
from cell_genesis import load
from evaluate import extract, native_generate
from policy import DEFAULT_SEED, GENERATION, checkpoint, digest


class Deadline(StoppingCriteria):
    def __init__(self, cutoff):
        self.cutoff = cutoff

    def __call__(self, input_ids, scores, **kwargs):
        return time.monotonic() >= self.cutoff


def main():
    root = Path("/tmp/cell-cg01")
    plan = read_json(root / "cg02-plan.json")
    if plan["policy_sha256"] != digest(GENERATION):
        raise ValueError("Generation policy changed")
    private_token = os.environ.pop("CELL_REPORT_TOKEN")
    api = HfApi(token=private_token)
    if not api.dataset_info(plan["reports"]).private:
        raise RuntimeError("Benchmark trajectories require the private project dataset")
    for name, expected in plan["models"].items():
        cutoff = time.monotonic() + plan["seconds_per_profile"]
        profile, identity = checkpoint(root, name, expected)
        model = load(root, name, profile, offline=True)
        for row in plan["tasks"]:
            if time.monotonic() >= cutoff:
                break
            seed = DEFAULT_SEED + int(row["id"][:6], 16)
            receipt = []
            for retry, cap in enumerate(GENERATION["budgets"]):
                started = time.monotonic()
                raw, thinking, info = native_generate(
                    model, row["prompt"], cap, seed + retry,
                    stopping_criteria=StoppingCriteriaList([Deadline(cutoff)]),
                )
                if info["finish"] == "length" and info["tokens"] < cap:
                    info["finish"] = "wall_budget"
                info["seconds"] = round(time.monotonic() - started, 3)
                receipt.append(info)
                if info["finish"] != "length" or time.monotonic() >= cutoff:
                    break
            complete = info["finish"] != "wall_budget" and (
                info["finish"] != "length" or len(receipt) == len(GENERATION["budgets"])
            )
            stopped = info["finish"] == "stop"
            result = dict(
                id=row["id"], variant=f"{name}-{profile}-0", stopped=stopped, rep=0,
                source=extract(raw) if stopped else "", reasoning=thinking, receipt=receipt,
                generation_complete=complete, model=name, profile=profile, checkpoint=identity,
                policy_sha256=plan["policy_sha256"], root_seed=DEFAULT_SEED, panel="primary",
                prompt_sha256=sha256(row["prompt"].encode()).hexdigest(),
            )
            path = f'{plan["prefix"]}/{name}/{row["id"]}.json'
            commit = api.upload_file(
                path_or_fileobj=json.dumps(result, ensure_ascii=True).encode(),
                path_in_repo=path, repo_id=plan["reports"], repo_type="dataset",
                commit_message=f"Record CG-02 {profile} {row['id'][:8]} repetition 0",
            )
            event = dict(model=name, id=row["id"], complete=complete, finish=info["finish"],
                         tokens=info["tokens"], seconds=info["seconds"], revision=commit.oid, path=path)
            print("CG02_EVENT", json.dumps(event), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
