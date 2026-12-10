"""Private H200 inference run for the pinned Cell comparison."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

from huggingface_hub import CommitOperationAdd, HfApi, get_token, snapshot_download

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
HALO = "f46dfdbb0bd1217101ed308fd449485d0602d01e"
REPO = os.getenv("CELL_XHIGH_REPO", "4lFREDv3/cell-xhigh-dev03")
EVAL_HASH = "b7ef0fb7fd3009d6363a141730ccf218d6000f37b0b25b13ad4f857690d1f3b6"
SEEDS = [11, 29, 47]
CALIBRATION = [
    ("clamp", "Return the integer argument clamped to [0, 9].",
     "module.exports = x => Math.min(9, Math.max(0, x));"),
    ("suffix", "Remove exactly one trailing exclamation mark from the input string, if present.",
     "module.exports = s => s.replace(/!+$/, '');"),
]


def split_completion(ids, close, eos, cap):
    stopped = bool(ids) and ids[-1] == eos
    body = ids[:-1] if stopped else ids
    closing = body.index(close) if close in body else None
    return dict(truncated=len(ids) == cap and not stopped, generated_tokens=len(ids),
                closed=closing is not None, reasoning_tokens=len(body) if closing is None else closing,
                final_ids=[] if closing is None else body[closing + 1:])


def decode_completion(tok, ids, close, eos, cap):
    record = split_completion(ids, close, eos, cap)
    final = record.pop("final_ids")
    text = tok.decode(ids[:record["reasoning_tokens"]], skip_special_tokens=False,
                      clean_up_tokenization_spaces=False)
    record.update(answer=tok.decode(final, skip_special_tokens=True), final_tokens=len(final))
    return record, text


def save_attempt(api, phase, records, record, text):
    # A single Hub commit ties the exact text to the metrics and answer for this attempt.
    index_name = {"calibration": "calibration.jsonl", "evaluation": "xhigh.jsonl"}[phase]
    path = f"outputs/reasoning/{phase}/{record['id']}/{record['seed']}-{record['cap']}.txt"
    payload = text.encode("utf-8")
    saved = dict(record, reasoning_path=path, reasoning_sha256=hashlib.sha256(payload).hexdigest())
    index = "".join(json.dumps(row) + "\n" for row in [*records, saved]).encode("utf-8")
    commit = api.create_commit(repo_id=REPO, repo_type="dataset",
                               commit_message=f"Record {phase} {record['id']} seed {record['seed']} cap {record['cap']}",
                               operations=[CommitOperationAdd(path, payload),
                                           CommitOperationAdd("outputs/" + index_name, index)])
    records.append(saved)
    fields = ("id", "seed", "reasoning_tokens", "final_tokens", "generated_tokens", "closed", "truncated", "cap")
    return dict(type="generation", arm="xhigh", phase=phase, **{k: saved[k] for k in fields},
                source=f"https://huggingface.co/datasets/{REPO}/blob/{commit.oid}/{path}",
                reasoning_sha256=saved["reasoning_sha256"])


def remote():
    import torch
    from transformers import AutoTokenizer, set_seed
    from halo.model_loading.model_preparation import auto_load_model, resolve_build_config, apply_family_patches
    from halo.model_loading.finalization import finalize_loaded_model

    api = HfApi()
    if not api.dataset_info(REPO).private:
        raise RuntimeError("Reasoning capture requires a private output dataset")
    src = (HERE / "eval.jsonl").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(src).hexdigest() == EVAL_HASH
    rows = [json.loads(line) for line in src.splitlines()]
    assert len({r["id"] for r in rows}) == len(rows) == 15
    path = snapshot_download(MODEL, revision=REV, local_dir="/tmp/cell-model",
                             allow_patterns=["*.json", "tokenizer-compat/*", "*.safetensors"])
    cfg = resolve_build_config(path, revision=None, trust_remote_code=False)
    attn = apply_family_patches(cfg, "sdpa") or "sdpa"
    model = auto_load_model(path, config=cfg, text_only=True, dtype=torch.bfloat16,
                            device_map={"": "cuda:0"}, attn_implementation=attn)
    finalize_loaded_model(model, weights_dir=path)
    model.eval()
    tok = AutoTokenizer.from_pretrained(path, subfolder="tokenizer-compat", trust_remote_code=False)
    close = tok.convert_tokens_to_ids("</think>")
    eos = tok.eos_token_id
    assert close == 248069 and eos == 248046

    def generate(messages, seed, cap):
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         reasoning_effort="xhigh")
        assert "Reasoning effort is set to xhigh." in prompt and prompt.rstrip().endswith("<think>")
        encoded = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          reasoning_effort="xhigh", return_dict=True,
                                          return_tensors="pt").to("cuda")
        set_seed(seed)
        started = time.monotonic()
        with torch.inference_mode():
            result = model.generate(**encoded, do_sample=True, temperature=1.0, top_p=0.95, top_k=20,
                                    min_p=0.0, repetition_penalty=1.0, max_new_tokens=cap,
                                    eos_token_id=eos, pad_token_id=eos)
        ids = result[0, encoded["input_ids"].shape[-1]:].tolist()
        elapsed = round(time.monotonic()-started, 4)
        record, text = decode_completion(tok, ids, close, eos, cap)
        record.update(seed=seed, seconds=elapsed, cap=cap)
        return record, text

    calibration = []
    for name, contract, code in CALIBRATION:
        msgs = [rows[0]["messages"][0], {"role": "user", "content": f"Contract:\n{contract}\n\nCandidate:\n{code}"}]
        for cap in [4096, 8192, 16384]:
            r, text = generate(msgs, 73, cap)
            event = save_attempt(api, "calibration", calibration, dict(id=name, **r), text)
            print("CELL_EVENT " + json.dumps(event), flush=True)
            if not r["truncated"] and r["closed"]:
                break
        assert r["closed"] and not r["truncated"], "Calibration exhausted"
        # The preflight verifies transport and JSON extraction, independent of semantic correctness.
        assert isinstance(json.loads(r["answer"]), dict)
    longest = max(r["generated_tokens"] for r in calibration)
    cap = min(16384, max(4096, 2 ** math.ceil(math.log2(2 * longest))))
    print("CALIBRATED", cap, flush=True)
    records = []
    for row in rows:
        for seed in SEEDS:
            record, text = generate(row["messages"], seed, cap)
            event = save_attempt(api, "evaluation", records, dict(id=row["id"], **record), text)
            print("CELL_EVENT " + json.dumps(event), flush=True)
        print("SAVED", len(records), flush=True)


def submit():
    api = HfApi()
    assert api.whoami()["name"].lower() == REPO.split("/")[0].lower()
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
    assert api.dataset_info(REPO).private
    assert "run.py" not in api.list_repo_files(REPO, repo_type="dataset"), "Use a fresh private repo"
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(__file__, Path(tmp)/"run.py")
        shutil.copyfile(HERE.parent/"factorial/frozen/eval.jsonl", Path(tmp)/"eval.jsonl")
        rev = api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=tmp).oid
    launch = """set -eu
mkdir -p /cell
curl -fsSL --retry 3 https://codeload.github.com/whitecircle/halo/tar.gz/$CELL_HALO -o /tmp/halo.tar.gz
tar -xzf /tmp/halo.tar.gz -C /workspace --strip-components=1
python -c "import os;from huggingface_hub import snapshot_download;snapshot_download(os.environ['CELL_XHIGH_REPO'],repo_type='dataset',revision=os.environ['CELL_INPUT_REV'],local_dir='/cell')"
export PYTHONPATH=/workspace
exec python -u /cell/run.py remote"""
    j = api.run_job(image="public.ecr.aws/whitecircle/halo:hopper-1.3.1", command=["bash","-lc",launch],
                    env={"CELL_HALO":HALO,"CELL_XHIGH_REPO":REPO,"CELL_INPUT_REV":rev},
                    secrets={"HF_TOKEN":get_token()},flavor="h200",timeout="3h",scheduling_timeout="30m",
                    attempts=1,name="cell-xhigh-base")
    print(j.id, rev)


if __name__ == "__main__":
    {"submit": submit, "remote": remote}[sys.argv[1]]()
