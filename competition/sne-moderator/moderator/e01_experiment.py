"""Prepare and run the gated E01 experiment and preserve its artifacts."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import gc
from hashlib import file_digest
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from moderator.assess import run as assess
from moderator.contract import read_cases
from moderator.corpus import canonical, digest, read_lock
from moderator.e01 import read_jsonl, save
from moderator.e01_sources import git_blob

MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
HALO_REVISION = "f872dce7b4711790923f7981f4140d48be60b4d3"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
TEMPLATE = "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja"
STEPS = 8
RANKS = 8
EVALUATION = dict(backend="transformers", dtype="bfloat16", attention="eager",
                  template=TEMPLATE, reasoning_effort="low", do_sample=False, max_new_tokens=1600)


def file_sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def release_paths(release):
    manifest = release / "manifest.json"
    data_file = release / "halo-train.jsonl"
    meta = json.loads(manifest.read_bytes())
    if not (meta["status"] == "qualified" and all(meta["validation"].values())
            and meta["train_cases"] == 64 and meta["train_pairs"] == 32
            and meta["artifacts_sha256"][data_file.name] == file_sha(data_file)):
        raise ValueError("E01 release is not qualified or its Halo artifact changed.")
    rows = read_jsonl(data_file)
    if len(rows) != 64 or any([item["role"] for item in row["messages"]]
                              != ["system", "user", "assistant"] for row in rows):
        raise ValueError("The Halo conversation corpus is invalid.")
    return manifest, data_file


def prepare(release, work, recipe, *, template=None):
    import yaml

    work = work.resolve()
    manifest, dataset = release_paths(release)
    config = yaml.safe_load(recipe.read_text(encoding="utf-8-sig"))
    if (config["model_name_or_path"], config["model_revision"], config["max_steps"], config["save_steps"],
            config["expert_parallel_size"]) != (MODEL, REVISION, STEPS, STEPS, RANKS):
        raise ValueError("The recipe differs from the E01 experiment design.")
    config.update(dataset=[str(dataset.resolve())], output_dir=str(work / "checkpoints"))
    if template is not None:
        config["chat_template"] = str(template.resolve(strict=True))
    work.mkdir(parents=True, exist_ok=True)
    target = work / "train.yaml"
    raw = yaml.safe_dump(config, sort_keys=False).encode()
    if target.exists():
        if target.read_bytes() != raw:
            raise ValueError("The prepared YAML differs.")
    else:
        from moderator.corpus import write_new
        write_new(target, raw)
    plan = dict(experiment="SM-E01", recipe_sha256=file_sha(recipe), rendered_recipe_sha256=file_sha(target),
                qualified_manifest_sha256=file_sha(manifest), halo_sha256=file_sha(dataset),
                base_model=MODEL, base_revision=REVISION, halo_revision=HALO_REVISION,
                halo_image=HALO_IMAGE, world_size=RANKS, optimizer_steps=STEPS,
                sample_exposures=64, eval=EVALUATION)
    save(work / "prepared.json", plan)
    return plan


def approved(path, plan, destination):
    data = json.loads(path.read_bytes())
    limit = Decimal(str(data["approved_max_usd"]))
    rate = Decimal(str(data["hourly_usd"]))
    runtime = data["max_runtime_seconds"]
    if (data["experiment"] != plan["experiment"] or data["halo_sha256"] != plan["halo_sha256"]
            or data["qualified_manifest_sha256"] != plan["qualified_manifest_sha256"]
            or data["destination"] != destination or not data["approved_by"]
            or type(runtime) is not int or runtime <= 0
            or not all(value.is_finite() and value > 0 for value in [limit, rate])
            or rate * runtime / 3600 > limit):
        raise ValueError("Budget confirmation does not cover this qualified artifact, destination and time limit.")
    return runtime


def tensor_file(path):
    with path.open("rb") as handle:
        count = int.from_bytes(handle.read(8), "little")
        if not 0 < count <= 64_000_000 or count + 8 >= path.stat().st_size:
            raise ValueError(f"Invalid safetensors length: {path.name}")
        header = json.loads(handle.read(count))
        if not any(key != "__metadata__" for key in header):
            raise ValueError(f"No tensors found: {path.name}")


def checkpoint_files(checkpoint):
    state = json.loads((checkpoint / "trainer_state.json").read_bytes())
    if state["global_step"] != STEPS:
        raise ValueError("Unexpected checkpoint training step.")
    losses = [row for row in state["log_history"] if "loss" in row]
    if [row["step"] for row in losses] != list(range(1, STEPS+1)) or not all(
            math.isfinite(row["loss"]) for row in losses):
        raise ValueError("Incomplete or non-finite training loss history.")
    adapter_dir = checkpoint / "resume_adapter"
    if not adapter_dir.is_dir():
        adapter_dir = checkpoint
    adapter = adapter_dir / "adapter_model.safetensors"
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        weights = set(json.loads(index.read_bytes())["weight_map"].values())
    else:
        weights = {"model.safetensors"}
    if not weights or any(Path(name).name != name or not name.endswith(".safetensors")
                          or name.startswith("adapter_") for name in weights):
        raise ValueError("Invalid merged checkpoint shard list.")
    for path in [adapter, *(checkpoint / name for name in sorted(weights))]:
        tensor_file(path)
    json.loads((adapter_dir / "adapter_config.json").read_bytes())
    json.loads((checkpoint / "config.json").read_bytes())
    return {path.relative_to(checkpoint).as_posix(): dict(bytes=path.stat().st_size, sha256=file_sha(path))
            for path in sorted(checkpoint.rglob("*")) if path.is_file()}


def persistence_api(repository):
    from huggingface_hub import HfApi

    api = HfApi()
    if api.repo_info(repository, repo_type="model").private is not True:
        raise ValueError("The persistence destination must be a private Hub model repository.")
    api.whoami()
    return api


def persist_hub(checkpoint, work, repository, plan):
    api = persistence_api(repository)
    files = checkpoint_files(checkpoint)
    proof = dict(qualified_manifest_sha256=plan["qualified_manifest_sha256"],
                 base_revision=REVISION, checkpoint_step=STEPS, files=files)
    release_id = digest(proof)[:20]
    prefix = "e01/" + release_id
    # A staging receipt is visible only after every weight has been uploaded and verified.
    api.upload_folder(repo_id=repository, repo_type="model", folder_path=checkpoint,
                      path_in_repo=prefix, commit_message=f"Persist E01 checkpoint {release_id}")
    revision = api.repo_info(repository, repo_type="model").sha
    remote = {item.path: item for item in api.get_paths_info(
        repository, [f"{prefix}/{name}" for name in files], repo_type="model", revision=revision)}
    for name, entry in files.items():
        stored = remote[f"{prefix}/{name}"]
        if stored.size != entry["bytes"]:
            raise ValueError(f"Hub size mismatch: {name}")
        if getattr(stored, "lfs", None):
            if stored.lfs.sha256 != entry["sha256"]:
                raise ValueError(f"Hub LFS SHA-256 mismatch: {name}")
        elif stored.blob_id != git_blob((checkpoint / name).read_bytes()):
            raise ValueError(f"Hub Git object hash mismatch: {name}")
    receipt = dict(proof, repository=repository, revision=revision, path=prefix,
                   verified_at=datetime.now(timezone.utc).isoformat())
    commit = api.upload_file(path_or_fileobj=canonical(receipt)+b"\n",
                             path_in_repo=f"{prefix}/persistence.json", repo_id=repository,
                             repo_type="model", parent_commit=revision,
                             commit_message=f"Verify E01 artifacts {release_id}")
    save(work / "persistence.json", receipt | {"receipt_commit": commit.oid})
    return receipt


def persist_local(checkpoint, work, destination, plan):
    files = checkpoint_files(checkpoint)
    proof = dict(qualified_manifest_sha256=plan["qualified_manifest_sha256"],
                 base_revision=REVISION, checkpoint_step=STEPS, files=files)
    receipt = destination.resolve() / ("e01-" + digest(proof)[:20])
    receipt.parent.mkdir(parents=True, exist_ok=True)
    if not receipt.exists():
        with TemporaryDirectory(dir=receipt.parent, prefix=".e01-") as folder:
            staging = Path(folder) / "artifact"
            shutil.copytree(checkpoint, staging)
            if checkpoint_files(staging) != files:
                raise ValueError("Checkpoint changed while copying.")
            save(staging / "persistence.json", proof)
            staging.rename(receipt)
    actual = dict(checkpoint_files(receipt))
    actual.pop("persistence.json")
    if actual != files or json.loads((receipt / "persistence.json").read_bytes()) != proof:
        raise ValueError("Persisted checkpoint verification failed.")
    save(work / "persistence.json", proof | {"destination": str(receipt)})


def final_channel(text):
    marker = "<|channel|>final<|message|>"
    if marker in text:
        text = text.rsplit(marker, 1)[1]
    return text.split("<|return|>", 1)[0].split("<|end|>", 1)[0].strip()


@contextmanager
def merged_model_view(checkpoint):
    """Expose merged weights without triggering Transformers' adapter autodetection."""
    with TemporaryDirectory(prefix="e01-merged-") as directory:
        view = Path(directory)
        for path in checkpoint.iterdir():
            if path.name in {"config.json", "generation_config.json", "model.safetensors.index.json"} or (
                    path.name.startswith("model") and path.suffix == ".safetensors"):
                (view / path.name).symlink_to(path.resolve())
        yield view


def audit_tokenization(release, tokenizer_path, template, output, as_of):
    from jinja2.sandbox import SandboxedEnvironment
    from tokenizers import Tokenizer

    _, dataset = release_paths(release)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    environment = SandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.globals["strftime_now"] = lambda value: datetime.fromisoformat(as_of).strftime(value)

    def invalid_template(message):
        raise ValueError(message)

    environment.globals["raise_exception"] = invalid_template
    renderer = environment.from_string(template.read_text(encoding="utf-8"))
    lengths = []
    for row in read_jsonl(dataset):
        content = renderer.render(messages=row["messages"], tools=None, builtin_tools=None,
                                  reasoning_effort="low", add_generation_prompt=False)
        lengths.append(len(tokenizer.encode(content, add_special_tokens=False).ids))
    save(output, dict(cases=len(lengths), min_tokens=min(lengths), max_tokens=max(lengths),
                      total_tokens=sum(lengths), date=as_of, max_length=2048,
                      rows_over_max_length=sum(length > 2048 for length in lengths),
                      tokenizer_sha256=file_sha(tokenizer_path), template_sha256=file_sha(template),
                      halo_train_sha256=file_sha(dataset)))
    if max(lengths) > 2048:
        raise ValueError("The corpus exceeds the planned context length.")


def compare(release, eval_lock, checkpoint, runtime, output, split, max_new_tokens=None):
    with merged_model_view(checkpoint) as weights:
        compare_models(release, eval_lock, checkpoint, weights, runtime, output, split,
                       max_new_tokens or EVALUATION["max_new_tokens"])


def compare_models(release, eval_lock, checkpoint, weights, runtime, output, split, max_new_tokens):
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, Mxfp4Config

    manifest, _ = release_paths(release)
    frozen = read_lock(eval_lock)
    release_info = json.loads(manifest.read_bytes())
    if file_sha(frozen) != release_info["evaluation_sha256"]:
        raise ValueError("The evaluation lock differs from E01 qualification.")
    inputs = read_cases([frozen if split == "test" else release / "dev.jsonl"])
    if not all(case["visibility"] == "public" and case["split"] == split for case in inputs):
        raise ValueError("E01 comparison accepts only the qualified public partition.")
    if split == "dev" and file_sha(release / "dev.jsonl") != release_info["artifacts_sha256"]["dev.jsonl"]:
        raise ValueError("The development set differs from E01 qualification.")
    files = checkpoint_files(checkpoint)
    if getattr(AutoConfig.from_pretrained(weights), "quantization_config", None):
        raise ValueError("Comparison calls for a merged dequantized checkpoint.")
    template = (runtime / TEMPLATE).read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.chat_template = template
    generation = GenerationConfig.from_pretrained(MODEL, revision=REVISION)
    generation.do_sample = EVALUATION["do_sample"]
    generation.max_new_tokens = max_new_tokens
    torch.manual_seed(205)
    results = {}
    encodings = {}
    reference_signature = None
    device_map = {"": 0}
    for name, locator, extra in [
        ("base", MODEL, dict(revision=REVISION, quantization_config=Mxfp4Config(dequantize=True))),
        ("checkpoint", weights, {}),
    ]:
        print(f"SM_E01 inference loading split={split} arm={name}", flush=True)
        model, loading = AutoModelForCausalLM.from_pretrained(
            locator, device_map=device_map, dtype=torch.bfloat16, attn_implementation="eager",
            output_loading_info=True, **extra)
        model.eval()
        if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Incomplete {name} checkpoint load: {loading}")
        signature = sorted((key, list(parameter.shape), str(parameter.dtype))
                           for key, parameter in model.named_parameters())
        devices = {str(parameter.device) for parameter in model.parameters()}
        if devices != {"cuda:0"}:
            raise ValueError(f"{name} did not load entirely on the shared H200: {devices}")
        if name == "base":
            reference_signature = signature
        elif signature != reference_signature:
            raise ValueError("Checkpoint architecture, dtype or device placement differs from base.")
        def send(payload):
            key = digest(payload["messages"])
            if key not in encodings:
                encodings[key] = tokenizer.apply_chat_template(
                    payload["messages"], tokenize=True, return_dict=True, return_tensors="pt",
                    add_generation_prompt=True, reasoning_effort=EVALUATION["reasoning_effort"])
            device = model.get_input_embeddings().weight.device
            encoded = {key: value.to(device) for key, value in encodings[key].items()}
            started = monotonic()
            with torch.inference_mode():
                completion = model.generate(**encoded, generation_config=generation)
            completion = completion[0, encoded["input_ids"].shape[1]:]
            decoded = tokenizer.decode(completion, skip_special_tokens=False)
            return dict(model=name, usage=dict(prompt_tokens=encoded["input_ids"].shape[1],
                                               completion_tokens=completion.numel(),
                                               generation_seconds=monotonic()-started),
                        choices=[dict(message=dict(content=final_channel(decoded)))])

        results[name] = assess(inputs, name, send)
        print(f"SM_E01 inference completed split={split} arm={name} "
              f"examples={len(inputs)} invalid={results[name]['metrics']['invalid_count']}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    reference = [row["input_sha256"] for row in results["base"]["rows"]]
    if reference != [row["input_sha256"] for row in results["checkpoint"]["rows"]]:
        raise ValueError("The comparison used different inputs.")
    save(output, dict(experiment="SM-E01", split=split, eval=EVALUATION | {"max_new_tokens": max_new_tokens},
                      base_revision=REVISION,
                      checkpoint_files=files, template_sha256=file_sha(runtime / TEMPLATE),
                      qualified_manifest_sha256=file_sha(manifest), device_map=device_map,
                      generation_config=generation.to_dict(),
                      tokenized_inputs_sha256={key: digest(value["input_ids"].tolist())
                                               for key, value in encodings.items()},
                      versions={"torch":torch.__version__, "transformers":transformers.__version__},
                      results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path("data/e01/release"))
    commands = parser.add_subparsers(dest="operation", required=True)
    for name in ("prepare", "train", "persist"):
        command = commands.add_parser(name)
        command.add_argument("--work", type=Path, required=True)
        command.add_argument("--recipe", type=Path, default=Path("halo/20b-lora-e01.yaml"))
        if name in ("train", "persist"):
            command.add_argument("--approval", type=Path, required=True)
            command.add_argument("--destination", required=True, help="hub:owner/repo or absolute filesystem path")
        if name == "train":
            command.add_argument("--runtime", type=Path, required=True, help="Halo runtime working directory")
    grade = commands.add_parser("compare")
    grade.add_argument("--runtime", type=Path, required=True)
    grade.add_argument("--checkpoint", type=Path, required=True)
    grade.add_argument("--output", type=Path, required=True)
    grade.add_argument("--split", choices=("dev", "test"), default="test")
    grade.add_argument("--evaluation-lock", type=Path, default=Path("data/gibench-v1.lock.json"))
    tokens = commands.add_parser("token-audit")
    tokens.add_argument("--tokenizer", type=Path, required=True)
    tokens.add_argument("--template", type=Path, required=True)
    tokens.add_argument("--output", type=Path, required=True)
    tokens.add_argument("--date", required=True)
    args = parser.parse_args()
    if args.operation == "compare":
        compare(args.release, args.evaluation_lock, args.checkpoint, args.runtime, args.output, args.split)
        return
    if args.operation == "token-audit":
        audit_tokenization(args.release, args.tokenizer, args.template, args.output, args.date)
        return
    plan = prepare(args.release, args.work, args.recipe)
    if args.operation == "prepare":
        return
    timeout = approved(args.approval, plan, args.destination)
    hub = args.destination.removeprefix("hub:") if args.destination.startswith("hub:") else None
    if hub is None and not Path(args.destination).is_absolute():
        raise ValueError("Use an absolute persistence path or a private Hub repository.")
    checkpoint = args.work.resolve() / "checkpoints" / f"checkpoint-{STEPS}"
    if args.operation == "train":
        if checkpoint.exists():
            raise ValueError("A checkpoint already exists. Use persist to verify or retry its upload.")
        if not (args.runtime / TEMPLATE).is_file():
            raise ValueError("The Halo runtime is missing the GPT-OSS chat template.")
        if hub is not None:
            persistence_api(hub)
        subprocess.run(["halo", "launch", "sft", str(args.work.resolve() / "train.yaml"), "-n", str(RANKS)],
                       cwd=args.runtime, check=True, timeout=timeout)
    if hub is not None:
        persist_hub(checkpoint, args.work, hub, plan)
    else:
        persist_local(checkpoint, args.work, Path(args.destination), plan)


if __name__ == "__main__":
    main()
