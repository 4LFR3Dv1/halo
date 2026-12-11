"""Use the Halo SFT trainer for one update of the Genesis descendants."""

import gc
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path

from datasets import Dataset
from safetensors.torch import load_file, save_file
import torch
from transformers import default_data_collator, set_seed
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.entrypoints.data_setup import disable_trl_dataset_prep
from halo.trainers.sft import DistributedSFTTrainer

from bundle import read_json, sha256
from cell_genesis import load
from policy import checkpoint


MODEL = "Cell-Genesis-35B-Hereditary"
PROFILE = "post-grpo"
SEED = 37


def digest_tensor(tensor):
    raw = tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
    return hash_bytes(raw).hexdigest()


def blocks(node):
    text, = [m for m in node.model.modules() if isinstance(getattr(m, "layers", None), torch.nn.ModuleList)
             and len(m.layers) == 40 and hasattr(m.layers[0], "mlp")]
    return {key: text.layers[int(key)].mlp for key in node.families}


def frozen_state(node):
    """Hash every registered frozen weight, separating the child rows of the packed FFNs."""
    banks = {id(getattr(block.experts, tag)) for block in blocks(node).values()
             for tag in ("gate_up_proj", "down_proj")}
    result = {
        name: digest_tensor(tensor[:-1] if id(tensor) in banks else tensor)
        for name, tensor in node.model.named_parameters()
        if not name.startswith("cell_families.")
    }
    result.update({f"D.{name}": digest_tensor(tensor) for name, tensor in node.adapter.state_dict().items()})
    result.update({f"router.{layer}.{key}": digest_tensor(getattr(family, key))
                   for layer, family in node.families.items() for key in ("coef", "bias")})
    return result


def child_rows(node):
    return {f"{layer}.{tag}": digest_tensor(getattr(block.experts, tag)[-1])
            for layer, block in blocks(node).items() for tag in ("gate_up_proj", "down_proj")}


def sync_children(node):
    for layer, block in blocks(node).items():
        node.families[layer].sync(block)


def delta_state(node):
    return {name: digest_tensor(value) for name, value in node.families.state_dict().items()}


def load_policy(root):
    node = load(root, MODEL, PROFILE, offline=True)
    node.model.add_module("cell_families", node.families)
    return node


class HereditarySFTTrainer(DistributedSFTTrainer):
    """Use Halo's update and checkpoint flow with Cell's incremental tensor payload."""

    def __init__(self, node, ancestor, **kwargs):
        self.cell = node
        self.ancestor = ancestor
        super().__init__(model=node.model, **kwargs)

    def _write_model_payload(self, ctx, output_dir, _internal_call):
        if not ctx.is_save_rank:
            raise RuntimeError("This integration probe requires a single save rank")
        sync_children(self.cell)
        target = Path(output_dir)
        delta = target / "experts.safetensors"
        save_file({f"hereditary.{k}": v.detach().cpu().contiguous()
                   for k, v in self.cell.families.state_dict().items()}, str(delta))
        (target / "cell_checkpoint.json").write_text(
            json.dumps({"parent": self.ancestor, "profile": PROFILE, "delta_sha256": sha256(delta)}, indent=2),
            encoding="utf8",
        )


@torch.no_grad()
def probe_logits(node, ids):
    node.model.eval()
    with node.active():
        x = torch.tensor([ids], device=node.model.device)
        return node.model(input_ids=x, use_cache=False, logits_to_keep=1).logits.detach().cpu()


def run(root, training):
    set_seed(SEED)
    _, ancestor = checkpoint(root, MODEL, PROFILE)
    node = load_policy(root)
    node.families.requires_grad_(True)
    names = {name for name, param in node.model.named_parameters() if param.requires_grad}
    expected = {f"cell_families.{name}" for name, _ in node.families.named_parameters()}
    if len(expected) != 16 or names != expected:
        raise RuntimeError(f"Unexpected trainable weights: {sorted(names)}")
    trainable_parameters = sum(parameter.numel() for parameter in node.families.parameters())
    before_frozen, before_delta, before_packed = frozen_state(node), delta_state(node), child_rows(node)
    ids = training["ids"]
    print("HALO_SMOKE_PHASE", "weights_verified", len(before_frozen), flush=True)
    output = root / "halo-sft-smoke"
    config = SFTConfig(
        output_dir=str(output), max_steps=1, per_device_train_batch_size=1,
        gradient_accumulation_steps=1, max_length=len(ids), gradient_checkpointing=False,
        learning_rate=1e-5, weight_decay=0, optim="adamw_torch", lr_scheduler_type="constant",
        bf16=True, use_liger_kernel=False, remove_unused_columns=False,
        save_strategy="steps", save_steps=1, save_only_model=True, save_total_limit=1,
        logging_steps=1, report_to=[], disable_tqdm=True, seed=SEED,
    )
    disable_trl_dataset_prep(config)
    data = Dataset.from_list([dict(input_ids=ids, attention_mask=[1] * len(ids), labels=[-100, *ids[1:]])])
    trainer = HereditarySFTTrainer(
        node, ancestor, args=config, train_dataset=data, processing_class=node.tokenizer,
        data_collator=default_data_collator, parallelism_config=ParallelismConfig(use_grouped_gemm=False),
        moe_balancing="none",
    )
    with node.active():
        result = trainer.train()
    if result.global_step != 1:
        raise RuntimeError(f"Expected one Halo optimizer step, got {result.global_step}")
    after_delta, after_packed = delta_state(node), child_rows(node)
    changed_delta = sorted(k for k in before_delta if before_delta[k] != after_delta[k])
    changed_rows = sorted(k for k in before_packed if before_packed[k] != after_packed[k])
    if not changed_delta or not changed_rows or frozen_state(node) != before_frozen:
        raise RuntimeError("The update did not remain inside the permitted expert tensors")
    reference_logits = probe_logits(node, ids[:32])
    target = output / "checkpoint-1"
    meta = read_json(target / "cell_checkpoint.json")
    state = read_json(target / "trainer_state.json")
    if state["global_step"] != 1 or meta["parent"] != ancestor:
        raise RuntimeError("Saved Halo checkpoint does not match the executed step")
    print("HALO_SMOKE_PHASE", "optimizer_step_saved", len(changed_delta), flush=True)
    del trainer, node
    gc.collect()
    torch.cuda.empty_cache()

    restored = load_policy(root)
    delta = target / "experts.safetensors"
    if sha256(delta) != meta["delta_sha256"]:
        raise RuntimeError("Saved delta digest mismatch")
    tensors = load_file(str(delta))
    if set(tensors) != {f"hereditary.{k}" for k in after_delta}:
        raise RuntimeError("Checkpoint contains unexpected tensors")
    restored.families.load_state_dict({k.removeprefix("hereditary."): v for k, v in tensors.items()}, strict=True)
    sync_children(restored)
    if (delta_state(restored) != after_delta or child_rows(restored) != after_packed
            or frozen_state(restored) != before_frozen):
        raise RuntimeError("Reloaded state differs from the verified training state")
    restored_logits = probe_logits(restored, ids[:32])
    torch.testing.assert_close(restored_logits, reference_logits, rtol=0, atol=0)
    return target, dict(
        profile=PROFILE, original_checkpoint=ancestor, training_seed=SEED,
        trainer="halo.trainers.sft.DistributedSFTTrainer", optimizer="adamw_torch",
        global_step=result.global_step, loss=result.training_loss, input_tokens=len(ids),
        training_input={k: v for k, v in training.items() if k != "ids"},
        trainable_parameters=trainable_parameters, allowed_delta_tensors=len(expected),
        changed_delta_tensors=changed_delta, changed_packed_child_rows=changed_rows,
        frozen_tensors_verified=len(before_frozen), changed_frozen_tensors=0,
        reloaded_delta_sha256=meta["delta_sha256"], reloaded_logits_exact=True,
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / (1 << 20), 2),
    )


def main():
    root = Path("/tmp/cell-cg01")
    checkpoint_dir, result = run(root, read_json(root / "halo-smoke-input.json"))
    print("HALO_SMOKE_RECORD", json.dumps(result), flush=True)
    plan = read_json(root / "halo-smoke-storage.json")
    from huggingface_hub import CommitOperationAdd, HfApi
    import os

    api = HfApi(token=os.environ.pop("CELL_SMOKE_TOKEN"))
    if not api.dataset_info(plan["repo"]).private:
        raise RuntimeError("The verification checkpoint requires a private destination")
    payload = [
        CommitOperationAdd(path_in_repo=f'{plan["prefix"]}/{name}', path_or_fileobj=checkpoint_dir / name)
        for name in ("experts.safetensors", "cell_checkpoint.json", "trainer_state.json")
    ]
    payload.append(CommitOperationAdd(path_in_repo=f'{plan["prefix"]}/receipt.json',
                                     path_or_fileobj=json.dumps(result, indent=2).encode()))
    commit = api.create_commit(repo_id=plan["repo"], repo_type="dataset", operations=payload,
                               commit_message="Store private one-step Halo SFT integration probe")
    result.update(private_repo=plan["repo"], private_revision=commit.oid, private_path=plan["prefix"])
    print("HALO_SMOKE_RECORD", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
