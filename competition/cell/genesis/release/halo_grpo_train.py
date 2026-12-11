"""Budgeted official Offline GRPO from the frozen Hereditary post-PSD parent."""
from collections import defaultdict
import gc
import json
import math
from pathlib import Path
import time
from zipfile import ZipFile

from bundle import sha256

REDUCED_GROUPS = 6
PROFILE = "post-psd"
FINALIZATION_SECONDS = 300
LR = 1e-5


class TrainingBudgetExhausted(RuntimeError):
    """A precommitted training schedule cannot be completed within its time budget."""


def archive_rows(archive):
    with ZipFile(archive) as pack:
        return ([json.loads(line) for line in pack.read("train.jsonl").splitlines()],
                json.loads(pack.read("provenance.json")))


def build_training_plan(archive):
    rows, provenance = archive_rows(archive)
    groups = []
    for g in provenance:
        if g["status"] != "informative":
            continue
        row = rows[g["row"]]
        if len(row["completions"]) != 4 or len(row["rewards"]) != 4 or len(set(row["rewards"])) == 1:
            raise ValueError("Informative group is malformed")
        groups.append(dict(row=g["row"], task=g["task"], arm=g["arm"],
                           archived_tokens=sum(a["tokens"] for a in g["attempts"])))
    if len(groups) != 19 or len({g["row"] for g in groups}) != 19:
        raise ValueError("Expected 19 independent informative groups")
    groups.sort(key=lambda g: (g["archived_tokens"], g["task"], g["arm"]))
    reduced = {}
    for group in groups:
        if len(reduced) < REDUCED_GROUPS:
            reduced.setdefault(group["task"], group)
    if len(reduced) != REDUCED_GROUPS:
        raise ValueError("The reduced plan requires six distinct maintenance tasks")
    prefix = list(reduced.values())
    ordered = prefix + [g for g in groups if g not in prefix]
    return dict(archive_sha256=sha256(archive), parent=PROFILE, order=ordered,
                reduced_groups=REDUCED_GROUPS, full_groups=len(ordered))


def forecast(seconds_per_token, future_workloads):
    return 1.3 * max(seconds_per_token) * sum(future_workloads)


def train(root, archive, plan, deadline_monotonic, *, output=None, finalize_reserve_seconds=FINALIZATION_SECONDS):
    from datasets import Dataset
    from safetensors.torch import load_file, save_file
    import torch
    from transformers import TrainerCallback, set_seed
    from halo.configs.grpo_offline import OfflineGRPOConfig
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
    from halo_grpo_probe import open_parent
    from halo_sft_smoke import MODEL, SEED, SyncChildren, child_rows, delta_state, frozen_state, probe_logits, sync_children
    from policy import checkpoint

    if build_training_plan(archive) != plan:
        raise ValueError("Training data or group schedule differs from the sealed plan")
    output = root if output is None else output
    rows, _ = archive_rows(archive)
    set_seed(SEED)
    parent = checkpoint(root, MODEL, PROFILE)[1]
    node = open_parent(root)
    tok = node.tokenizer
    before = frozen_state(node)
    if len(before) != 1003:
        raise RuntimeError("Unexpected inventory of frozen tensors")
    initial_delta = delta_state(node)
    initial_packed = child_rows(node)
    expected = []
    data = []
    for group in plan["order"]:
        row = rows[group["row"]]
        kwargs = dict(reasoning_effort="xhigh", add_generation_prompt=True)
        prompt = tok.apply_chat_template(row["prompt"], tokenize=False, **kwargs)
        prompt_ids = tok.apply_chat_template(row["prompt"], tokenize=True, return_dict=True, **kwargs)["input_ids"]
        completions = [c[0]["reasoning_content"] + "</think>" + c[0]["content"] for c in row["completions"]]
        expected.append((prompt_ids, [tok.encode(c, add_special_tokens=False) + [tok.eos_token_id] for c in completions]))
        data.append(dict(prompt=prompt, completions=completions, rewards=row["rewards"]))
    workloads = [sum(len(p) + len(sequence) for sequence in completions) for p, completions in expected]
    completion_tokens = [sum(map(len, completions)) for _, completions in expected]
    training_until = deadline_monotonic - finalize_reserve_seconds

    class OrderedOfflineGRPOTrainer(OfflineGRPOTrainer):
        def _build_grouped_dataloader(self, dataset, group_ids, *, batch_size, shuffle):
            return super()._build_grouped_dataloader(dataset, group_ids, batch_size=batch_size, shuffle=False)

    class BudgetCallback(TrainerCallback):
        def __init__(self):
            self.seconds = []
            self.goal = plan["full_groups"]
            self.reduced_state = None

        def on_step_begin(self, args, state, control, **kwargs):
            if time.monotonic() >= training_until:
                raise TrainingBudgetExhausted("Reached the start of checkpoint verification reserve")
            torch.cuda.synchronize()
            self.start = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            torch.cuda.synchronize()
            self.seconds.append(time.monotonic() - self.start)
            done = state.global_step
            remaining = training_until - time.monotonic()
            warm = [self.seconds[i] / workloads[i] for i in range(1, done)]
            if done == plan["reduced_groups"]:
                self.reduced_state = {key: val.detach().cpu().clone()
                                      for key, val in node.families.state_dict().items()}
            projected = forecast(warm, workloads[done:self.goal]) if warm else None
            if done >= 3 and self.goal > plan["reduced_groups"] and projected > remaining:
                self.goal = plan["reduced_groups"]
                projected = forecast(warm, workloads[done:self.goal])
            print("CELL_GRPO_BUDGET " + json.dumps(dict(completed=done, target=self.goal,
                completion_tokens=completion_tokens[done - 1], seconds=self.seconds[-1],
                projected_seconds=projected, training_seconds_available=remaining)), flush=True)
            if done >= self.goal:
                control.should_training_stop = True
            elif done >= 3 and projected > remaining:
                raise TrainingBudgetExhausted("No frozen schedule fits the remaining training time")

    config = OfflineGRPOConfig(
        output_dir=str(output / "halo-grpo"), max_steps=plan["full_groups"], per_device_train_batch_size=1,
        gradient_accumulation_steps=4, gradient_checkpointing=False, learning_rate=LR, weight_decay=0.,
        max_grad_norm=1., optim="adamw_torch", lr_scheduler_type="constant", seed=SEED, bf16=True,
        loss_type="grpo", policy_gradient_formulation="reinforce", advantage_method="z_norm", min_log_prob=None,
        kl_beta=0., max_prompt_length=None, max_completion_length=None, save_strategy="no", report_to=[],
        logging_steps=1, remove_unused_columns=False, disable_tqdm=True,
    )
    budget = BudgetCallback()
    trainer = OrderedOfflineGRPOTrainer(model=node.model, args=config, train_dataset=Dataset.from_list(data),
        processing_class=tok, parallelism_config=ParallelismConfig(use_grouped_gemm=False),
        callbacks=[SyncChildren(node), budget])
    encoded = defaultdict(list)
    for row in trainer.train_dataset:
        encoded[row["group_id"]].append(row)
    if len(encoded) != len(expected):
        raise ValueError("The trainer dropped a frozen group")
    for group, (prompt_ids, completions) in zip(encoded.values(), expected, strict=True):
        if (len(group) != 4 or any(x["prompt_input_ids"] != prompt_ids or x["group_size"] != 4 for x in group)
                or [x["completion_input_ids"] for x in group] != completions):
            raise ValueError("Trainer preprocessing changed token IDs or group boundaries")
    with node.active():
        outcome = trainer.train()
    if outcome.global_step < budget.goal or not math.isfinite(outcome.training_loss):
        raise RuntimeError("The official trainer did not finish a complete qualified schedule")
    for entry in trainer.state.log_history:
        if not all(math.isfinite(float(entry[k])) for k in ("grad_norm", "loss") if k in entry):
            raise RuntimeError("The trainer recorded non-finite update metrics")
    final_steps = budget.goal
    step_seconds = budget.seconds
    if outcome.global_step > final_steps:
        if budget.reduced_state is None:
            raise RuntimeError("The qualified reduced checkpoint is missing")
        node.families.load_state_dict(budget.reduced_state, strict=True)
        sync_children(node)
    changed = delta_state(node)
    updated = [key for key, value in changed.items() if value != initial_delta[key]]
    packed = child_rows(node)
    if not updated or packed == initial_packed or frozen_state(node) != before:
        raise RuntimeError("The update violated the trainable/frozen weight boundary")
    probe_ids = expected[0][0][:32]
    reference = probe_logits(node, probe_ids)
    target = output / "halo-grpo-delta.safetensors"
    save_file({"hereditary." + k: v.detach().cpu().contiguous() for k, v in node.families.state_dict().items()},
              str(target))
    del trainer, budget
    del node
    gc.collect()
    torch.cuda.empty_cache()
    loaded = open_parent(root)
    if delta_state(loaded) != initial_delta or child_rows(loaded) != initial_packed:
        raise RuntimeError("The fresh parent no longer matches the frozen training parent")
    stored = load_file(str(target))
    loaded.families.load_state_dict({key.removeprefix("hereditary."): val for key, val in stored.items()}, strict=True)
    sync_children(loaded)
    if frozen_state(loaded) != before or child_rows(loaded) != packed or delta_state(loaded) != changed:
        raise RuntimeError("Reloading the delta did not reproduce the trained state")
    torch.testing.assert_close(reference, probe_logits(loaded, probe_ids), atol=0, rtol=0)
    loaded.model.config.use_cache = True
    loaded.model.generation_config.use_cache = True
    loaded.families.requires_grad_(False)
    delattr(loaded.model, "cell_families")
    measurement = dict(parent=PROFILE, parent_checkpoint=parent, seed=SEED, loss=outcome.training_loss,
        method="Halo OfflineGRPOTrainer", learning_rate=LR, route="full" if final_steps == plan["full_groups"] else "reduced",
        steps=final_steps, attempted_steps=outcome.global_step, groups=plan["order"][:final_steps],
        delta_sha256=sha256(target), trained_tensors=updated, frozen_tensors=1003, changed_frozen_tensors=0,
        reload_logits_exact=True, step_seconds=step_seconds, supervised_tokens=sum(completion_tokens[:final_steps]))
    return loaded, target, measurement
