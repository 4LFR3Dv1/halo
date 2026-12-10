# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen4-35B-A3B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @4LFR3Dv1
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Cell evaluates whether a code reviewer can produce an executable counterexample to a partial implementation. The training examples and the blind evaluation use separate upstream repositories. The evaluator checks each proposed expected value against the upstream implementation.

## Result

On the H200, the base model detected 17/27 faulty evaluations, the LoRA detected 9/27, and unloading it restored 17/27. All 36 post-unload generations matched the base tokens. The pilot fails its advancement criteria. [Conditions, seed results and limitations](cell/RESULTS.md).

A follow-up varied the share of clean training targets and the calling conventions shown in training. Every adapter missed at least one advancement criterion on the newly held-out packages. [Paired results and reproduction](cell/factorial/RESULTS.md).

## How to reproduce

```bash
python competition/cell/hf_job.py reproduce
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

The pilot uses the Halo Qwen4 single-GPU LoRA recipe and eight MIT-licensed npm packages. The first pilot and the follow-up 2x2 study retain the package sources and MIT licenses in their fixture directories. See the [initial sources](cell/sources.json) and [five additional evaluation packages](cell/factorial/sources.json).

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @4LFR3Dv1, 2026-12-10
