# Cell Genesis

- Track: ft-hf
- Model: Qwen/Qwen4-35B-A3B
- Best-use tracks: None
- Team lead: @4LFR3Dv1
- Final fork branch: [halo-cell-genesis](https://github.com/4LFR3Dv1/halo/tree/halo-cell-genesis)

## What changed and why

We tested whether a Qwen4 descendant can learn repairs while its inherited weights stay frozen. We added child experts and used Halo Offline GRPO to update them from the `post-psd` parent. The evaluation compares the 35B `halo-grpo` checkpoint with the Qwen4 ancestor on held-out angus-c/just repairs.

## Results

Across six repairs per seed, Qwen4 passed **15/18 (83.33%)** and Cell passed **14/18 (77.78%)**. Each attempt had to pass the full executable test suite. Both arms used Low reasoning, up to 3,072 new tokens, one prompt at a time and the same frozen span extractor.

| Seed | Qwen4 | Cell |
| --- | ---: | ---: |
| 11 | 5/6 | 5/6 |
| 29 | 5/6 | 4/6 |
| 47 | 5/6 | 5/6 |

[Paired scores](cell/genesis/release/halo-grpo-independent-scores.json) · [Architecture and separate experiments](cell/genesis/RESULTS.md)

## How to reproduce

[Checkpoint](https://huggingface.co/4lFREDv3/cell-genesis-halo/tree/38bdb20d0ca75cde179ce138db8bcb16e7375f50) · [Training and evaluation data](https://huggingface.co/datasets/4lFREDv3/cell-genesis-halo-data/tree/2225ee612c28bb3b20e4dbb8060351de126e97f6) · [Training recipe](cell/genesis/release/halo_grpo_train.py) · [Data preparation](cell/genesis/release/offline_ramda.py) · [Evaluation code](cell/genesis/release/reproduce_genesis.py)

Run from the root of the final branch in Halo Hopper 1.3.1 with one H200. The estimated 42 minutes include neural inference. [Section 2 of the manifest template](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/competition/submission.yaml#L45-L52) excludes model training and evaluation from the general 30-minute budget.

```bash
python competition/cell/genesis/release/reproduce_genesis.py run --out /tmp/cell-genesis
```

The [artifact lock](cell/genesis/release/submission-artifacts.json) pins the checkpoint and data. The training command in [the manifest](submission.yaml) uses Ramda groups and seed 37. The repair checker requires Node.js 22 or newer with `--permission` and tape 4.17.0. The script's `judge-preflight` action checks both before inference.

## Limits

The official checkpoint showed no independent gain. CPU replay matched every recorded pair. The original scoring ran on Daytona. Availability of Node and tape in the judge image and a full clean-checkout neural rerun remain unverified.

## What it builds on

[Halo](https://github.com/whitecircle/halo/tree/f46dfdbb0bd1217101ed308fd449485d0602d01e) · [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) · [angus-c/just](https://github.com/angus-c/just) · [Ramda](https://github.com/ramda/ramda)

[Research Ledger](https://huggingface.co/spaces/4lFREDv3/cell-research-ledger) · [Competition post](https://x.com/byrenanmelo/status/2131885335688954296) · [Platform credits](https://x.com/byrenanmelo/status/2131886179398082635)

## Agent trajectories

[Project sessions](trajectories/cell.tar.gz) and [shared competition sessions](trajectories/shared.tar.gz) contain partial Codex logs. Private material and most tool outputs are redacted. The same session can appear in both archives.

## Acknowledgment

- Rules read and accepted by: @4LFR3Dv1, 2026-12-10
