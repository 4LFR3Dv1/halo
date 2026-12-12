# SNE Moderator E01

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: Baseten and Firecrawl
- Team lead: @4LFR3Dv1
- Final fork branch: [halo-moderator-e01](https://github.com/4LFR3Dv1/halo/tree/halo-moderator-e01)

## What changed and why

We trained a LoRA adapter on GPT-OSS-20B with Halo SFT to test whether it could justify a technical verdict with the exact supporting evidence. The training set contains 64 adjudicated E01 examples. We held out Flask and Packaging for the frozen GIBench v1 evaluation.

## Results

Grounded accuracy rose from **12.5% to 75%**. Each run used greedy decoding, BF16, eager attention, Low reasoning, one case at a time and up to 1,600 new tokens per case.

| Seed | Base grounded | E01 grounded | Base verdict | E01 verdict |
| --- | ---: | ---: | ---: | ---: |
| 205 | 1/8 | 6/8 | 3/8 | 6/8 |
| 29 | 1/8 | 6/8 | 3/8 | 6/8 |
| 47 | 1/8 | 6/8 | 3/8 | 6/8 |

Neither arm produced an invalid response or accepted an unsupported claim. [Measured results](sne-moderator/evaluation-summary.json)

## How to reproduce

[Checkpoint](https://huggingface.co/4lFREDv3/sne-moderator-e01-halo/tree/631f54a1c486d3b7727db7c04e3b59a02aa872d7) · [Training and evaluation data](https://huggingface.co/datasets/4lFREDv3/sne-moderator-e01-halo-data/tree/1d42602f30ec07930a49888a4713e271abd13c72) · [Training recipe](sne-moderator/halo/20b-lora-e01.yaml) · [Data preparation](sne-moderator/moderator/e01_sources.py) · [Evaluation code](sne-moderator/reproduce.py)

Run from the root of the final branch in Halo Hopper 1.3.0 with one H200. The estimated evaluation time is four minutes. Each invocation reserves a new output directory under `/tmp` to preserve earlier runs.

```bash
python competition/sne-moderator/reproduce.py --repo 4lFREDv3/sne-moderator-e01-halo --revision 631f54a1c486d3b7727db7c04e3b59a02aa872d7 --path checkpoint --out "$(mktemp -d /tmp/sne-moderator-e01.XXXXXXXX)/results"
```

The script checks the [pinned checkpoint](sne-moderator/submission-artifacts.json), template, environment and test data. The [training command](submission.yaml) uses eight H200s and seed 205. Add `--prepare-only` to that command to verify inputs on CPU.

## Platforms used

Baseten handled counterfactual selection and blind review, with 28 requests including readiness checks. Firecrawl MCP retrieved the pip cache documentation for the evidence corpus. Hugging Face Jobs hosted training and evaluation.

## Limits

The three deterministic repetitions use the same eight cases in four pairs. The historical runs completed and checkpoint hashes match. The public checkpoint command still needs an end-to-end run on a fresh H200.

## What it builds on

[Halo](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd) · [GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee)

[Research Ledger](https://huggingface.co/spaces/4lFREDv3/cell-research-ledger) · [Competition post](https://x.com/byrenanmelo/status/2131885435152740494) · [Platform credits](https://x.com/byrenanmelo/status/2131886197492637895)

## Agent trajectories

[Project sessions](trajectories/moderator.tar.gz) and [shared competition sessions](trajectories/shared.tar.gz) contain partial Codex logs. Private material and most tool outputs are redacted. The same session can appear in both archives.

## Acknowledgment

- Rules read and accepted by: @4LFR3Dv1, 2026-12-10
