# SNE Moderator E01

- Track ft-gpt-oss
- Partner tracks Baseten and Firecrawl
- Final fork branch halo-moderator-e01

SNE Moderator evaluates whether a technical claim follows from the evidence available for a pinned revision. We trained LoRA on GPT-OSS-20B with Halo SFT using 64 adjudicated E01 examples, then scored the frozen GIBench v1 panel from Flask and Packaging.

## Results

On each of three deterministic paired inference repetitions, GPT-OSS-20B scored 1/8 in grounded judgments and SNE Moderator scored 6/8. Verdict accuracy was 3/8 and 6/8 respectively. Neither arm accepted unsupported claims on the panel. The repetitions measure reproducibility on the same eight cases across four pairs. [Measured results](sne-moderator/evaluation-summary.json)

## Reproduction

Use the Halo Hopper 1.3.0 image and the benchmark command in the manifest. It checks the template, test lock and exact merged checkpoint. A verified local checkpoint can be supplied with `--checkpoint`. The Hub artifact lock records the original BF16 checkpoint and the staged dataset. [Artifact lock](sne-moderator/submission-artifacts.json)

## Platforms used

Baseten hosted counterfactual generation and blind review in the E01 pipeline. The provider receipts total 28 calls including readiness checks. Firecrawl MCP retrieved public pip cache documentation. Hugging Face Jobs supplied the Halo training and evaluation environments. [Research Ledger](https://huggingface.co/spaces/4lFREDv3/cell-research-ledger)

## Acknowledgment

- Rules read and accepted by: @4LFR3Dv1, 2026-12-10
