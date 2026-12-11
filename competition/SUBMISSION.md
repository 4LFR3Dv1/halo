# SNE Moderator E01

- Track ft-gpt-oss
- Partner tracks Baseten and Firecrawl
- Final fork branch halo-moderator-e01

SNE Moderator evaluates whether a technical claim follows from the evidence available for a pinned revision. We trained LoRA on GPT-OSS-20B with Halo SFT using 64 adjudicated E01 examples, then scored the frozen GIBench v1 panel from Flask and Packaging.

## Results

On each of three deterministic paired inference repetitions, GPT-OSS-20B scored 1/8 in grounded judgments and SNE Moderator scored 6/8. Verdict accuracy was 3/8 and 6/8 respectively. Neither arm accepted unsupported claims on the panel. The repetitions measure reproducibility on the same eight cases across four pairs. [Measured results](sne-moderator/evaluation-summary.json)

## Reproduction

Use Halo Hopper 1.3.0 and the evaluation command in the manifest. It uses one H200 and checks the template, test lock and exact merged checkpoint. The training command uses eight H200s and writes the checkpoint to `/tmp/sne-moderator-e01-train/checkpoints`. Add `--prepare-only` to validate the training inputs in CPU. Both commands run from the repository root. [Artifact lock](sne-moderator/submission-artifacts.json)

All three paired neural repetitions completed in the pinned historical image. The public snapshot matches those evaluated files by SHA-256. The final clean-checkout command has not been rerun on a fresh H200.

## Platforms used

Baseten hosted counterfactual generation and blind review in the E01 pipeline. The provider receipts total 28 calls including readiness checks. Firecrawl MCP retrieved public pip cache documentation. Hugging Face Jobs supplied the Halo training and evaluation environments. [Research Ledger](https://huggingface.co/spaces/4lFREDv3/cell-research-ledger)

## Acknowledgment

- Rules read and accepted by: @4LFR3Dv1, 2026-12-10
