# Cell Genesis

- Track: ft-hf
- Final fork branch: halo-cell-genesis

Cell Genesis investigates whether a neural architecture can add capacity and selectively train its descendants across generations. The 35B family grows eight child experts from Qwen4-35B-A3B. The integrated 36B branch combines those families with an additional decoder. Family routing preserved measured behavior at initialization. Halo SFT and Offline GRPO updated child parameters while preserving the verified inventory of frozen tensors.

## Results

The evaluated official checkpoint is Cell Hereditary halo-grpo. On the independent angus-c/just repair panel, it scored 14/18 against 15/18 for the Qwen4 ancestor on paired seeds 11, 29 and 47. The separate custom GRPO branch scored 32/76 against 28/76 in bounded xHigh on Ramda, within the training domain. The Moderator successor tied its immediate parent and the ancestor on a compact judgment panel. The official variants have yet to demonstrate an independent gain. [Paired repair scores](cell/genesis/release/halo-grpo-independent-scores.json) · [Architecture and xHigh evidence](cell/genesis/RESULTS.md)

## Reproduction

Use Halo Hopper 1.3.1 for model restoration and inference. The executable repair checker uses Node 22 with tape 4.17.0 already available. The manifest command loads the checkpoint pinned in the artifact lock and evaluates both arms. CPU evidence replay uses the same grader and archived responses. The architectural and behavioral scope of the results appears in the [Research Ledger](https://huggingface.co/spaces/4lFREDv3/cell-research-ledger).

## Acknowledgment

- Rules read and accepted by: @4LFR3Dv1, 2026-12-10
