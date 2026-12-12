# Cell Genesis

- Track: ft-hf
- Final fork branch: halo-cell-genesis

Cell Genesis investigates whether a neural architecture can add capacity and selectively train its descendants across generations. The 35B family grows eight child experts from Qwen4-35B-A3B. The integrated 36B branch combines those families with an additional decoder. Family routing preserved measured behavior at initialization. Halo SFT and Offline GRPO updated child parameters while preserving the verified inventory of frozen tensors.

## Results

The evaluated official checkpoint is Cell Hereditary halo-grpo. On the independent angus-c/just repair panel, it scored 14/18 against 15/18 for the Qwen4 ancestor on paired seeds 11, 29 and 47. The separate custom GRPO branch scored 32/76 against 28/76 in bounded xHigh on Ramda, within the training domain. The Moderator successor tied its immediate parent and the ancestor on a compact judgment panel. The official variants have yet to demonstrate an independent gain. [Paired repair scores](cell/genesis/release/halo-grpo-independent-scores.json) · [Architecture and xHigh evidence](cell/genesis/RESULTS.md)

## Reproduction

Use Halo Hopper 1.3.1 for restoration, training and inference. The manifest training command restores `post-psd` and uses the pinned Ramda archive to rerun the 19-step Offline GRPO schedule on one H200. It writes the delta and verification record to `/tmp/cell-genesis-train`. The evaluation command uses the archived, pinned checkpoint and scores both arms. Its repair checker requires Node 22 or newer and tape 4.17.0. The `judge-preflight` action checks these dependencies before model downloads. The historical GPU evaluation used Daytona for CPU scoring. [Research Ledger](https://huggingface.co/spaces/4lFREDv3/cell-research-ledger)

CPU replay of the 36 archived responses with the public, frozen fixtures reproduced the reported scores. The published Halo Dockerfile does not declare Node or tape, and a direct probe of that image on Daytona did not reach the running state. The clean-checkout neural run remains unverified on the judge image.

The manifest estimates 42 minutes for the evaluation command, including neural inference. Halo's general 30-minute rerun budget excludes model retraining and model evaluation. [Halo manifest template, section 2](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/competition/submission.yaml#L45-L52)

## Acknowledgment

- Rules read and accepted by: @4LFR3Dv1, 2026-12-10
