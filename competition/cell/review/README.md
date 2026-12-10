# Cell paired maintenance review

Each checkout starts at the public commit in tasks.json. The issues and contracts were authored for this experiment. They are development tasks. Novelty refers to the issue and evaluation combination, without any claim about prior model exposure to the upstream source. Checkpoints, tools, requests and both review prompts are fixed before the first scored call. The eight reserved repository identities in protocol.json stay outside this study.

The six-repository pilot is the first block in tasks.json. The remaining eighteen use the same protocol. Four independent initial conversations per repository use Qwen4 xhigh on the Hugging Face router with an explicit Prime Intellect route. Both review sessions receive the initial visible transcript and identical patch bytes. The grader runs on a separate Daytona checkout. Raw provider responses, exposed reasoning, actions, tool observations, patch snapshots and per-request token receipts remain in the private evidence directory. Repository reports contain aggregate outcomes.

The paired intervention tests the effect of requiring two predictions and executed public-entry checks during review. A control can run the same checks voluntarily. An experiment with an additional unreviewed condition would be needed to isolate other effects of review. Both review budgets are ceilings; the model can finish early. Report paired outcomes per repository, the number of initially correct patches broken by review, and the fraction stopped by budget.

## Reproduce

Use Python with the Daytona v0 SDK and provide DAYTONA_API_KEY and HF_TOKEN in the controller environment. From this directory, run the commands below with a private evidence directory outside Git. The environment runner checks unmodified commits. The study runner verifies the seal and records replies before executing their tools, enabling restart after an interruption. The remaining stage checks the pilot gate before it submits calls.

```sh
python environment.py /private/lab/baseline
python study.py pilot /private/lab/evidence
python report.py /private/lab/evidence
python study.py remaining /private/lab/evidence
python report.py /private/lab/evidence results.json
```
