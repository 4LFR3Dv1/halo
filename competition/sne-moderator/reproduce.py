"""Run the frozen paired SNE Moderator evaluation from a clean submission checkout."""
import argparse
import json
from pathlib import Path
import os
import subprocess
from e01_repeat import worker
from huggingface_hub import snapshot_download
from moderator.e01_experiment import RANKS, TEMPLATE, file_sha, prepare


HERE = Path(__file__).resolve().parent


def training(output, prepare_only):
    template = HERE / TEMPLATE
    evidence = json.loads((HERE / "data/e01/execution/evaluation/frozen-test.json").read_bytes())
    if file_sha(template) != evidence["template_sha256"]:
        raise ValueError("The pinned E01 chat template changed")
    prepare(HERE / "data/e01/release", output, HERE / "halo/20b-lora-e01.yaml", template=template)
    if not prepare_only:
        from moderator.e01_hf import hardware

        gpus = hardware()
        if len(gpus) != RANKS or not all("H200" in gpu for gpu in gpus):
            raise ValueError("The measured SNE E01 recipe used eight H200 GPUs")
        subprocess.run(["halo", "launch", "sft", str(output.resolve() / "train.yaml"), "-n", str(RANKS)],
                       cwd=HERE.parents[1], check=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--repo")
    parser.add_argument("--revision")
    parser.add_argument("--path", default="checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Validate the recipe and data without GPU training")
    args = parser.parse_args()
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if args.train:
        training(args.out, args.prepare_only)
        return
    if args.prepare_only:
        parser.error("--prepare-only requires --train")
    if args.checkpoint is None and (not args.repo or not args.revision):
        parser.error("Supply a verified local checkpoint or an immutable public Hub revision")
    location = args.checkpoint
    if location is None:
        location = Path(snapshot_download(args.repo, revision=args.revision, token=False,
                                          allow_patterns=[args.path+"/**"])) / args.path
    worker(HERE, "", local_checkpoint=location, local_output=args.out)

if __name__ == "__main__":
    main()
