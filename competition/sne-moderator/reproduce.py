"""Run the frozen paired SNE Moderator evaluation from a clean submission checkout."""
import argparse
from pathlib import Path
import os
from e01_repeat import worker
from huggingface_hub import snapshot_download

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--repo")
    parser.add_argument("--revision")
    parser.add_argument("--path", default="checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.checkpoint is None and (not args.repo or not args.revision):
        parser.error("Supply a verified local checkpoint or an immutable public Hub revision")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    location = args.checkpoint
    if location is None:
        location = Path(snapshot_download(args.repo, revision=args.revision, token=False,
                                          allow_patterns=[args.path+"/**"])) / args.path
    worker(Path(__file__).resolve().parent, "", local_checkpoint=location, local_output=args.out)

if __name__ == "__main__":
    main()
