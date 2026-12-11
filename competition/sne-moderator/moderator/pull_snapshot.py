"""Read PR state and per-file patch digests without saving patch bodies."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess


def github(path, *, paginate=False):
    args = ["gh", "api", path]
    if paginate:
        args.extend(("--paginate", "--slurp"))
    return json.loads(subprocess.check_output(args, encoding="utf-8", timeout=35))


def revision(raw):
    return dict(number=raw["number"], base=raw["base"]["sha"], head=raw["head"]["sha"],
                updated_at=raw["updated_at"], merged_at=raw["merged_at"], state=raw["state"],
                changed_files=raw["changed_files"], url=raw["html_url"])


def snapshot(repository, number):
    reference = f"repos/{repository}/pulls/{number}"
    before = revision(github(reference))
    pages = github(reference+"/files?per_page=100", paginate=True)
    files = {item["filename"]: sha256(item["patch"].encode()).hexdigest() if "patch" in item else None
             for page in pages for item in page}
    if revision(github(reference)) != before or len(files) != before["changed_files"]:
        raise ValueError(f"Snapshot instável ou incompleto para PR {number}.")
    return before | dict(patches=files, captured_at=datetime.now(timezone.utc).isoformat())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository")
    parser.add_argument("pulls", nargs="+", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Snapshot já existe.")
    data = dict(repository=args.repository, records=[snapshot(args.repository, n) for n in args.pulls])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
