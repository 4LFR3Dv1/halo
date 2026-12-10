"""Build a diagnostic of executable evidence binding, grouped by repository."""
import argparse
import hashlib
import itertools
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
HELD_OUT = {"yocto-queue", "trim-newlines"}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def build(lab):
    sources = read(lab / "sources.json")
    contracts = read(lab / "contracts.json")
    grades = read(lab / "grades.json")
    validation = read(lab / "validation.json")
    examples = {"train": [], "eval": []}
    for source, contract, checks in zip(sources, contracts, validation, strict=True):
        repo = source["repo"]
        assert repo == checks["repo"]
        runs = [(r["file"], r["tests"]) for r in grades if r["repo"] == repo]
        runs += [("base", checks["base"]), ("reference", checks["reference"])]
        # Repeated patches often have identical results. Count unique inputs only.
        seen = set()
        buckets = {}
        for run, flags in runs:
            for left, right in itertools.permutations(range(len(flags)), 2):
                names = [contract["tests"][i][0] for i in (left, right)]
                bits = (int(flags[left]), int(flags[right]))
                key = (*names, *bits)
                if key in seen:
                    continue
                seen.add(key)
                row = dict(repo=repo, sha=source["sha"], receipt=run, checks=names, bits=bits)
                buckets.setdefault(bits, []).append(row)
        rng = random.Random(repo)
        for bucket in buckets.values():
            rng.shuffle(bucket)
        rows = examples["eval" if repo.rsplit("/", 1)[1] in HELD_OUT else "train"]
        for bits, bucket in sorted(buckets.items()):
            for row in bucket[:4]:
                for rule, same in (("agree", True), ("differ", False)):
                    rows.append(dict(row, rule=rule, yes=(bits[0] == bits[1]) == same))
    for split, rows in examples.items():
        random.Random(919).shuffle(rows)
        print(split, len(rows), len({r["repo"] for r in rows}))
    data = json.dumps(examples, sort_keys=True, indent=2) + "\n"
    (HERE / "probe.json").write_bytes(data.encode())
    print(hashlib.sha256(data.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lab", type=Path)
    build(parser.parse_args().lab)
