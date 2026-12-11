"""Export adjudicated training cases in the Halo SFT conversation format."""

import argparse
import json
from pathlib import Path

from moderator.contract import messages, read_cases
from moderator.corpus import read_lock, validated_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path,
                        help="Include all benchmark partitions to check for leakage.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--evaluation-lock", type=Path, required=True)
    parser.add_argument("--cloud", action="store_true", help="Require cleared, public training inputs.")
    args = parser.parse_args()
    evaluation = read_lock(args.evaluation_lock)
    sources = [path for path in args.cases if path.resolve() != evaluation.resolve()]
    cases = read_cases([*sources, evaluation])
    validated_pairs(cases)
    rows = [case for case in cases if case["split"] == "train"]
    if not rows:
        parser.error("Sem casos adjudicados na divisão train.")
    if any(not row.get("adjudication") for row in rows):
        parser.error("Cada caso de treino exige um registro de adjudicação.")
    if args.cloud and any(row.get("visibility") != "public" for row in rows):
        parser.error("A divisão train contém casos privados.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        for case in rows:
            completion = json.dumps(case["gold"], ensure_ascii=False, sort_keys=True)
            print(json.dumps(dict(messages=messages(case)+[dict(role="assistant", content=completion)]),
                             ensure_ascii=False), file=handle)
    print(f"{len(rows)} casos de treino")


if __name__ == "__main__":
    main()
