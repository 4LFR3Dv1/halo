"""Ingest evidence, propose edits, adjudicate pairs and freeze evaluation."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError, URLError

from moderator.contract import read_cases
from moderator.corpus import (
    adjudicate, canonical, digest, frozen_evaluation, make_draft, validated_pairs, write_new,
)
from moderator import providers


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)

    def command(name):
        tool = sub.add_parser(name)
        tool.add_argument("--out", type=Path, required=True)
        return tool

    collect = command("collect")
    collect.add_argument("url")
    collect.add_argument("--receipts", type=Path, required=True)
    draft = command("draft")
    draft.add_argument("cases", type=Path)
    draft.add_argument("--case", required=True)
    draft.add_argument("--evidence", required=True)
    draft.add_argument("--field", required=True)
    draft.add_argument("--relation", choices=("mudanca", "invariancia"), required=True)
    generation = draft.add_mutually_exclusive_group(required=True)
    generation.add_argument("--value", help="Substituição explícita, codificada como JSON.")
    generation.add_argument("--baseten-model")
    draft.add_argument("--receipts", type=Path)
    review = command("adjudicate")
    review.add_argument("draft", type=Path)
    review.add_argument("review", type=Path)
    lock = command("freeze")
    lock.add_argument("evaluation", type=Path)
    grade = command("whitecircle")
    grade.add_argument("dataset", type=Path)
    grade.add_argument("--case", required=True)
    grade.add_argument("answer", type=Path)
    grade.add_argument("--environment", required=True)
    grade.add_argument("--policy", required=True)
    grade.add_argument("--expected-flagged", choices=("true", "false"), required=True,
                       help="Veredito da revisão independente para essa política.")
    grade.add_argument("--region", choices=("us", "eu"), default="us")
    grade.add_argument("--receipts", type=Path, required=True)
    return parser


def where_case(path, key):
    cases = read_cases([path])
    validated_pairs(cases)
    matches = [case for case in cases if case["id"] == key]
    if len(matches) != 1:
        raise ValueError("Caso ausente.")
    return matches[0]


def main():
    parser = arguments()
    args = parser.parse_args()
    if args.out.exists():
        parser.error("O destino já existe.")
    try:
        if args.operation == "collect":
            result = providers.firecrawl(args.receipts, args.url)
        elif args.operation == "draft":
            seed = where_case(args.cases, args.case)
            if args.baseten_model:
                if not args.receipts:
                    parser.error("--receipts é necessário para uma chamada externa.")
                result = providers.baseten(args.receipts, seed, args.evidence, args.field, args.relation,
                                           args.baseten_model)
            else:
                result = make_draft(seed, args.evidence, args.field, json.loads(args.value), args.relation, "manual")
        elif args.operation == "adjudicate":
            rows = adjudicate(json.loads(args.draft.read_bytes()), json.loads(args.review.read_bytes()))
            write_new(args.out, b"".join(canonical(row) + b"\n" for row in rows))
            return
        elif args.operation == "freeze":
            if args.out.resolve().parent != args.evaluation.resolve().parent:
                parser.error("Grave o manifesto junto do dataset.")
            result = frozen_evaluation(args.evaluation)
        else:
            case = where_case(args.dataset, args.case)
            answer = json.loads(args.answer.read_bytes())
            receipt = providers.whitecircle(args.receipts, case, answer, args.environment, args.region)
            result = providers.calibration(receipt, args.policy, args.expected_flagged == "true")
        write_new(args.out, canonical(result) + b"\n")
        if args.operation == "draft":
            print("draft_sha256", digest(result))
    except (HTTPError, URLError) as exc:
        parser.exit(1, f"Fornecedor indisponível ({getattr(exc, 'code', type(exc).__name__)}).\n")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
