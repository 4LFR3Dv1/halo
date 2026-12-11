"""Check E01 release candidates, archive receipts and export a qualification manifest."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import json
from pathlib import Path
import re

from moderator.contract import read_cases
from moderator.corpus import canonical, digest, read_lock, validated_pairs
from moderator.e01 import (
    GENERATOR, REVIEWER, blind_inputs, export_halo, jsonl, read_jsonl, require_public_payload, save,
)
from moderator.e01_semantic import compare
from moderator.e01_sources import EXCLUDED, LICENSES, sha
from moderator.providers import BASETEN

def exposure_check(row):
    source = row["provenance"]
    license_info = source["license"]
    if (row["visibility"] != "public" or row["repository"].lower() in EXCLUDED
            or license_info["spdx"] not in LICENSES or sha(license_info["text"].encode()) != license_info["sha256"]
            or source["repository"] != row["repository"] or not re.fullmatch(r"[\da-f]{40}", source["commit"])
            or sha(source["excerpt"].encode()) != source["excerpt_sha256"]
            or source["last_line"] - source["first_line"] + 1 != len(source["excerpt"].split("\n"))
            or not source["url"].startswith(f"https://github.com/{row['repository']}/blob/{source['commit']}/")):
        raise ValueError(f"Source or license chain failed: {row['id']}")
    require_public_payload([row["input"], row["gold"]])


def ledger(root, output):
    catalog = root / "baseten-models.json"
    models = json.loads(catalog.read_bytes())
    rates = {entry["id"]: entry["pricing"] for entry in models}
    save(output / "baseten-models.json", models)
    records = []
    for path in sorted((root / "receipts").glob("*.json")):
        receipt = json.loads(path.read_bytes())
        response = receipt["response"]
        usage = response["usage"]
        cost = (
            (usage["prompt_tokens"] - (cached := (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)))
            * Decimal(rates[response["model"]]["prompt"])
            + cached * Decimal(rates[response["model"]]["input_cache_read"])
            + usage["completion_tokens"] * Decimal(rates[response["model"]]["completion"])
            + Decimal(rates[response["model"]]["request"])
        )
        save(output / "receipts" / path.name, receipt)
        records.append(dict(id=receipt["id"], receipt_sha256=digest(receipt), at=receipt["at"],
                            returned_model=response["model"], model_revision=response.get("system_fingerprint"),
                            provider_request_id=response.get("id"), usage=usage, cost_usd=str(cost)))
    reservations = {p.stem for p in (root / "receipts").glob("*.submitted")}
    pending = sorted(reservations.difference(item["id"] for item in records))
    preflight = []
    for model in (GENERATOR, REVIEWER):
        payload = dict(model=model, messages=[dict(role="user", content="Return JSON with status equal to ok.")],
                       max_tokens=500, temperature=0, response_format={"type": "json_object"})
        receipt_id = digest([BASETEN, payload, None])
        path = root / "receipts" / f"{receipt_id}.json"
        if not path.is_file():
            raise ValueError(f"Missing live Baseten preflight: {model}")
        receipt = json.loads(path.read_bytes())
        if response_content(receipt) != {"status": "ok"}:
            raise ValueError(f"Baseten preflight did not confirm the expected response: {model}")
        save(output / "preflight" / f"{receipt_id}.request.json", payload)
        preflight.append(receipt_id)
    result = dict(currency="USD", tariff_url="https://inference.baseten.co/v1/models",
                  tariff_observed_at=datetime.fromtimestamp(catalog.stat().st_mtime, timezone.utc).isoformat(),
                  method="actual API token usage multiplied by observed tariff; no billing statement",
                  requests=records, preflight=preflight, unresolved_request_reservations=pending,
                  total_usd=str(sum(Decimal(row["cost_usd"]) for row in records)))
    save(output / "costs.json", result)
    return result


def archive_batches(root, output, selected):
    decisions = {}
    sources = {}
    for batch in sorted((root / "batches").iterdir()):
        decision_file = batch / "decisions.json"
        if not decision_file.exists():
            continue
        artifacts = {}
        for path in sorted(batch.glob("*.json")):
            obj = json.loads(path.read_bytes())
            artifacts[path.name] = obj
            if path.name.endswith(".receipt.json"):
                req = json.loads(path.with_name(path.name.replace(".receipt.", ".request.")).read_bytes())
                if digest([BASETEN, req, None]) != obj["id"]:
                    raise ValueError(f"Request does not match provider receipt: {path}")
            save(output / "batches" / batch.name / path.name, obj)
        drafts = artifacts["drafts.json"]
        blind, tokens = blind_inputs(drafts)
        for index, row in enumerate(artifacts["decisions.json"]):
            decision_sha = row["decision_sha256"]
            draft = drafts[index]
            genesis = draft["generator"].rsplit(":", 1)[1]
            review_id = row["review"]["reviewer"].rsplit(":", 1)[1]
            generation = find_receipt(artifacts, "generation", genesis)
            reviewer = find_receipt(artifacts, "review", review_id)
            req = artifacts[reviewer.replace(".receipt.", ".request.")]
            proposals = response_content(artifacts[generation])["propostas"]
            verdicts = response_content(artifacts[reviewer])["revisoes"]
            if (digest({key: value for key, value in row.items() if key != "decision_sha256"}) != decision_sha
                    or digest(row["review"]) != row["review_sha256"]
                    or digest(draft) != row["review"]["draft_sha256"]
                    or proposals[row["seed"]] != draft["alteration"]["value"]
                    or json.loads(req["messages"][1]["content"]) != blind
                    or any(row["tokens"][arm] != tokens[index, arm] or verdicts[tokens[index, arm]] != row["review"][arm]
                           for arm in ("base", "variant"))):
                raise ValueError(f"Invalid adjudication hash: {batch.name}")
            decisions[decision_sha] = row
            sources[row["seed"]] = draft["seed"]
    for row in selected:
        proof = row["adjudication"]
        decision = decisions[proof["decision_sha256"]]
        if (decision["decision"] != "accepted" or decision["pair_id"] != row["pair"]["id"]
                or decision["review_sha256"] != proof["review_sha256"]
                or decision["review"]["draft_sha256"] != proof["draft_sha256"]
                or decision["review"][row["pair"]["arm"]] != row["gold"]):
            raise ValueError(f"Dataset decision differs from audit: {row['id']}")
    return [row for row in decisions.values() if row["decision"] == "human_review"], sources


def find_receipt(artifacts, phase, receipt_id):
    return next(name for name, item in artifacts.items()
                if name.startswith(phase) and name.endswith(".receipt.json") and item["id"] == receipt_id)


def response_content(receipt):
    return json.loads(receipt["response"]["choices"][0]["message"]["content"])


def choose_training(groups, design, pair_count, exclusions):
    candidates = [group for group in groups.values() if group[0]["split"] == "train"]
    # Prefer documented incidents and multiple evidence records, then the preregistered order.
    order = {seed: index for index, seed in enumerate(design)}
    candidates.sort(key=lambda group: (
        not bool(design[group[0]["incident"].split("/")[-1]].get("public_incident")),
        not any(row["gold"]["veredito"] == "evidencia_desatualizada" for row in group),
        -len(group[0]["input"]["evidencias"]),
        order[group[0]["incident"].split("/")[-1]]))
    selected = []
    counts = Counter()
    excluded = 0
    for group in candidates:
        relation = group[0]["pair"]["relation"]
        seed = group[0]["incident"].split("/")[-1]
        if seed in exclusions:
            excluded += 1
        elif counts[relation] < pair_count // 2:
            selected.extend(group)
            counts[relation] += 1
    return selected, len(candidates) - len(selected) // 2 - excluded, excluded


def provenance_overlap(rows):
    seen = {}
    for row in rows:
        source = row.get("provenance", {})
        values = []
        def fingerprints(item):
            if isinstance(item, dict):
                for key, value in item.items():
                    if key == "license":
                        continue
                    if isinstance(value, str) and (key == "url" or key.endswith("_sha256") or key == "blob_sha"):
                        values.append(value)
                    elif isinstance(value, (dict, list)):
                        fingerprints(value)
            elif isinstance(item, list):
                for child in item:
                    fingerprints(child)

        fingerprints(source)
        for evidence in row["input"]["evidencias"]:
            values.extend(str(evidence[key]) for key in ("content_sha256", "url") if evidence.get(key))
        for token in values:
            token = token.split("#", 1)[0]
            if seen.setdefault(token, row["split"]) != row["split"]:
                raise ValueError("Source provenance shared across partitions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/e01"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private-dev", type=Path, required=True)
    parser.add_argument("--evaluation-lock", type=Path, default=Path("data/gibench-v1.lock.json"))
    parser.add_argument("--pair-count", type=int, default=32)
    parser.add_argument("--selection-exclusions", type=Path, default=Path("data/e01/selection-exclusions.json"))
    parser.add_argument("--semantic-decisions", type=Path, default=Path("data/e01/semantic-decisions.json"))
    parser.add_argument("--firecrawl-receipt", type=Path, default=Path("data/e01/firecrawl-mcp-receipt.json"))
    args = parser.parse_args()
    if args.pair_count <= 0 or args.pair_count % 2:
        parser.error("--pair-count deve ser par e positivo.")
    root, output = args.root, args.output
    files = sorted((root / "batches").glob("*/adjudicated.jsonl"))
    private = read_cases([args.private_dev])
    if not private or any(row["visibility"] != "private" or row["split"] != "dev" for row in private):
        raise ValueError("Factory development records must remain private and local.")
    evaluation = read_lock(args.evaluation_lock)
    rows = read_cases([*files, args.private_dev, evaluation])
    groups = validated_pairs(rows)
    public = [row for row in rows if row["split"] != "test" and row["visibility"] == "public"]
    for row in public:
        exposure_check(row)
    provenance_overlap(rows)
    design = {row["id"]: row for row in read_jsonl(Path("data/e01/design.jsonl"))}
    exclusions = json.loads(args.selection_exclusions.read_bytes()) if args.selection_exclusions.is_file() else {}
    train, reserves, excluded = choose_training(groups, design, args.pair_count, exclusions)
    dev = [row for row in public if row["split"] == "dev"]
    audit = output / "audit"
    triage, collected = archive_batches(root, audit, public)
    costs = ledger(root, audit)
    if args.firecrawl_receipt.is_file():
        save(audit / "firecrawl-mcp-receipt.json", json.loads(args.firecrawl_receipt.read_bytes()))
    save(output / "human-review.json", triage)
    jsonl(output / "train.jsonl", train)
    jsonl(output / "dev.jsonl", dev)
    if train:
        export_halo(output / "halo-train.jsonl", train)
    included = {row["incident"] for row in [*train, *dev]}
    diverged = {row["seed"] for row in triage}
    source_inventory = {}
    for seed, row in collected.items():
        incident = row["incident"]
        if seed in exclusions:
            disposition = "excluded_similarity"
        elif seed in diverged:
            disposition = "human_review"
        elif incident in included:
            disposition = "released"
        else:
            disposition = "accepted_reserve"
        source_inventory[incident] = dict(row["provenance"], competence=design[seed]["skill"],
                                          upstream_incident=design[seed].get("public_incident"),
                                          split=row["split"], disposition=disposition)
    save(output / "sources.json", source_inventory)
    semantic = compare(root / "embedding-model", [*train, *dev, *private, *read_cases([evaluation])])
    save(output / "semantic-audit.json", semantic)
    if exclusions:
        save(output / "selection-exclusions.json", exclusions)
    adjudicated = (json.loads(args.semantic_decisions.read_bytes())
                   if args.semantic_decisions.is_file() else {})
    if adjudicated:
        save(output / "semantic-decisions.json", adjudicated)
    identities = {row["id"]: (row["incident"].split("/")[-1], row["pair"]["id"]) for row in train}
    remaining = []
    for view, dimensions in semantic["views"].items():
        for group, value in dimensions.items():
            for flag in value["flagged"]:
                accepted = False
                if view == "claim" and group == "train/train":
                    seeds, pair_fingerprints = zip(*sorted(identities[case] for case in flag["cases"]))
                    resolution = adjudicated.get("|".join(seeds), {})
                    accepted = (resolution.get("decision") == "distinct"
                                and resolution.get("pair_sha256") == list(pair_fingerprints)
                                and bool(resolution.get("reason")))
                if not accepted:
                    remaining.append(dict(view=view, group=group, **flag))
    save(output / "semantic-unresolved.json", remaining)
    train_pairs = list(validated_pairs(train).values())
    relations = dict(Counter(group[0]["pair"]["relation"] for group in train_pairs))
    expected = {name: args.pair_count//2 for name in ("mudanca", "invariancia")}
    checks = dict(cardinality=len(train) == args.pair_count*2, pair_balance=relations == expected,
                  dev_independent=len(dev) >= 8, frozen_GIBench_v1=True, license_and_privacy=True,
                  disjoint_repositories_incidents_provenance=True,
                  semantic=not remaining,
                  receipts_complete=not costs["unresolved_request_reservations"])
    artifacts = {str(path.relative_to(output).as_posix()): sha(path.read_bytes())
                 for path in sorted(output.rglob("*")) if path.is_file() and path.name != "manifest.json"}
    summary = dict(experiment="SM-E01", status="qualified" if all(checks.values()) else "review_required",
                   validation=checks, train_cases=len(train), train_pairs=len(train_pairs),
                   train_label_counts=dict(Counter(row["gold"]["veredito"] for row in train)),
                   train_repositories=sorted({row["repository"] for row in train}),
                   train_relations=relations, public_dev_cases=len(dev), local_private_dev_cases=len(private),
                   evaluation_sha256=sha(evaluation.read_bytes()), human_review_pairs=len(triage),
                   accepted_reserve_pairs=reserves, excluded_similarity_pairs=excluded,
                   provider_requests=len(costs["requests"]), provider_usage_priced_usd=costs["total_usd"],
                   excluded_training_repositories=sorted(EXCLUDED), artifacts_sha256=artifacts)
    save(output / "manifest.json", summary)
    print(summary["status"], summary["train_cases"], summary["train_relations"], flush=True)


if __name__ == "__main__":
    main()
