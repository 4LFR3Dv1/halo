"""Generate and adjudicate the public E01 counterfactuals in separate sessions."""

import argparse
import json
from pathlib import Path
import random
import re

from moderator.contract import LABELS, SYSTEM, validate_answer, read_cases, messages
from moderator.corpus import adjudicate, canonical, digest, make_draft, read_lock, validated_pairs, write_new
from moderator.e01_sources import EXCLUDED, LICENSES, git_blob, sha
from moderator.providers import BASETEN, request_receipt, required_env

GENERATOR = "openai/gpt-oss-120b"
REVIEWER = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B"
PRIVATE_ENTRY = re.compile(
    r"(?i)(?:sne-labs/creact|data/private|(?<![\w])[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    r"(?:gh[pousr]_|sk-(?:proj-)?|fc-)[a-zA-Z0-9_-]{18,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)
GEN_PROMPT = """Para cada cenário de teste de evidência, selecione uma alternativa textual
exatamente da lista oferecida. Mude só o campo indicado. Se a relação for mudanca, a alternativa
deve mudar o veredito da alegação. Se for invariancia, deve preservá-lo mesmo com mudança
substantiva da observação. Retorne JSON com chave propostas, um mapa de ID para string escolhida."""
REVIEW_PROMPT = SYSTEM + """
Você receberá um mapa de casos independentes identificados por tokens opacos.
Retorne um objeto JSON com a chave revisoes, mapeando cada token à resposta de três campos.
Se a própria redação for ambígua a ponto de não permitir adjudicação, use null para esse token.
Distinguir evidência insuficiente, que é um veredito válido, de ambiguidade da rubrica."""


def save(path, value):
    raw = canonical(value) + b"\n"
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Artifact changed: {path}")
    else:
        write_new(path, raw)


def jsonl(path, rows):
    raw = b"".join(canonical(row) + b"\n" for row in rows)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Artifact changed: {path}")
    else:
        write_new(path, raw)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def require_public_payload(payload):
    if PRIVATE_ENTRY.search(canonical(payload).decode()):
        raise ValueError("Credential, personal contact or private repository pattern in cloud payload.")


def compile_seed(design, inventory, source_root):
    repo, name = design["repo"], design["file"]
    source = inventory[repo][name]
    raw = (source_root / repo / "files" / name).read_bytes()
    if (repo.lower() in EXCLUDED or source["repository"] != repo or source["license"]["spdx"] not in LICENSES
            or sha(raw) != source["file_sha256"] or git_blob(raw) != source["blob_sha"]):
        raise ValueError(f"Source verification failed: {repo}/{name}")
    lines = raw.decode("utf-8-sig").splitlines()
    matches = [index for index, line in enumerate(lines) if design["anchor"] in line]
    if len(matches) != 1:
        raise ValueError(f"Source anchor must occur once: {design['id']} {matches}")
    start = matches[0]
    stop = start + design["lines"]
    if stop <= start or stop > len(lines):
        raise ValueError(f"Invalid excerpt line range: {design['id']}")
    excerpt = "\n".join(lines[start:stop])
    labels = design["labels"]
    field = design["field"]
    if (design["base"] not in labels or not set(labels.values()) <= set(LABELS)
            or not any(value != design["base"] and
                       (label != labels[design["base"]]) == (design["relation"] == "mudanca")
                       for value, label in labels.items())):
        raise ValueError(f"No valid designed contrast: {design['id']}")
    provenance = dict(source, excerpt=excerpt, excerpt_sha256=sha(excerpt.encode()),
                      first_line=start+1, last_line=stop, origin="GitHub API + commit-pinned raw",
                      scenario="synthetic; public documentation anchor",
                      cloud_eligibility="public permissive source and synthetic operational records")
    evidence = [dict(id="registro", tipo="observação do cenário", **{field: design["base"]}),
                dict(id="referencia", tipo="documentação pública", trecho=excerpt),
                *design.get("extra", [])]
    if design.get("document_last"):
        evidence.append(evidence.pop(1))
    payload = dict(alegacao=design["claim"], politica=design["policy"],
                   revisao=design.get("revision", source["commit"]), evidencias=evidence)
    return dict(id=design["id"], repository=repo, incident=f"{repo}#e01-scenario/{design['id']}",
                split=design.get("split", "train"), visibility="public", input=payload,
                provenance=provenance)


def call(root, batch, phase, model, system, inputs, *, attempt=0):
    filename = phase if not attempt else f"{phase}-{attempt}"
    payload = dict(model=model, temperature=0, max_tokens=5500,
                   response_format={"type":"json_object"}, messages=[
                       dict(role="system", content=system),
                       dict(role="user", content=canonical(inputs).decode())])
    require_public_payload(payload)
    save(batch / f"{filename}.request.json", payload)
    receipt = request_receipt(root / "receipts", BASETEN, payload, required_env("BASETEN_API_KEY"))
    save(batch / f"{filename}.receipt.json", receipt)
    result = receipt["response"]["choices"][0]["message"]
    return json.loads(result["content"]), receipt


def draft_batch(root, batch, designs, seeds, attempt):
    inputs = {}
    for design, seed in zip(designs, seeds):
        options = [item for item in design["labels"] if item != design["base"]]
        inputs[design["id"]] = dict(input=seed["input"], campo=design["field"],
                                   relacao=design["relation"], alternativas=options)
    result, receipt = call(root, batch, "generation", GENERATOR, GEN_PROMPT, inputs, attempt=attempt)
    proposals = result["propostas"]
    if set(proposals) != set(inputs):
        raise ValueError("Generation returned incorrect IDs.")
    drafts = []
    for design, seed in zip(designs, seeds):
        value = proposals[design["id"]]
        if value not in inputs[design["id"]]["alternativas"]:
            raise ValueError(f"Out-of-domain proposal: {design['id']}")
        drafts.append(make_draft(seed, "registro", design["field"], value, design["relation"],
                                 f"baseten:{receipt['response']['model']}:{receipt['id']}"))
    save(batch / "drafts.json", drafts)
    return drafts


def blind_inputs(drafts):
    shuffled = [(index, arm, draft["seed"]["input"] if arm == "base" else draft["variant"])
                for index, draft in enumerate(drafts) for arm in ("base", "variant")]
    random.Random(int(digest(drafts), 16)).shuffle(shuffled)
    inputs, lookup = {}, {}
    for position, (index, arm, payload) in enumerate(shuffled):
        token = f"c{position+1:02d}"
        inputs[token] = payload
        lookup[index, arm] = token
    return inputs, lookup


def review_batch(root, batch, designs, drafts, attempt):
    inputs, lookup = blind_inputs(drafts)
    result, receipt = call(root, batch, "review", REVIEWER, REVIEW_PROMPT, inputs, attempt=attempt)
    answers = result["revisoes"]
    if set(answers) != set(inputs):
        raise ValueError("Review returned incorrect IDs.")
    rows, ledger = [], []
    for index, (design, draft) in enumerate(zip(designs, drafts)):
        expected = {arm: design["labels"][value] for arm, value in
                    (("base", design["base"]), ("variant", draft["alteration"]["value"]))}
        review = dict(draft_sha256=digest(draft),
                      reviewer=f"baseten:{receipt['response']['model']}:{receipt['id']}")
        issues = []
        for arm in ("base", "variant"):
            token = lookup[index, arm]
            answer = answers[token]
            review[arm] = answer
            try:
                validate_answer(answer, {item["id"] for item in inputs[token]["evidencias"]})
                if answer["veredito"] != expected[arm]:
                    issues.append(f"{arm}: reviewer disagrees with deterministic rubric")
            except ValueError as exc:
                issues.append(f"{arm}: {exc}")
        cases = []
        if not issues:
            try:
                cases = adjudicate(draft, review)
            except ValueError as exc:
                issues.append(str(exc))
        decision = dict(seed=design["id"], pair_id=draft["pair_id"], review=review,
                        review_sha256=digest(review), tokens={arm: lookup[index, arm] for arm in review
                                                             if arm in ("base", "variant")},
                        deterministic_verdicts=expected, rubric_sha256=digest(design),
                        decision="human_review" if issues else "accepted", divergences=issues)
        ledger.append(decision | {"decision_sha256": digest(decision)})
        for case in cases:
            case["adjudication"].update(review_sha256=decision["review_sha256"],
                                        decision_sha256=digest(decision))
        rows.extend(cases)
    save(batch / "decisions.json", ledger)
    jsonl(batch / "adjudicated.jsonl", rows)
    return rows


def export_halo(path, rows):
    jsonl(path, [dict(messages=messages(case)+[dict(role="assistant", content=canonical(case["gold"]).decode())])
                 for case in rows if case["split"] == "train"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "review", "batch"))
    parser.add_argument("--root", type=Path, default=Path("runs/e01"))
    parser.add_argument("--design", type=Path, default=Path("data/e01/design.jsonl"))
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--attempt", type=int, default=0)
    args = parser.parse_args()
    if args.count not in range(1, 5) or args.start < 0:
        parser.error("Use batches of up to four pairs.")
    source_root = args.root / "sources"
    designs = read_jsonl(args.design)[args.start:args.start+args.count]
    if len(designs) != args.count:
        parser.error("The design does not contain this full batch.")
    batch = args.root / "batches" / f"{args.start:02d}-{args.start+args.count-1:02d}"
    if args.phase in {"generate", "batch"}:
        inventory = json.loads((args.inventory or source_root / "inventory.json").read_bytes())
        seeds = [compile_seed(design, inventory, source_root) for design in designs]
        drafts = draft_batch(args.root, batch, designs, seeds, args.attempt)
    if args.phase in {"review", "batch"}:
        drafts = json.loads((batch / "drafts.json").read_bytes())
        rows = review_batch(args.root, batch, designs, drafts, args.attempt)
        checked = read_cases([batch / "adjudicated.jsonl", read_lock(Path("data/gibench-v1.lock.json"))])
        validated_pairs(checked)
        if any(row["split"] == "train" for row in rows):
            export_halo(batch / "halo.jsonl", rows)
        print(f"{batch}: {len(rows)} adjudicated arms", flush=True)


if __name__ == "__main__":
    main()
