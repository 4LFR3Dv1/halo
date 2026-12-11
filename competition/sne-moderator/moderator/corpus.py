"""Versioned evidence pairs, adjudication and a frozen evaluation set."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from moderator.contract import read_cases, validate_answer


PROVENANCE_FIELDS = {"id", "url", "capturado_em", "receipt", "provenance", "content_sha256"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value):
    return sha256(canonical(value)).hexdigest()


def write_new(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
        temp.write(content)
    try:
        # Link the fully written file. A concurrent writer cannot replace a receipt.
        path.hardlink_to(temporary)
    finally:
        temporary.unlink()


def make_draft(seed, evidence_id, field, value, relation, generator):
    if relation not in {"mudanca", "invariancia"}:
        raise ValueError("Relação esperada inválida.")
    if not isinstance(generator, str) or not generator.strip():
        raise ValueError("Informe a origem da proposta.")
    if any(not isinstance(seed.get(key), str) or not seed[key].strip()
           for key in ("id", "incident", "repository")):
        raise ValueError("A evidência precisa de identidade, incidente e repositório.")
    if seed.get("split") not in {"train", "dev", "test"} or seed.get("visibility") not in {"public", "private"}:
        raise ValueError("Divisão ou visibilidade inválida.")
    if field in PROVENANCE_FIELDS:
        raise ValueError("A alteração deve recair sobre o conteúdo da evidência.")
    original = seed["input"]
    variant = deepcopy(original)
    matches = [entry for entry in variant["evidencias"] if entry["id"] == evidence_id]
    if len(matches) != 1 or field not in matches[0]:
        raise ValueError("Escolha um campo existente de uma única evidência.")
    before = matches[0][field]
    if type(before) not in (str, bool, int) or type(value) is not type(before) or value == before:
        raise ValueError("A variante exige um novo valor do mesmo tipo simples.")
    if isinstance(value, str) and (not value.strip() or len(value) > 6000):
        raise ValueError("Texto de substituição vazio ou muito longo.")
    matches[0][field] = value
    source = {key: seed[key] for key in ("id", "incident", "repository", "split", "visibility", "provenance", "input")}
    identity = digest([source["repository"], source["incident"], original, variant])
    return dict(pair_id=identity, seed=source, variant=variant, alteration=dict(
        evidence=evidence_id, field=field, previous=before, value=value),
        expected_relation=relation, generator=generator)


def adjudicate(draft, review):
    change = draft["alteration"]
    seed = draft["seed"]
    expected = make_draft(seed, change["evidence"], change["field"], change["value"],
                          draft["expected_relation"], draft["generator"])
    if expected != draft:
        raise ValueError("A proposta precisa mudar exatamente o campo registrado.")
    if review["draft_sha256"] != digest(draft):
        raise ValueError("A adjudicação se refere a outra versão da proposta.")
    reviewer = review["reviewer"]
    if not isinstance(reviewer, str) or not reviewer.strip() or reviewer == draft["generator"]:
        raise ValueError("Registre uma adjudicação independente da proposta.")
    left, right = review["base"], review["variant"]
    relation = "mudanca" if left["veredito"] != right["veredito"] else "invariancia"
    if relation != draft["expected_relation"]:
        raise ValueError("A proposta foi refutada pela adjudicação. Revise ou descarte o par.")
    provenance = seed["provenance"]
    result = []
    for arm, payload, gold in (("base", seed["input"], left), ("variant", draft["variant"], right)):
        validate_answer(gold, {item["id"] for item in payload["evidencias"]})
        record = {key: seed[key] for key in ("incident", "repository", "split", "visibility")}
        result.append(dict(record, id=f"{draft['pair_id']}-{arm}", input=payload, gold=gold,
                           provenance=provenance, pair=dict(id=draft["pair_id"], arm=arm, relation=relation),
                           adjudication=dict(reviewer=reviewer, draft_sha256=review["draft_sha256"])))
    return result


def validated_pairs(rows):
    groups = {}
    for row in rows:
        if "pair" in row:
            groups.setdefault(row["pair"]["id"], []).append(row)
    for group in groups.values():
        if len(group) != 2 or {row["pair"]["arm"] for row in group} != {"base", "variant"}:
            raise ValueError("Use os dois braços de cada par contrafactual.")
        left, right = sorted(group, key=lambda row: row["pair"]["arm"])
        if any(left[key] != right[key] for key in ("incident", "repository", "split", "visibility")):
            raise ValueError("Um par precisa permanecer no mesmo incidente e partição.")
        relation = "mudanca" if left["gold"]["veredito"] != right["gold"]["veredito"] else "invariancia"
        identity = digest([left["repository"], left["incident"], left["input"], right["input"]])
        if (left.get("adjudication") != right.get("adjudication")
                or any(row["pair"]["relation"] != relation or row["pair"]["id"] != identity
                       or not row.get("adjudication") for row in group)):
            raise ValueError("Relação ou adjudicação divergente no par.")
        altered = right["input"]
        original = deepcopy(left["input"])
        changes = []
        before, after = original["evidencias"], altered["evidencias"]
        if len(before) == len(after):
            for a, b in zip(before, after):
                changes.extend((a, k, v) for k, v in b.items() if k in a and a[k] != v)
        if len(changes) != 1:
            raise ValueError("Um par válido muda um único campo de conteúdo da evidência.")
        evidence, key, value = changes[0]
        if key in PROVENANCE_FIELDS or type(value) not in (str, bool, int) or type(value) is not type(evidence[key]):
            raise ValueError("Campo de conteúdo inválido no par.")
        evidence[key] = value
        if original != altered:
            raise ValueError("O par alterou o contexto da alegação ou a identidade da evidência.")
    return groups


def frozen_evaluation(path):
    raw = path.read_bytes()
    rows = read_cases([path])
    if not rows or any(row["split"] != "test" for row in rows):
        raise ValueError("O manifesto deve conter apenas o conjunto de teste.")
    pairs = validated_pairs(rows)
    return dict(version=1, dataset=path.name, sha256=sha256(raw).hexdigest(),
                cases=len(rows), pairs=len(pairs),
                repositories=sorted({row["repository"] for row in rows}))


def read_lock(path):
    locked = json.loads(path.read_bytes())
    name = locked["dataset"]
    if Path(name).name != name:
        raise ValueError("O dataset congelado deve ficar junto do manifesto.")
    dataset = path.with_name(name)
    if frozen_evaluation(dataset) != locked:
        raise ValueError("O conjunto de avaliação diverge do manifesto congelado.")
    return dataset
