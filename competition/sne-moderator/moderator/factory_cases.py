"""Compile the reviewed #205 and #208 cases into a private development set."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


POLICY = {
    "revisão": "O recibo vincula a execução ao head da contribuição e ao candidato testado.",
    "escopo": "Um teste nominal sustenta o cenário executado.",
    "integração": "O snapshot do GitHub carrega o estado de integração de cada PR.",
    "equivalência": "Um achado é identificado pela discussão de origem e revisão aplicável. Patches iguais são evidência de equivalência textual."
}


def build(factory, github, sources):
    pulls = {row["number"]: row for row in github["records"]}
    records = []
    project = github["repository"]

    def case(incident, suffix, revision, claim, policy, evidence, verdict, refs, rationale):
        records.append(dict(
            id=f"creact-{incident}-{suffix}", repository=project, incident=f"{project}#{incident}",
            split="dev", visibility="private", provenance=sources,
            input=dict(alegacao=claim, politica=POLICY[policy], revisao=revision, evidencias=evidence),
            gold=dict(veredito=verdict, evidencias=refs, justificativa=rationale)))

    repairs = [pulls[n] for n in (207, 209, 210, 211)]
    rendered = [row["patches"] for row in repairs]
    if not all(patches and all(patches.values()) for patches in rendered):
        raise ValueError("A API não retornou todos os patches necessários.")
    if not rendered[0] == rendered[2] == rendered[3] or rendered[0] == rendered[1]:
        raise ValueError("O estado atual dos patches diverge do caso revisado. Adjudique o novo snapshot.")
    revision = {str(row["number"]): row["head"] for row in repairs}
    patches = [dict(id=f"diff-{row['number']}", url=row["url"], head=row["head"], base=row["base"],
                    capturado_em=row["captured_at"], patches=row["patches"]) for row in repairs]
    case(205, "patches-iguais", revision, "A API mostra patches iguais de #207, #210 e #211.",
         "equivalência", patches, "sustentada", ["diff-207", "diff-210", "diff-211"],
         "Os três PRs têm os mesmos caminhos e os mesmos hashes dos patches retornados.")
    case(205, "quatro-patches", revision, "Os quatro PRs exibem patches idênticos.",
         "equivalência", patches, "contradita", ["diff-207", "diff-209"],
         "O #209 e o #207 têm conjuntos de patches diferentes. Esse par refuta a igualdade dos quatro.")
    records[-1]["equivalent_evidence_sets"] = [
        ["diff-209", "diff-210"], ["diff-209", "diff-211"], [patch["id"] for patch in patches]]
    case(205, "mesmo-achado", revision, "Os PRs #207, #210 e #211 tratam do mesmo achado nominal.",
         "equivalência", patches, "evidencia_insuficiente", ["diff-207", "diff-210", "diff-211"],
         "Os patches coincidem. Faltam os identificadores das discussões e a revisão aplicável de cada achado.")

    states = [dict(id=f"pr-{row['number']}", url=row["url"], estado=row["state"],
                   integrado_em=row["merged_at"], capturado_em=row["captured_at"]) for row in repairs]
    if any(row["estado"] != "open" or row["integrado_em"] for row in states):
        raise ValueError("A situação de integração mudou desde a adjudicação.")
    case(205, "publicacao", revision, "Existe ao menos um PR de correção integrado entre os quatro neste snapshot.",
         "integração", states, "contradita", [row["id"] for row in states],
         "O snapshot do GitHub registra os quatro PRs abertos e sem integração.")

    old_runs = [run for run in factory["ci"] if run["ref"] == "refs/pull/207/head"]
    if len(old_runs) != 1 or old_runs[0]["sha"] == pulls[207]["head"]:
        raise ValueError("Os recibos de CI de #207 mudaram desde a adjudicação.")
    ci = dict(id="ci-207", **old_runs[0], capturado_em=factory["captured_at"])
    case(205, "recibo-anterior", pulls[207]["head"],
         "O recibo indicado comprova a aprovação do head atual do PR #207.", "revisão", [ci],
         "evidencia_desatualizada", ["ci-207"], "O SHA do recibo pertence a outra revisão do mesmo PR.")

    nominal = {}
    for row in factory["nominal"]:
        if row["closed"] and row["n"] == 208 and row["head"] == pulls[208]["head"]:
            nominal[row["digest"][:12]] = row
    required = {"2f3efaaef5dd", "60d1c117e113"}
    if set(nominal) != required:
        raise ValueError("A revisão ou os recibos fechados da #208 precisam de nova adjudicação.")
    guide = dict(id="nominal-guia", **nominal["2f3efaaef5dd"], capturado_em=factory["captured_at"])
    link = dict(id="nominal-link", **nominal["60d1c117e113"], capturado_em=factory["captured_at"])
    case(208, "pergunta-contextual", pulls[208]["head"],
         "No cenário nominal de instalação seguido de «E como?», o endereço do guia chegou às instruções do modelo.",
         "escopo", [guide, link], "sustentada", ["nominal-guia"],
         "O recibo registra o cenário de duas mensagens e a presença do endereço nas instruções.")
    case(208, "pergunta-generalizada", pulls[208]["head"],
         "Toda pergunta curta de continuidade recebe o guia correto, qualquer que seja o assunto anterior.",
         "escopo", [guide, link], "evidencia_insuficiente", ["nominal-guia"],
         "O recibo verifica apenas continuidade no cenário de instalação do Creact Code.")
    case(208, "link-apos-exclusao", pulls[208]["head"],
         "No teste nominal, apagar a branch da PR fez o link do changelog perder o destino.",
         "escopo", [guide, link], "contradita", ["nominal-link"],
         "O recibo registra que o link continuou a apontar para o commit integrado pela tag.")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", type=Path, required=True)
    parser.add_argument("--github", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    factory, github = args.factory.read_bytes(), args.github.read_bytes()
    provenance = dict(factory_sha256=sha256(factory).hexdigest(), github_sha256=sha256(github).hexdigest())
    rows = build(json.loads(factory), json.loads(github), provenance)
    if not args.out.resolve().is_relative_to((Path.cwd() / "data/private").resolve()):
        parser.error("Casos internos devem ficar em data/private/.")
    with args.out.open("x", encoding="utf-8") as handle:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=handle)
    print(f"{len(rows)} casos · {len(set(row['incident'] for row in rows))} incidentes")


if __name__ == "__main__":
    main()
