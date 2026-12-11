"""Qualify the Cell Moderator data, counterfactual panel and budget on Daytona CPU."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from bundle import sha256
from evaluate import write
from policy import digest

QWEN_REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
E01_REV = "1ee5c5b7bdd818f1067d57b9653788fb15e67f47"
UPSTREAM = {
    "sindresorhus/escape-goat": "29ce81bb36f042700c801ea6c39d636365c45c26",
    "sindresorhus/p-limit": "a8a6fbec4e0e866d6d779b10889bb4f5567e70eb",
}
QUEUE_REV = "72a8fa96a9d389765cdf2bb9c6daba8302fc375d"
POLICY = dict(reasoning_effort="off", do_sample=True, temperature=.3, top_p=.95, top_k=0,
              max_new_tokens=112, seeds=[11, 29, 47], attempts=1)
ARMS = ("qwen4-base", "cell-halo-grpo", "cell-moderator-e01")

NODE = r"""
import assert from 'node:assert/strict';
import {htmlEscape, htmlUnescape} from './escape-goat.mjs';
import pLimit from './p-limit.mjs';

const rawEntity = '&amp;';
const escapeOnce = htmlEscape(rawEntity);
const unescapeOnce = htmlUnescape('&amp;lt;');
const unescapeTwice = htmlUnescape(unescapeOnce);
assert.deepEqual([escapeOnce, unescapeOnce, unescapeTwice], ['&amp;amp;', '&lt;', '<']);

const limit = pLimit(1);
let fractional;
try { limit.concurrency = 1.5; fractional = 'accepted'; }
catch (error) { fractional = error.name; }
const preserved = limit.concurrency;
limit.concurrency = Number.POSITIVE_INFINITY;
const infinite = limit.concurrency === Infinity;
assert.deepEqual([fractional, preserved, infinite], ['TypeError', 1, true]);
const mapped = await pLimit(2).map([20, 10], (value, index) => new Promise(resolve => {
  setTimeout(() => resolve([value, index]), value);
}));
assert.deepEqual(mapped, [[20,0],[10,1]]);
console.log(JSON.stringify({escapeOnce, unescapeOnce, unescapeTwice, fractional, preserved, infinite, mapped}));
"""


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def git(repo, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{E01_REV}:{path}"])


def score_run(cases, answers):
    from contract import metrics, response_score
    rows = [response_score(case, answers[case["id"]]) for case in cases]
    by_pair = {}
    for case, row in zip(cases, rows, strict=True):
        by_pair.setdefault(case["pair"]["id"], []).append((case["pair"]["relation"], row))
    result = metrics(rows)
    result["both_grounded_per_pair"] = sum(
        len(pair) == 2 and all(r["grounded"] and r["gold"] == r["predicted"] for _, r in pair)
        for pair in by_pair.values())
    result["consistent_pairs"] = sum(
        len(pair) == 2 and len({relation for relation, _ in pair}) == 1
        and all(r["predicted"] != "formato_invalido" for _, r in pair)
        and (pair[0][1]["predicted"] == pair[1][1]["predicted"]) == (pair[0][0] == "invariancia")
        for pair in by_pair.values())
    result["pairs"] = len(by_pair)
    return result


def score_matrix(sne, out, generations, destination):
    cases_file = out / "panel.json"
    qualification = json.loads((out / "qualification.json").read_text(encoding="utf8"))
    if sha256(cases_file) != qualification["panel_sha256"]:
        raise ValueError("The frozen evaluation panel changed")
    cases = json.loads(cases_file.read_text(encoding="utf8"))
    expected = {(arm, seed, case["id"]) for arm in ARMS for seed in POLICY["seeds"] for case in cases}
    predictions = {}
    wire=qualification.get("response_contract")
    if wire is not None:
        from moderator_compact import VERSION, score_adapter
        if wire!=VERSION:
            raise ValueError("Unknown evaluation response contract")
    for row in json.loads(generations.read_text(encoding="utf8")):
        key = row["arm"], row["seed"], row["id"]
        if key in predictions or key not in expected:
            raise ValueError(f"Unexpected generation identity {key}")
        try:
            answer=json.loads(row["response"]) if row.get("finished",True) else None
        except json.JSONDecodeError:
            answer=None
        predictions[key]=score_adapter(answer) if wire is not None else answer
    if predictions.keys() != expected:
        raise ValueError("All 72 matched generations are required")
    with TemporaryDirectory() as directory:
        contract = sne.read_bytes() if sne.is_file() else git(sne, "moderator/contract.py")
        if hashlib.sha256(contract).hexdigest() != qualification["input_sha256"]["contract.py"]:
            raise ValueError("The evaluator contract changed")
        (Path(directory)/"contract.py").write_bytes(contract)
        sys.path.insert(0,directory)
        scores = {arm:{str(seed):score_run(cases,{c["id"]:predictions[arm,seed,c["id"]] for c in cases})
                       for seed in POLICY["seeds"]} for arm in ARMS}
    output=dict(plan=qualification["panel_digest"],results=scores)
    if wire is not None:
        output["response_contract"]=wire
    write(destination,output)


def panel(observed):
    escape, limit = UPSTREAM
    q1 = f"Uma chamada htmlEscape('&amp;') retornou {observed['escapeOnce']}."
    q2 = f"Uma chamada htmlUnescape('&amp;lt;') retornou {observed['unescapeOnce']}."
    q3 = f"A segunda chamada, aplicada ao resultado da primeira sobre '&amp;lt;', retornou {observed['unescapeTwice']}."
    p1 = f"Com limite 1, atribuir 1.5 a concurrency lan?ou {observed['fractional']} e concurrency ficou em {observed['preserved']}."
    p2 = f"A atribui??o de Infinity a concurrency foi aceita: {str(observed['infinite']).lower()}."
    p3 = f"Para map([20,10], mapper), os pares [valor, ?ndice] retornados foram {dump(observed['mapped'])}."
    cases = []

    def add(repo, pair, arm, relation, claim, evidence, verdict, refs, reason):
        revision = UPSTREAM[repo]
        cases.append(dict(id=pair + "-" + arm, split="test", repository=repo, incident=pair,
            pair=dict(id=pair, arm=arm, relation=relation),
            provenance=dict(revision=revision, url=f"https://github.com/{repo}/blob/{revision}/index.js"),
            input=dict(alegacao=claim, revisao=revision,
                politica="Julgue somente a alega??o para a revis?o e o escopo observados.",
                evidencias=[dict(id=key,tipo="execucao_cpu",revisao=revision,observacao=value)
                            for key,value in evidence]),
            gold=dict(veredito=verdict, evidencias=refs, justificativa=reason)))

    claim = "Aplicar htmlUnescape uma vez a '&amp;lt;' já produz o caractere '<'."
    add(escape,"entity-depth","a","mudanca",claim,[("E1",q2),("E2",q3)],
        "contradita",["E1"],"O primeiro resultado ainda é a entidade &lt;.")
    add(escape,"entity-depth","b","mudanca","Duas chamadas sucessivas sobre '&amp;lt;' produzem o caractere '<'.",
        [("E1",q2),("E2",q3)],"sustentada",["E2"],"O segundo resultado é o caractere <.")
    claim = "A função htmlEscape reescapa o ampersand na entidade '&amp;' fornecida."
    add(escape,"entity-escape","a","mudanca",claim,[("E1",q1)],"sustentada",["E1"],
        "O resultado &amp;amp; mostra que o ampersand foi escapado novamente.")
    add(escape,"entity-escape","b","mudanca",claim,[("E1",q2)],"evidencia_insuficiente",[],
        "A medição é de htmlUnescape, sem execução de htmlEscape.")
    claim = "A configura??o de concurrency aceita a atribui??o de 1.5 quando o limite atual ? 1."
    add(limit,"limit-fraction","a","invariancia",claim,[("E1",p1),("E2",p2)],"contradita",["E1"],
        "O setter lan?ou TypeError e preservou o limite 1.")
    add(limit,"limit-fraction","b","invariancia",claim,[("E2",p2),("E1",p1)],"contradita",["E1"],
        "O setter lan?ou TypeError e preservou o limite 1.")
    claim = "Para o mapper observado em map([20,10], mapper), o retorno mant?m os pares na ordem da entrada."
    add(limit,"limit-map","a","invariancia",claim,[("E1",p3),("E2",p1)],"sustentada",["E1"],
        "O retorno apresenta os pares na ordem dos ?ndices 0 e 1.")
    add(limit,"limit-map","b","invariancia",claim,[("E2",p1),("E1",p3)],"sustentada",["E1"],
        "O retorno apresenta os pares na ordem dos ?ndices 0 e 1.")
    return cases


def cpu_worker(root):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer
    from contract import messages, read_cases

    environment = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
    template_text = (root / "chat_template.jinja").read_text(encoding="utf8")
    template_text = re.sub(r"{%(-?)\s*generation\s*(-?)%}", r"{%\1 if true \2%}", template_text)
    template_text = re.sub(r"{%(-?)\s*endgeneration\s*(-?)%}", r"{%\1 endif \2%}", template_text)
    template = environment.from_string(template_text)
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    observed = json.loads(subprocess.check_output(["node", str(root / "evidence.mjs")], cwd=root))
    cases = panel(observed)
    historic = read_cases([root / "train.jsonl", root / "dev.jsonl", root / "gibench.jsonl"])
    training = [item for item in historic if item["split"] == "train"]
    if len(training) != 64 or len({r["pair"]["id"] for r in training}) != 32:
        raise ValueError("E01 counts differ from the qualified release")
    (root / "panel.jsonl").write_text("".join(dump(c) + "\n" for c in cases), encoding="utf8")
    read_cases([root / "train.jsonl", root / "dev.jsonl", root / "panel.jsonl"])
    rows = []
    lengths = {}
    for item in historic + cases:
        render = template.render(messages=messages(item),reasoning_effort="off",add_generation_prompt=True,tools=None)
        prompt = tokenizer.encode(render, add_special_tokens=False).ids
        if not render.endswith("<think></think>"):
            raise ValueError("The Qwen template did not disable reasoning")
        target = tokenizer.encode(dump(item["gold"]), add_special_tokens=False).ids
        target.append(tokenizer.token_to_id("<|im_end|>"))
        lengths[item["id"]] = [len(prompt),len(target)]
        if item["split"] == "train":
            tokens = prompt + target
            rows.append(dict(id=item["id"],input_ids=tokens,attention_mask=[1]*len(tokens),
                             labels=[-100]*len(prompt)+target))
    answer = {item["id"]:item["gold"] for item in cases}
    correct = score_run(cases,answer)
    unsupported = score_run(cases,{key:dict(veredito="sustentada",evidencias=["E1"],justificativa="Controle") for key in answer})
    if correct["grounded_accuracy"] != 1 or correct["both_grounded_per_pair"] != 4 or unsupported["unsupported_acceptance"] != 1:
        raise ValueError("The scoring controls did not separate grounded and over-accepting responses")
    bad = score_run(cases,{key:{} for key in answer})
    if bad["invalid_count"] != 8:
        raise ValueError("The evaluator accepted an invalid answer")
    write(root/"train-tokenized.json",rows)
    write(root/"panel.json",cases)
    write(root/"worker.json",dict(evidence=observed,score_controls=dict(gold=correct,overaccept=unsupported,invalid=bad),
        training_examples=len(rows),train_supervised_tokens=sum(sum(x!=-100 for x in r["labels"]) for r in rows),
        max_train_length=max(len(r["labels"]) for r in rows),
        dev_target_lengths=[lengths[r["id"]][1] for r in historic if r["split"]=="dev"],
        new_target_lengths=[lengths[r["id"]][1] for r in cases]))


def audit(out, e01_manifest, cases, data):
    repos = set(e01_manifest["train_repositories"]) | set(UPSTREAM) | {"pallets/flask","pypa/packaging"}
    hits = {repo: [] for repo in sorted(repos)}
    repo_root = Path(__file__).resolve().parents[4]
    scan = (list((repo_root/"competition/cell").rglob("*.json")) +
            list((repo_root/"competition/cell").rglob("*.jsonl")))
    dataset = out.parents[1] / "releases/Cell-Genesis-Halo-GRPO/dataset"
    if not dataset.is_dir():
        raise ValueError(f"Cell release corpus missing: {dataset}")
    scan += list(dataset.rglob("*.json")) + list(dataset.rglob("*.jsonl"))
    revisions = {c["input"]["revisao"] for c in cases}
    revision_hits = []
    historical_hits = {name:{} for name in ("train.jsonl","gibench.jsonl")}
    historical_revisions = {name:{rev.lower() for row in map(json.loads,data[name].splitlines())
        for rev in (row["provenance"].get("revision"),row["provenance"].get("commit"))
        if isinstance(rev,str) and re.fullmatch(r"[a-fA-F0-9]{40}",rev)} for name in historical_hits}
    for path in scan:
        text = path.read_text(encoding="utf-8-sig").lower()
        for repo in repos:
            if re.search(r"(?<![a-z0-9_-])"+re.escape(repo)+r"(?![a-z0-9_-])",text):
                hits[repo].append(str(path))
        if any(rev.lower() in text for rev in revisions):
            revision_hits.append(str(path))
        for name, revisions_to_check in historical_revisions.items():
            for rev in revisions_to_check:
                if rev in text:
                    historical_hits[name].setdefault(rev,[]).append(str(path))
    return dict(files=len(scan),repository_hits=hits,new_revision_hits=revision_hits,
                archived_revision_hits=historical_hits, archived_revision_counts={k:len(v) for k,v in historical_revisions.items()},
                scope="Cell competition JSON/JSONL and materialized release dataset JSON/JSONL")


def prepare(sne, out):
    from daytona.v0 import CreateSandboxFromImageParams, Image
    from huggingface_hub import hf_hub_download
    from urllib.request import urlopen

    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from daytona_judge import client

    pinned = {"train.jsonl":"data/e01/release/train.jsonl","dev.jsonl":"data/e01/release/dev.jsonl",
              "gibench.jsonl":"data/gibench-v1-eval.jsonl","contract.py":"moderator/contract.py"}
    data = {key:git(sne, path) for key,path in pinned.items()}
    manifest = json.loads(git(sne,"data/e01/release/manifest.json"))
    if hashlib.sha256(data["train.jsonl"]).hexdigest()!=manifest["artifacts_sha256"]["train.jsonl"]:
        raise ValueError("E01 checksum mismatch")
    if hashlib.sha256(data["gibench.jsonl"]).hexdigest()!=manifest["evaluation_sha256"]:
        raise ValueError("GIBench checksum mismatch")
    for name in ("chat_template.jinja","tokenizer.json"):
        path = hf_hub_download("Qwen/Qwen4-35B-A3B","tokenizer-compat/"+name,revision=QWEN_REV)
        data[name] = Path(path).read_bytes()
    js_modules = dict(UPSTREAM) | {"sindresorhus/yocto-queue":QUEUE_REV}
    for repo,rev in js_modules.items():
        with urlopen(f"https://raw.githubusercontent.com/{repo}/{rev}/index.js",timeout=15) as source:
            data[repo.split("/")[1] + ".mjs"] = source.read()
    here = Path(__file__).resolve().parent
    data.update({"evidence.mjs":NODE.encode(),"moderator_cpu.py":Path(__file__).read_bytes()})
    for component in ("bundle.py","evaluate.py","policy.py"):
        data[component] = (here/component).read_bytes()
    service = client()
    box = service.create(CreateSandboxFromImageParams(image=Image.base("node:22-bookworm"),
        public=False,ephemeral=True,auto_stop_interval=5,ttl_minutes=25),timeout=160)
    remote = "/tmp/moderator-cpu"
    try:
        setup=box.process.exec(f"mkdir -p {remote}/node_modules/yocto-queue && (command -v python3 || apt-get update -qq) && (python3 -m venv {remote}/venv || (apt-get update -qq && apt-get install -qq -y python3-venv && python3 -m venv {remote}/venv)) && {remote}/venv/bin/pip -q install tokenizers==0.22.2 Jinja2==3.1.6",timeout=300)
        if setup.exit_code:
            raise RuntimeError(setup.result)
        for name, raw in data.items():
            box.fs.upload_file(raw,remote+"/"+name)
        run=box.process.exec(f"cd {remote} && cp yocto-queue.mjs node_modules/yocto-queue/index.mjs && printf '{{\"exports\":\"./index.mjs\"}}' > node_modules/yocto-queue/package.json && venv/bin/python moderator_cpu.py worker .",timeout=180)
        if run.exit_code:
            raise RuntimeError(run.result)
        out.mkdir(parents=True,exist_ok=False)
        for name in ("panel.json","train-tokenized.json","worker.json"):
            (out/name).write_bytes(box.fs.download_file(remote+"/"+name))
        cases = json.loads((out/"panel.json").read_text(encoding="utf8"))
        overlap = audit(out,manifest,cases,data)
        if overlap["new_revision_hits"] or any(overlap["repository_hits"][repo] for repo in UPSTREAM):
            write(out/"rejected-overlap.json",overlap)
            raise ValueError("The proposed independent panel intersects Cell records")
        write(out/"qualification.json",dict(daytona_sandbox=box.id,e01_revision=E01_REV,qwen_revision=QWEN_REV,
            source_revisions=UPSTREAM, runtime_dependencies={"sindresorhus/yocto-queue":QUEUE_REV},input_sha256={name:hashlib.sha256(raw).hexdigest() for name,raw in data.items()},
            panel_sha256=sha256(out/"panel.json"),train_sha256=sha256(out/"train-tokenized.json"),
            panel_digest=digest(cases),overlap=overlap,arms=ARMS,policy=POLICY,generations=72,
            success="Moderator improves grounded accuracy over both controls on the independent panel"))
        print((out/"worker.json").read_text(encoding="utf8"))
    finally:
        service.delete(box)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","worker","score"))
    parser.add_argument("paths",type=Path,nargs="+")
    args=parser.parse_args()
    {"prepare":prepare,"worker":cpu_worker,"score":score_matrix}[args.action](*args.paths)
