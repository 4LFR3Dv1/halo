"""Run an evaluation with a frozen set of inputs and record the backend."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from moderator.contract import messages, metrics, read_cases, response_score
from moderator.corpus import read_lock, validated_pairs


ROUTER = "https://router.huggingface.co/v1/chat/completions"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def run(cases, model, send):
    groups = validated_pairs(cases)
    rows = []
    for case in cases:
        payload = dict(model=model, messages=messages(case), max_tokens=1600,
                       temperature=0, reasoning_effort="low")
        start = time.monotonic()
        result = send(payload)
        content = result["choices"][0]["message"].get("content") or ""
        try:
            answer = json.loads(content)
        except ValueError:
            answer = None
        fingerprint = sha256(json.dumps(payload["messages"], sort_keys=True).encode()).hexdigest()
        rows.append(dict(id=case["id"], input_sha256=fingerprint, model=result.get("model"),
                         **response_score(case, answer), latency_seconds=time.monotonic()-start,
                         usage=result.get("usage"), provider_request_id=result.get("id"),
                         answer=answer, raw_output=content if answer is None else None))
    by_id = {row["id"]: row for row in rows}
    pair_result = {}
    for relation in ("mudanca", "invariancia"):
        view = [[by_id[case["id"]] for case in group]
                for group in groups.values() if group[0]["pair"]["relation"] == relation]
        pair_result[relation] = dict(
            pairs=len(view),
            both_verdicts_correct=sum(all(row["predicted"] == row["gold"] for row in group) for group in view),
            both_grounded_correct=sum(all(row["predicted"] == row["gold"] and row["grounded"]
                                          for row in group) for group in view))
    return dict(metrics=metrics(rows), pairs=pair_result, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--backend", choices=("hf", "local"), required=True)
    parser.add_argument("--local-port", type=int, default=8000)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--evaluation-lock", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    paths = args.cases
    if args.evaluation_lock:
        evaluation = read_lock(args.evaluation_lock)
        paths = [path for path in paths if path.resolve() != evaluation.resolve()] + [evaluation]
    cases = [case for case in read_cases(paths) if case["split"] == args.split]
    if args.evaluation_lock and args.split == "test" and len(cases) != len(read_cases([evaluation])):
        parser.error("A avaliação congelada precisa rodar sozinha.")
    if not cases:
        parser.error("Divisão sem casos.")
    if args.backend == "hf":
        if any(case.get("visibility") != "public" for case in cases):
            parser.error("Use o backend local para os casos privados da Factory.")
        token = os.environ.get("HF_TOKEN")
        if not token:
            parser.error("HF_TOKEN ausente no processo.")
        endpoint = ROUTER
        headers = {"Authorization": "Bearer " + token}
    else:
        endpoint = f"http://127.0.0.1:{args.local_port}/v1/chat/completions"
        headers = {}
    headers["Content-Type"] = "application/json"
    opener = build_opener(NoRedirect())

    def send(payload):
        request = Request(endpoint, data=json.dumps(payload).encode(), headers=headers)
        with opener.open(request, timeout=90) as response:
            return json.load(response)

    if args.out.exists():
        parser.error("Já existe resultado neste caminho.")
    try:
        report = run(cases, args.model, send)
    except (HTTPError, URLError, TimeoutError) as exc:
        status = getattr(exc, "code", type(exc).__name__)
        sys.exit(f"Inferência interrompida ({status}).")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(dict(backend=args.backend, requested_model=args.model, split=args.split, **report),
                  handle, ensure_ascii=False, indent=2)
    print(json.dumps(report["metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
