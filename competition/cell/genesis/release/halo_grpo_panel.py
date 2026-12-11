"""Freeze and grade six localized maintenance repairs in angus-c/just."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from bundle import read_json, sha256
from evaluate import extract, write
from policy import HALO_LOW_SEEDS, digest
from span_extract import CONTEXT_HEADER, INSTRUCTION, SPAN_MARKER, extract_span

REPO = "angus-c/just"
PINS = (
    ("06e0e7d5a0edf37bf6fa2d3d77c7849a5b880803", "object-is-empty", "cjs", "isEmpty",
     "Treat an object with own symbol properties as nonempty. Preserve the existing handling of all other input types."),
    ("1392dd774e0e1df864c57ae30897572a993ea7d9", "collection-clone", "js", "clone",
     "Support native Sets and Maps when cloning, at the top level and within an array or object. Copy the containers without cloning their entries. Preserve existing clone behavior for arrays, objects, functions, dates and regular expressions."),
    ("e028611f8b9c70cf0b4a50be5ba3fa5c6b82fe6d", "string-template", "js", "template",
     "Render an unresolved nested template variable as an empty string, even when an intermediate property is missing. Preserve substitution for existing properties and the existing syntax."),
    ("c366d3914429551f542131fed99792a2c8aaa025", "collection-compare", "js", "compare",
     "Treat primitive values as distinct from their boxed object counterparts in both argument orders. Preserve the existing structural comparisons."),
    ("a0f79db53d8f093e5c71b6d789839274a20f7994", "function-partial", "js", "partial",
     "Correct overflow arguments in partial application. Consume incoming arguments in order for undefined placeholders, then append only the unconsumed arguments."),
    ("6c782d90fc76adb75ebabee8f2b6a173841745ef",
     "number-is-prime", "js", "isPrime",
     "Correct primality detection for perfect squares, including when the only divisor encountered is the square root. Preserve the existing input handling."),
)

# A separate checker process owns the test files. The tested JS may only read files.
JUDGE = r"""
import json, os, pathlib, re, subprocess, sys
from zipfile import ZipFile

root = pathlib.Path("/tmp/cell-panel")
matrix = json.loads((root / "matrix.json").read_text())
with ZipFile(root / "fixtures.zip") as archive:
    archive.extractall(root)
rows = json.loads((root / "private.json").read_text())
for row in rows:
    loc = root / row["id"]
    name = loc / row["file"]
    for mode, body in [("reference", row["answer"]), ("previous", row["previous"])] + matrix.get(row["id"], []):
        name.write_text(row["before"] + body + row["after"], encoding="utf8")
        try:
            result = subprocess.run(["node", "--permission", "--allow-fs-read=" + str(root),
                    str(loc / row["test"])], cwd=loc, capture_output=True, text=True,
                    errors="replace", timeout=20, env={"PATH":os.environ["PATH"],"NODE_PATH":str(root/"node_modules")})
            totals = re.search(r"(?m)^# tests\s+(\d+)", result.stdout)
            passed = re.search(r"(?m)^# pass\s+(\d+)", result.stdout)
            outcome = {"rc":result.returncode, "tests":int(totals[1]) if totals else 0,
                       "passes":int(passed[1]) if passed else 0}
            if mode in ("reference","previous") and result.returncode != 0:
                outcome["error"] = result.stderr.splitlines()[-8:]
        except subprocess.TimeoutExpired:
            outcome = {"rc":124,"tests":0,"passes":0}
        print("CELL_SCORE", row["id"] + "/" + mode, json.dumps(outcome), flush=True)
"""


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def split_function(source, name):
    match = re.search(r"^function " + name + r"\(", source, re.MULTILINE)
    if not match:
        raise ValueError(f"Function {name} missing")
    end = re.search(r"^}\n", source[match.start():], re.MULTILINE)
    if not end:
        raise ValueError(f"Function {name} has no top-level close")
    stop = match.start() + end.end()
    return source[:match.start()], source[match.start():stop], source[stop:]


def build(repo, out):
    out.mkdir(parents=True, exist_ok=False)
    prompts = []
    rows = []
    with ZipFile(out / "fixtures.zip", "w", ZIP_DEFLATED) as z:
        for commit, package, ext, function, request in PINS:
            name = f"packages/{package}/index.{ext}"
            test = f"test/{package}/index.{ext}"
            parent = git(repo, "rev-parse", commit + "^").decode().strip()
            old = git(repo, "show", f"{parent}:{name}").decode()
            new = git(repo, "show", f"{commit}:{name}").decode()
            before, previous, after = split_function(old, function)
            _, answer, _ = split_function(new, function)
            if answer == previous:
                raise ValueError(f"Historical repair has no effect in {commit}")
            files = (name, test, f"packages/{package}/package.json", "test/util/test.js")
            for file in files:
                z.writestr(f"{commit}/{file}", git(repo, "show", f"{commit}:{file}"))
            prompt = (
                f"Maintain {REPO} in {name}. Request: {request}\n"
                f"The surrounding edits are already applied. Replace the marked region. Previous contents of that region:\n{previous}"
                f"{CONTEXT_HEADER}{before[-2200:]}{SPAN_MARKER}{after[:1600]}{INSTRUCTION}"
            )
            rows.append(dict(id=commit, parent=parent, file=name, test=test, before=before, after=after,
                             previous=previous, answer=answer))
            prompts.append(dict(id=commit, prompt=prompt))
        z.writestr("private.json", json.dumps(rows))
    write(out / "panel.json", dict(repo=REPO, fixture_sha256=sha256(out / "fixtures.zip"),
                                    extractor_sha256=extractor_sha256(), tasks=prompts))


def extractor_sha256():
    from hashlib import sha256 as hash_bytes

    path = Path(__file__).with_name("span_extract.py")
    return hash_bytes(path.read_text(encoding="utf8").encode()).hexdigest()


def judge(out, matrix):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from daytona_judge import client
    from daytona.v0 import CreateSandboxFromImageParams, Image

    plan = read_json(out / "panel.json")
    fixture = out / "fixtures.zip"
    if plan["fixture_sha256"] != sha256(fixture) or plan["extractor_sha256"] != extractor_sha256():
        raise ValueError("Frozen panel or extractor digest differs")
    daytona = client()
    box = daytona.create(CreateSandboxFromImageParams(
        image=Image.base("node:22-bookworm"), ephemeral=True, public=False,
        auto_stop_interval=5, ttl_minutes=20), timeout=180)
    try:
        setup = box.process.exec(
            "mkdir -p /tmp/cell-panel && cd /tmp/cell-panel && (command -v python3 || (apt-get update -qq && apt-get install -qq -y python3)) && npm install --no-audit --no-fund "
            "--ignore-scripts tape@4.17.0 && node --version && python3 --version", timeout=180)
        if setup.exit_code:
            raise RuntimeError(setup.result)
        for name, data in (("fixtures.zip", fixture.read_bytes()), ("matrix.json", json.dumps(matrix).encode()),
                           ("judge.py", JUDGE.encode())):
            box.fs.upload_file(data, f"/tmp/cell-panel/{name}")
        result = box.process.exec("python3 /tmp/cell-panel/judge.py", timeout=900)
        if result.exit_code:
            raise RuntimeError(result.result)
        scores = {}
        for line in result.result.splitlines():
            if line.startswith("CELL_SCORE "):
                _, key, data = line.split(" ", 2)
                if key in scores:
                    raise RuntimeError(f"Duplicate score {key}")
                scores[key] = json.loads(data)
        return dict(sandbox=box.id, backend="daytona", setup=setup.result.strip(), scores=scores)
    finally:
        daytona.delete(box)


def passing(result, expected):
    return result["rc"] == 0 and result["tests"] == result["passes"] == expected and expected > 0


def check_controls(plan, measured):
    counts = {}
    for task in plan["tasks"]:
        task_id = task["id"]
        reference = measured["scores"][task_id + "/reference"]
        previous = measured["scores"][task_id + "/previous"]
        if not passing(reference, reference["tests"]) or previous["rc"] == 124 or passing(previous, reference["tests"]):
            raise ValueError(f"Controls fail to distinguish {task_id}")
        counts[task_id] = reference["tests"]
    return counts


def grade(out, attempts_file, result_path, *, judge_fn=judge):
    plan = read_json(out / "panel.json")
    qualification = read_json(out / "qualification.json")
    if qualification["panel_digest"] != digest(plan):
        raise ValueError("Panel changed since CPU qualification")
    prompts = {task["id"]: task["prompt"] for task in plan["tasks"]}
    attempts = read_json(attempts_file)
    names = ("Qwen4-Ancestral", "Cell-Genesis-35B-Hereditary")
    expected = {(task, model, seed) for task in prompts for model in names for seed in HALO_LOW_SEEDS}
    if len(attempts) != len(expected) or {(a["id"], a["model"], a["root_seed"]) for a in attempts} != expected:
        raise ValueError("The complete six-repair by two-model by three-seed inventory is required")
    matrix = {task: [] for task in prompts}
    for a in attempts:
        task = a["id"]
        body = extract_span(prompts[task], extract(a["raw_response"])) if a["stopped"] else ""
        matrix[task].append((a["model"] + "-" + str(a["root_seed"]), body if body.strip() else "!"))
    measured = judge_fn(out, matrix)
    counts = check_controls(plan, measured)
    if counts != qualification["reference_counts"]:
        raise RuntimeError("The test counts changed after qualification")
    pairs = [dict(id=task, seed=seed,
                  base=passing(measured["scores"][f"{task}/{names[0]}-{seed}"], counts[task]),
                  cell=passing(measured["scores"][f"{task}/{names[1]}-{seed}"], counts[task]))
             for task in prompts for seed in HALO_LOW_SEEDS]
    by_seed = {str(seed): {arm: sum(p[arm] for p in pairs if p["seed"] == seed) for arm in ("base", "cell")}
               for seed in HALO_LOW_SEEDS}
    totals = {arm: sum(p[arm] for p in pairs) for arm in ("base", "cell")}
    write(result_path, dict(scored=len(attempts), by_seed=by_seed, passed=totals, pairs=pairs, **measured))
    print(json.dumps(totals), flush=True)


def dry_run(out):
    with ZipFile(out / "fixtures.zip") as pack:
        rows = json.loads(pack.read("private.json"))
    choices = (("Qwen4-Ancestral", "previous"), ("Cell-Genesis-35B-Hereditary", "answer"))
    controls = [dict(id=row["id"], root_seed=seed, model=model, raw_response=row[key], stopped=True)
                for row in rows for seed in HALO_LOW_SEEDS for model, key in choices]
    attempts = out / "cpu-dry-run.json"
    write(attempts, controls)
    grade(out, attempts, out / "cpu-dry-run-scores.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "qualify", "dry-run", "grade"))
    p.add_argument("panel", type=Path)
    p.add_argument("inputs", type=Path, nargs="*")
    a = p.parse_args()
    if a.action == "prepare":
        build(a.inputs[0], a.panel)
    elif a.action == "qualify":
        panel = read_json(a.panel / "panel.json")
        measures = judge(a.panel, {})
        counts = check_controls(panel, measures)
        write(a.panel / "qualification.json", dict(panel_digest=digest(panel), reference_counts=counts, **measures))
        print(json.dumps(counts), flush=True)
    elif a.action == "dry-run":
        dry_run(a.panel)
    else:
        grade(a.panel, *a.inputs)
