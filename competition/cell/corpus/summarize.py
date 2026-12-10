"""Summarize finalized pilot receipts and verify paired starting conditions."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path

import pilot


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def total_usage(roots):
    count = 0
    cost = Decimal(0)
    missing = 0
    reasoning = 0
    for root in roots:
        for f in root.rglob("turn-*.json"):
            x = read(f)
            count += 1
            if x["usage"].get("cost") is None:
                missing += 1
            else:
                cost += Decimal(str(x["usage"]["cost"]))
            msg = x["choices"][0]["message"]
            reasoning += bool(msg.get("reasoning") or msg.get("reasoning_content"))
    return {"provider_receipts":count,"provider_reasoning_text":reasoning,
            "reported_inference_usd":str(cost),"missing_costs":missing}


def summarize(root, corrected):
    rows = []
    for task in pilot.TASKS:
        study = corrected if task["id"] == "blinker" else root
        initials = study / "initials"
        dirs = [initials / f"{task['id']}-{rep}" / "initial" for rep in range(1, 5)]
        initial = [read(f/"grade.json")["pass"] for f in dirs]
        stops = Counter(read(f/"submitted.json")["stop"] for f in dirs)
        record = {"repo":task["repo"],"split":task["split"],"initial":initial,"stops":dict(stops)}
        selected = pilot.selected(task, study)
        if selected:
            original, patch, budget, _ = pilot.replay.checkpoint(initials, selected)
            record.update(state=selected["id"], after=selected["after"], budget=budget)
            for arm in ("control", "cue"):
                grades = []
                for rep in (1, 2):
                    f = study/"replays"/selected["id"]/str(rep)/arm
                    receipt = read(f/"submitted.json")
                    assert receipt["prefix"] == pilot.replay.checksum(original)
                    assert receipt["starting_patch"] == pilot.replay.digest(patch)
                    assert receipt["remaining"] == budget
                    g = read(f/"grade.json")
                    assert receipt["final"] == g["sha256"]
                    grades.append(g["pass"])
                record[arm] = grades
        rows.append(record)
    later = root / "one-turn"
    seal = read(later / "design.json")
    followup = {}
    for arm in ("cue", "control"):
        grades = []
        for rep in (1, 2):
            folder = later / seal["spec"]["id"] / str(rep) / arm
            receipt = read(folder / "submitted.json")
            assert (receipt["prefix"], receipt["starting_patch"], receipt["remaining"]) == (seal["prefix"], seal["patch"], seal["remaining"])
            g = read(folder / "grade.json")
            assert g["sha256"] == receipt["final"]
            grades.append(g["pass"])
        followup[arm] = grades
    return {"repositories":rows, "one_turn_exploratory":followup,
            "usage_including_superseded_blinker_and_followup":total_usage([root,corrected])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("main_run",type=Path)
    parser.add_argument("corrected_blinker",type=Path)
    args=parser.parse_args()
    report=summarize(args.main_run,args.corrected_blinker)
    path=args.main_run/"summary.json"
    pilot.env.save(path,report)
    print(json.dumps(report,indent=2))
