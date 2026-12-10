"""Export private candidate data from the two training repositories only."""
import argparse
import hashlib
import json
from pathlib import Path

import pilot
from pilot import replay, study


def checksum(value):
    return replay.checksum(value)


def save_lines(path, rows):
    contents = "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows)
    path.with_suffix(".tmp").write_bytes(contents.encode())
    path.with_suffix(".tmp").replace(path)


def initial_states(folder):
    history = study.read(folder / "history.json")
    steps = [study.read(f)["messages"] for f in sorted(folder.glob("step-*.json"))]
    count = sum(map(len, steps))
    prefix = history[:-count] if count else history[:]
    for delta in steps:
        yield prefix[:], delta
        prefix.extend(delta)
    assert prefix == history


def outcome(folder):
    patch = (folder / "submission.patch").read_bytes()
    grade = study.read(folder / "grade.json")
    assert hashlib.sha256(patch).hexdigest() == grade["sha256"]
    return int(grade["pass"])


def sample_row(task, source, context, cue, target, kind):
    if target["role"] != "assistant" or not target.get("tool_calls"):
        return None
    try:
        for call in target["tool_calls"]:
            arguments = json.loads(call["function"]["arguments"])
            if not isinstance(arguments, dict):
                return None
    except (KeyError, ValueError, TypeError):
        return None
    if cue and (cue in json.dumps(context) or cue in json.dumps(target)):
        return None
    return {"kind": kind, "repo": task["repo"], "base_commit": task["sha"],
            "source": source, "student_messages": context, "teacher_hint": cue,
            "student_hash": checksum(context), "target": target,
            "tools": study.TOOLS, "policy_route": study.P["model"],
            "checkpoint_revision": None, "mask": "next assistant message only"}


def first_action(folder, turn=1):
    return study.read(folder / f"step-{turn:02}.json")["messages"][0]


def action_key(msg):
    # Ignore transport IDs and JSON whitespace when comparing tool choices.
    actions = []
    for tc in msg.get("tool_calls") or []:
        fn = tc["function"]
        try:
            args = json.loads(fn["arguments"])
        except ValueError:
            args = fn["arguments"]
        actions.append((fn["name"], args))
    return checksum([msg.get("content") or "", actions])


def build(out):
    sft, groups, repairs, preserves = [], [], [], []
    for task in pilot.TASKS:
        if task["split"] != "train":
            continue
        group = []
        for rep in range(1, 5):
            source = f"{task['id']}-{rep}/initial"
            folder = out / "initials" / source
            states = list(initial_states(folder))
            score = outcome(folder)
            history = study.read(folder / "history.json")
            prompt = history[:2]
            assert states[0][0] == prompt
            if group:
                assert checksum(prompt) == group[0]["context"]
            group.append({"source": source, "context": checksum(prompt),
                          "trajectory": history[len(prompt):], "outcome": score})
            if score:
                sft.append({"source": source, "messages": history, "tools": study.TOOLS})
                for ctx, delta in states:
                    msg = delta[0]
                    row = sample_row(task, source, ctx, None, msg, "preservation")
                    if not row:
                        continue
                    outputs = {m.get("tool_call_id"): json.loads(m["content"]) for m in delta[1:] if m["role"] == "tool" and m["content"] in ('"replaced"', '"written"')}
                    if any(call["id"] in outputs and call["function"]["name"] in ("replace", "write") and
                           json.loads(call["function"]["arguments"]).get("path") == task["source"] for call in msg["tool_calls"]):
                        row["teacher_hash"] = row["student_hash"]
                        preserves.append(row)
                        break
        groups.append({"repo": task["repo"], "prompt": prompt, "tools": study.TOOLS,
                       "runs": group, "informative": len({r["outcome"] for r in group}) > 1})
        spec = pilot.selected(task, out)
        if not spec:
            continue
        prefix, patch, _, _ = replay.checkpoint(out / "initials", spec)
        root = out / "replays" / spec["id"]
        arms = {a: [root / str(rep) / a for rep in (1, 2)] for a in ("cue", "control")}
        counts = {a: sum(outcome(folder) for folder in paths) for a, paths in arms.items()}
        if counts["cue"] <= counts["control"]:
            continue
        ctx = prefix + [{"role": "user", "content": replay.BASE_CUE}]
        teacher = prefix + [{"role":"user", "content":replay.BASE_CUE + " " + spec["cue"]}]
        for folder in arms["cue"]:
            if outcome(folder):
                receipt = study.read(folder / "submitted.json")
                assert receipt["prefix"] == checksum(prefix) and receipt["starting_patch"] == hashlib.sha256(patch).hexdigest()
                msg = first_action(folder)
                original = first_action(out / "initials" / spec["id"], spec["after"] + 1)
                controls = [first_action(p) for p in arms["control"]]
                row = sample_row(task, folder.relative_to(out).as_posix(), ctx, spec["cue"], msg, "repair")
                if row:
                    row.update(teacher_hash=checksum(teacher), successes=counts, repeats_per_arm=2)
                    row["differs_from_original"] = action_key(msg) != action_key(original)
                    row["matching_control_first_actions"] = sum(action_key(msg) == action_key(c) for c in controls)
                    row["local_credit_verified"] = False
                    if row["differs_from_original"]:
                        repairs.append(row)
    dest = out / "training-candidates"
    dest.mkdir(exist_ok=True)
    for name, rows in [("sft", sft), ("offline_groups", groups), ("repair", repairs), ("preservation", preserves)]:
        save_lines(dest / (name + ".jsonl"), rows)
    print({"sft": len(sft), "groups": len(groups), "repair": len(repairs), "preservation": len(preserves)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    build(p.parse_args().out.resolve())
