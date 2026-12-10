"""Exploratory single-turn cue at a later, student-reached training prefix."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pilot

TASK = next(t for t in pilot.TASKS if t["id"] == "sortedcontainers")
SPEC = {"id": "sortedcontainers-1/initial", "after": 19, "cue": TASK["cue"]}
original_infer = pilot.study.infer


def infer(messages, budget, until):
    # This message is appended at the fork. Subsequent calls retain the action
    # and tool observations, but the original cue is no longer visible.
    marker = pilot.replay.BASE_CUE + " " + SPEC["cue"]
    current = list(messages)
    for i, msg in enumerate(current[:-1]):
        if msg == {"role": "user", "content": marker}:
            current[i] = {"role": "user", "content": pilot.replay.BASE_CUE}
    return original_infer(current, budget, until)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    args = p.parse_args()
    root = args.run.resolve()
    out = root / "one-turn"
    out.mkdir(exist_ok=True)
    prefix, patch, remaining, _ = pilot.replay.checkpoint(root / "initials", SPEC)
    seal = {"study":"exploratory after early replay inspection", "spec":SPEC,
            "prefix":pilot.replay.checksum(prefix), "patch":pilot.replay.digest(patch),
            "remaining":remaining,"runner":pilot.replay.digest(Path(__file__).read_bytes().replace(b"\r\n",b"\n"))}
    lock = out / "design.json"
    if lock.exists():
        assert pilot.study.read(lock) == seal
    else:
        pilot.env.save(lock, seal)
    pilot.study.infer = infer
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(pilot.replay.replay, root/"initials", SPEC, arm, rep, out)
                for rep, arms in [(1, ("control","cue")), (2, ("cue","control"))] for arm in arms]
        for f in jobs:
            f.result()


if __name__ == "__main__":
    main()
