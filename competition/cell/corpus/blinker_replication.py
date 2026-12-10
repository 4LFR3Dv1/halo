"""Repeat the Blinker stratum with matching agent and grader asyncio settings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pilot

t = next(t for t in pilot.TASKS if t["id"] == "blinker")
original_setup = pilot.env.setup


def setup(s, task):
    original_setup(s, task)
    src = (pilot.env.LEGACY / "toolbox.py").read_bytes()
    old = b'"-q","--disable-warnings"'
    assert src.count(old) == 1
    src = src.replace(old, old + b',"-o","asyncio_mode=auto"')
    s.fs.upload_file(src, pilot.BASE + "/tools.py")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["validate", "sample", "replay"])
    p.add_argument("out", type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    pilot.env.setup = pilot.study.setup = setup
    if args.stage == "validate":
        pilot.validate(t, out)
        c, s = pilot.env.create("check-agent-asyncio")
        try:
            setup(s, t)
            tc = {"id":"check","function":{"name":"pytest","arguments":'{"paths":["tests/test_signals.py"]}'}}
            vals, _ = pilot.study.actions(s, [tc])
            assert vals[0]["exit"] == 0 and "19 passed" in vals[0]["output"]
            pilot.env.save(out / "agent-suite.json", vals[0])
        finally:
            c.delete(s)
        return
    assert pilot.study.read(out / "agent-suite.json")["exit"] == 0
    with ThreadPoolExecutor(2) as pool:
        if args.stage == "sample":
            jobs = [pool.submit(pilot.rollout, t, r, out) for r in range(1, 5)]
        else:
            spec = pilot.selected(t, out)
            jobs = [pool.submit(pilot.replay.replay, out / "initials", spec, a, r, out / "replays")
                    for r, order in [(1, ("control", "cue")), (2, ("cue", "control"))]
                    for a in order] if spec else []
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
