"""Index verifiable action/observation pairs from training repositories only."""
import hashlib
import json
from pathlib import Path
import sys

CASES=[
    ("partial-patch","sortedcontainers-1",[26],"sortedcontainers-2",
     "Public suite passed. The keyed range and the empty range with an invalid limit failed."),
    ("legacy-regression","addict-4",[18,19,21,24],"addict-3",
     "Two legacy setdefault tests failed after editing. Both recovered after the production edit. The independent final feature suite still failed."),
    ("exploration-before-edit","addict-1",[17,18,19,20,21,22],"addict-3",
     "Five filtered pytest calls before the first accepted edit at turn 22. The successful comparator began editing at turn 11."),
    ("edit-operation","addict-2",[20,21,22],"addict-3",
     "Exact replacement was rejected. The model read the file and submitted an accepted replacement; the final patch passed."),
    ("test-expectation","sortedcontainers-3",[19,20,21,22],"sortedcontainers-2",
     "A model-written test expected ascending values with a descending key. It corrected the expectation and all nine local tests passed; the independent suites also passed."),
]


def build(root):
    result=[]
    for kind,name,turns,comparator,note in CASES:
        folder=root/name/"initial"
        history=(folder/"history.json").read_bytes()
        actions=[]
        turn=0
        for m in json.loads(history):
            if m["role"]=="assistant":
                turn+=1
                if turn in turns:
                    actions.append({"turn":turn,"tools":[c["function"]["name"] for c in m.get("tool_calls",[])],
                                    "observation_sha256":[]})
            elif m["role"]=="tool" and turn in turns:
                actions[-1]["observation_sha256"].append(hashlib.sha256(m["content"].encode()).hexdigest())
        measure=json.loads((folder/"grade.json").read_text())
        paired=json.loads((root/comparator/"initial"/"grade.json").read_text())
        assert paired["pass"] and [a["turn"] for a in actions]==turns
        result.append({"kind":kind,"trace":name,"history_sha256":hashlib.sha256(history).hexdigest(),
                       "turns":actions,"grade_sha256":hashlib.sha256((folder/"grade.json").read_bytes()).hexdigest(),
                       "final_pass":measure["pass"],"same_task_success":comparator,
                       "comparator_grade_sha256":hashlib.sha256((root/comparator/"initial"/"grade.json").read_bytes()).hexdigest(),
                       "note":note,"evidence":"observational"})
    return result


if __name__=="__main__":
    Path(sys.argv[2]).write_text(json.dumps(build(Path(sys.argv[1])),indent=2))
