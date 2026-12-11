"""Build the shared training pack from qualified region-specific test outcomes."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def qualified(row,scores):
    ref=scores[row["id"]+"_reference"]
    prev=scores[row["id"]+"_previous"]
    return bool(ref and prev and ref[0]==ref[1] and ref[2]==0 and ref[0]==row["test_count"]
                and prev[0]==ref[0] and prev[3]>0)


def reward(row,score):
    return score[1]/row["test_count"] if score and score[0]==row["test_count"] else 0.


def build(lab):
    root=lab/"genesis"
    rows=json.loads((root/"train.json").read_text(encoding="utf8"))
    scores=json.loads((root/"train-scores.json").read_text())
    attempts=json.loads((root/"train-attempts.json").read_text(encoding="utf8"))
    packed=[]
    for row in rows:
        identity=row["id"]
        if not qualified(row,scores):
            continue
        group=[a for a in attempts if a["id"]==identity]
        neutral=[]
        teachers=[]
        for a in group:
            if not a["stopped"] or not a["source"].strip():
                continue
            value=reward(row,scores[identity+"_"+a["variant"]])
            if a["variant"].endswith("-free"):
                neutral.append(dict(source=a["source"],reward=value,receipt_sha=a["receipt_sha"]))
            elif value==1:
                teachers.append(a)
        if neutral:
            teacher=teachers[0]["source"] if teachers else row["answer"]
            packed.append(dict(id=identity,prompt=row["prompt"],teacher=teacher,neutral=neutral,
                               teacher_source="privileged_rollout" if teachers else "repository_reference"))
    (root/"repair-experiences.json").write_text(json.dumps(packed,ensure_ascii=True),encoding="utf8")
    seal=json.loads((HERE/"seal.json").read_text())
    test=json.loads((root/"test.json").read_text(encoding="utf8"))
    panel=[{k:r[k] for k in ("id","prompt")} for r in test if r["id"] in seal["evaluation_panel"]]
    (root/"panel.json").write_text(json.dumps(panel,ensure_ascii=True),encoding="utf8")
    print(len(packed),"qualified prompts;",sum(len({r["reward"] for r in p["neutral"]})>1 for p in packed),"mixed groups")


if __name__=="__main__":
    build(Path(sys.argv[1]))
