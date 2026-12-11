"""Preserve paired experiences with executable outcomes for the next Cell update."""
import hashlib
import json
from pathlib import Path
import sys
from experiences import qualified,reward

HERE=Path(__file__).resolve().parent


def export(lab,phase):
    private=lab/"genesis"
    rows={r["id"]:r for r in json.loads((private/"train.json").read_text(encoding="utf8"))}
    attempts=json.loads((private/(phase+".json")).read_text(encoding="utf8"))
    scores=json.loads((private/(phase+"-scores.json")).read_text())
    launch=json.loads((HERE/"matched-protocol.json").read_text())
    groups={}
    for a in sorted(attempts,key=lambda x:(x["id"],x["variant"])):
        row=rows[a["id"]]
        if not qualified(row,scores):
            continue
        arm=a["variant"].split("-")[0]
        key=(a["id"],arm)
        if key not in groups:
            groups[key]=dict(id=a["id"],repo=row["repo"],arm=arm,prompt=row["prompt"],
                             checkpoint=launch["ancestor"] if arm=="ancestor" else launch["cell"]["weights"],
                             attempts=[])
        score=scores[a["id"]+"_"+a["variant"]]
        groups[key]["attempts"].append(dict(rep=a["rep"],source=a["source"],stop=a["stopped"],
                                              reward=reward(row,score),outcomes=score[4] if score and len(score)>4 else None))
    dst=private/(phase+"-experiences.jsonl")
    with dst.open("wb") as f:
        for group in groups.values():
            assert len(group["attempts"])==4
            f.write(json.dumps(group,ensure_ascii=True).encode()+b"\n")
    summaries={}
    for arm in ("ancestor","hereditary"):
        xs=[g["attempts"] for g in groups.values() if g["arm"]==arm]
        summaries[arm]=dict(groups=len(xs),usable_mixed=sum(len({a["reward"] for a in z if a["outcomes"]})>1 for z in xs),
                            complete=sum(a["stop"] for z in xs for a in z))
    result=dict(sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),arms=summaries)
    (HERE/(phase+"-experience-receipt.json")).write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    export(Path(sys.argv[1]),sys.argv[2])
