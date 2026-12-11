"""Collect same-runtime Qwen4 and Cell trajectories and measure executable diversity."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys
from huggingface_hub import HfApi,hf_hub_download

HERE=Path(__file__).resolve().parent
from collect import extract
from experiences import qualified,reward


def retrieve(lab,phase):
    api=HfApi()
    repo="4lFREDv3/cell-structural-probe-dev01"
    rev=api.dataset_info(repo).sha
    files={"bounded":["bounded"],"bounded-all":["bounded","bounded-extension"]}.get(phase,["rollouts-sharded"])
    jobs=[entry for p in files for entry in json.loads((HERE/(p+"-jobs.json")).read_text())]
    panel="bounded" if phase=="bounded-all" else phase
    output=[]
    receipts=[]
    for j in jobs:
        job=api.inspect_job(job_id=j["id"])
        if job.status.stage!="COMPLETED":
            raise RuntimeError(f"{j['arm']} {job.status.stage}")
        remote=f"genesis-results/{j['input']}/{j['arm']}-{j['shard']}/{panel}-panel.json"
        f=Path(hf_hub_download(repo,remote,repo_type="dataset",revision=rev))
        data=json.loads(f.read_text())
        receipts.append(dict(id=job.id,arm=j["arm"],revision=rev,path=remote,seconds=job.durations.running_secs,
                             sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        for r in data:
            output.append({k:r[k] for k in ("id","variant","stopped","tokens","cap")}
                          | {"source":extract(r["visible"]),"rep":r["rep"],"reasoning":r.get("reasoning","")})
    expected={"self":19,"extended":6,"bounded":4,"bounded-all":19}[phase]
    assert len(jobs)==(18 if phase=="bounded-all" else 8) and len(output)==expected*8
    assert len({(r["id"],r["variant"]) for r in output})==len(output)
    p=lab/"genesis"
    (p/(phase+".json")).write_text(json.dumps(output,ensure_ascii=True),encoding="utf8")
    (HERE/(phase+"-rollout-receipt.json")).write_text(json.dumps(receipts,indent=2)+"\n")


def score(lab,phase):
    root=lab/"genesis"
    split="train" if phase in ("self","bounded","bounded-all") else "test"
    rows={r["id"]:r for r in json.loads((root/(split+".json")).read_text(encoding="utf8"))}
    attempts=json.loads((root/(phase+".json")).read_text(encoding="utf8"))
    scores=json.loads((root/(phase+"-scores.json")).read_text())
    result=defaultdict(lambda:defaultdict(list))
    for a in sorted(attempts,key=lambda a:(a["id"],a["rep"])):
        row=rows[a["id"]]
        if not qualified(row,scores):
            continue
        record=scores[a["id"]+"_"+a["variant"]]
        v=reward(row,record)
        if record and len(record)==5 and record[0]==row["test_count"] and len(record[4])==record[0]:
            outcome=hashlib.sha256(repr(sorted(record[4])).encode()).hexdigest()
        else:
            outcome=None
        result[a["variant"].split("-")[0]][a["id"]].append(
            dict(rep=a["rep"],reward=v,outcome=outcome,stopped=a["stopped"],tokens=a["tokens"]))
    assert set(result["ancestor"])==set(result["hereditary"])
    summary={}
    for name,groups in result.items():
        assert all(len(x)==4 for x in groups.values())
        values=list(groups.values())
        first_failures=[x for x in values if x[0]["reward"]<1]
        first_executable_failures=[x for x in first_failures if x[0]["outcome"]]
        summary[name]=dict(approved=sum(a["reward"]==1 for x in values for a in x),attempts=4*len(values),
            any_success=sum(max(a["reward"] for a in x)==1 for x in values),
            best_reward=mean(max(a["reward"] for a in x) for x in values),
            mixed_2=sum(len({a["reward"] for a in x[:2]})>1 for x in values),
            mixed_4=sum(len({a["reward"] for a in x})>1 for x in values),
            mixed_executable_4=sum(len({a["reward"] for a in x if a["outcome"]})>1 for x in values),
            multiple_test_patterns=sum(len({a["outcome"] for a in x if a["outcome"]})>1 for x in values),
            mean_distinct_test_patterns=mean(len({a["outcome"] for a in x if a["outcome"]}) for x in values),
            first_failures=len(first_failures),
            recovery_after_first_failure=sum(any(a["reward"]==1 for a in x[1:]) for x in first_failures),
            first_executable_failures=len(first_executable_failures),
            alternative_after_first_failure=sum(any(a["outcome"] and a["outcome"]!=x[0]["outcome"]
                                                     for a in x[1:]) for x in first_executable_failures),
            incomplete=sum(not a["stopped"] for x in values for a in x),
            full_suite_execution=sum(a["outcome"] is not None for x in values for a in x))
    paired={}
    for key,ancestor in result["ancestor"].items():
        child=result["hereditary"][key]
        paired[key]=dict(approval_delta=sum(a["reward"]==1 for a in child)-sum(a["reward"]==1 for a in ancestor),
                         best_delta=max(a["reward"] for a in child)-max(a["reward"] for a in ancestor))
    report=dict(summary=summary,paired=paired,by_task=result)
    (HERE/(phase+"-comparison.json")).write_text(json.dumps(report,indent=2)+"\n")
    print(summary)


if __name__=="__main__":
    lab=Path(sys.argv[1])
    (retrieve if sys.argv[2]=="collect" else score)(lab,sys.argv[3])
