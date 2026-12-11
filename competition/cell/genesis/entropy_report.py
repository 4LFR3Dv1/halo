"""Summarize paired entropy after PSD and after the reward update."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from huggingface_hub import HfApi,hf_hub_download

HERE=Path(__file__).resolve().parent


def compare(data):
    phases=("initial-hereditary","pre-PSD","post-PSD","post-GRPO")
    keys=lambda r:(r["id"],r["kind"],r.get("candidate"),r.get("rep"))
    samples={m:{keys(r):r for r in data[m]} for m in phases}
    first=samples[phases[0]]
    assert all(set(m)==set(first) for m in samples.values())
    for g in first:
        assert all(r[g]["token_count"]==first[g]["token_count"] and all(math.isfinite(x) for x in r[g]["entropy_nats"])
                   for r in samples.values())
    metrics={}
    for kind in sorted({r["kind"] for r in first.values()}):
        tasks={r["id"] for r in first.values() if r["kind"]==kind}
        readings={}
        for method,group in samples.items():
            means={identity:mean(mean(r["entropy_nats"]) for r in group.values()
                                 if r["id"]==identity and r["kind"]==kind) for identity in tasks}
            readings[method]=means
        initial,a,b,c=(readings[k] for k in phases)
        metrics[kind]=dict(tasks=len(tasks),mean={k:mean(v.values()) for k,v in readings.items()},
                           lower_after_aux=sum(a[t]<initial[t] for t in tasks),
                           lower_after_psd=sum(b[t]<a[t] for t in tasks),lower_after_grpo=sum(c[t]<b[t] for t in tasks))
    behavior={}
    for identity in {r["id"] for r in first.values()}:
        group=[k for k,r in first.items() if r["id"]==identity and r["kind"]=="executable-answer"]
        if len({first[k]["outcome"] for k in group})<2:
            continue
        behavior[identity]={}
        for name,rows in samples.items():
            weights={}
            for key in group:
                item=rows[key]
                score=math.exp(-item["target_nll"])
                weights[item["outcome"]]=weights.get(item["outcome"],0.)+score
            total=sum(weights.values())
            behavior[identity][name]=dict(largest_share=max(weights.values())/total,alternatives=len(weights))
    return dict(entropy=metrics,shortlist_behavior=behavior)


def main():
    repo="4lFREDv3/cell-structural-probe-dev01"
    r=json.loads((HERE/"entropy-jobs.json").read_text())[-1]
    api=HfApi()
    job=api.inspect_job(job_id=r["id"])
    assert job.status.stage=="COMPLETED",job.status.stage
    rev=api.dataset_info(repo).sha
    path=f"genesis-results/{r['input']}/hereditary/entropy.json"
    file=Path(hf_hub_download(repo,path,repo_type="dataset",revision=rev))
    output=compare(json.loads(file.read_text()))
    output["receipt"]=dict(job=job.id,revision=rev,path=path,seconds=job.durations.running_secs,
                           sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (HERE/"entropy-results.json").write_text(json.dumps(output,indent=2)+"\n")
    print(output["entropy"])


if __name__=="__main__":
    main()
