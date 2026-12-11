"""Check train/eval overlap on exact token strings and long sub-sequences."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

from bundle import read_json,sha256


W=12
MIN_TOKENS=32
THRESHOLD=.8


def shingles(tokens):
    return {tuple(tokens[i:i+W]) for i in range(len(tokens)-W+1)}


def report(out,qwen):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    dataset=out/"dataset"
    tokenizer_path=Path(hf_hub_download(qwen["repo"],"tokenizer-compat/tokenizer.json",revision=qwen["revision"],token=False))
    tok=Tokenizer.from_file(str(tokenizer_path))
    def ids(value):
        return tok.encode(value.strip(),add_special_tokens=False).ids
    eval_cases=read_json(dataset/"evaluation"/"simple_statistics_candidates.json")
    train_cases=read_json(dataset/"train"/"maintenance_candidates.json")
    verified=read_json(dataset/"train"/"privileged_repair_experiences.json")
    train_repos={r["repo"] for r in train_cases}
    test_repos={r["repo"] for r in eval_cases}
    exam=[]
    for r in eval_cases:
        run=r["prompt"].partition("Current surrounding code:\n")[2].partition("\nReturn only")[0]
        for name,text in (("surrounding",run),("expected",r["answer"]),("prior",r["previous"])):
            if text.strip():
                exam.append((r["id"]+"/"+name,ids(text)))
    exact=defaultdict(list)
    near_index=defaultdict(list)
    lengths={}
    for name,seq in exam:
        if len(seq)>=MIN_TOKENS:
            exact[tuple(seq)].append(name)
            items=shingles(seq)
            lengths[name]=len(items)
            for item in items:
                near_index[item].append(name)
    findings_exact=[]
    findings_near=[]
    count=Counter()
    def inspect(label,seq):
        count[label.split("/",1)[0]]+=1
        if len(seq)<MIN_TOKENS:
            return
        for match in exact.get(tuple(seq),[]):
            findings_exact.append([label,match])
        items=shingles(seq)
        shared=Counter(key for item in items for key in near_index.get(item,()))
        for match,n in shared.items():
            frac=n/min(len(items),lengths[match])
            if frac>=THRESHOLD:
                findings_near.append(dict(train=label,eval=match,containment=round(frac,4),shared_shingles=n))
    with (dataset/"train"/"auxiliary_code.jsonl").open(encoding="utf8") as source:
        for line in source:
            row=json.loads(line)
            train_repos.add(row["repo"])
            inspect("auxiliary/"+row["repo"]+"/"+row["file"]+":"+str(row["offset"]),row["ids"])
    for row in train_cases:
        inspect("maintenance_candidate/"+row["id"],ids(row["answer"]))
    for row in verified:
        inspect("training_teacher/"+row["id"],ids(row["teacher"]))
        for j,item in enumerate(row["neutral"]):
            inspect(f"training_proposal/{row['id']}/{j}",ids(item["source"]))
    with (dataset/"train"/"paired_experiences.jsonl").open(encoding="utf8") as f:
        for line in f:
            row=json.loads(line)
            for a in row["attempts"]:
                if a["stop"] and a["source"].strip():
                    inspect(f"later_paired/{row['id']}/{row['arm']}/{a['rep']}",ids(a["source"]))
    return dict(tokenizer_sha256=sha256(tokenizer_path),train_repositories=sorted(train_repos),
                eval_repositories=sorted(test_repos),shared_repositories=sorted(train_repos&test_repos),
                min_tokens=MIN_TOKENS,shingle_width=W,near_containment_threshold=THRESHOLD,
                scored_eval_segments=len(lengths),short_eval_segments_excluded=len(exam)-len(lengths),
                objects_checked=dict(count),exact=findings_exact,near=findings_near)
