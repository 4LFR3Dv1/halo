"""Generate or score the frozen independent simple-statistics panel."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
import urllib.error
import urllib.request

from bundle import in_bundle,read_json,verify
from policy import ARCHIVE,DEFAULT_SEED,GENERATION,HALO_LOW_GENERATION,HOSTED,NATIVE_BASE,checkpoint,digest


def write(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=True,indent=2)+"\n",encoding="utf8")
    tmp.replace(path)


def panel(root,reserve=False):
    data=root/"dataset"/"evaluation"
    config=read_json(data/"next_panel.json")
    if config["policy_sha256"]!=digest(GENERATION) or config["generation"]!=GENERATION:
        raise ValueError("Panel generation policy has changed")
    rows={r["id"]:r for r in read_json(data/"simple_statistics_candidates.json")}
    return config,[rows[i] for i in config["reserve" if reserve else "primary"]]


def extract(text):
    blocks=re.findall(r"^```[^\n]*\n(.*?)^```[ \t]*$",text,flags=re.M|re.S)
    if len(blocks)==1:
        return blocks[0]
    return text.strip("\n")+"\n" if text.strip() and not blocks else ""


def hosted_generate(name,prompt,cap):
    service=HOSTED[name]
    key=os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("Hosted generation requires OPENROUTER_API_KEY")
    request=dict(model=service["model"],messages=[{"role":"user","content":prompt}],max_tokens=cap,
                 temperature=GENERATION["temperature"],top_p=GENERATION["top_p"],top_k=GENERATION["top_k"],
                 reasoning={"effort":service["effort"],"exclude":False},
                 provider={"only":[service["endpoint"]],"allow_fallbacks":False,"require_parameters":True})
    req=urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",data=json.dumps(request).encode(),
                          headers={"Content-Type":"application/json","Authorization":f"Bearer {key}"})
    with urllib.request.urlopen(req,timeout=720) as response:
        result=json.load(response)
    if not result.get("choices") or result.get("model")!=service["model"]:
        raise ValueError("Provider did not return a completion for the declared model")
    c=result["choices"][0]
    msg=c["message"]
    info=dict(cap=cap,finish=c["finish_reason"],provider=result.get("provider"),provider_response_id=result.get("id"),
              model=result["model"],tokens=(result.get("usage") or {}).get("completion_tokens"),
              requested_sampling={k:request[k] for k in ("temperature","top_p","top_k","reasoning")})
    return msg.get("content") or "",msg.get("reasoning") or "",info


def native_generate(model,prompt,cap,seed,*,generation=GENERATION,**runtime):
    import torch
    tok=model.tokenizer
    close=tok.convert_tokens_to_ids("</think>")
    eos=tok.eos_token_id
    if (close,eos)!=(248069,248046):
        raise ValueError("Unexpected Qwen4 control tokens")
    torch.manual_seed(seed)
    generated=model.generate(prompt,effort=generation["native"]["effort"],max_new_tokens=cap,
               do_sample=True,temperature=generation["temperature"],
               top_k=generation["top_k"],top_p=generation["top_p"],repetition_penalty=1.,
               pad_token_id=eos,eos_token_id=eos,**runtime)[0].tolist()
    stop=eos in generated
    body=generated[:generated.index(eos)] if stop else generated
    closed=close in body
    cut=body.index(close) if closed else len(body)
    raw=tok.decode(body[cut+1:],skip_special_tokens=True)
    return (raw,tok.decode(body[:cut],skip_special_tokens=False),
            dict(cap=cap,finish="stop" if stop and closed else "missing_reasoning_close" if stop else "length",
                 tokens=len(body),seed=seed))


def completed_attempt(attempt,generation=GENERATION):
    receipts=attempt["receipt"]
    if not receipts or not attempt.get("generation_complete",True):
        return False
    finish=receipts[-1]["finish"]
    return finish in ("stop","missing_reasoning_close") or (
        finish=="length" and len(receipts)==len(generation["budgets"])
    )


def generate(root,model_name,requested_profile,dest,reserve,root_seed,*,repetitions=None,
             generation=GENERATION):
    config,rows=panel(root,reserve)
    hosted=model_name in HOSTED
    if hosted and generation!=GENERATION:
        raise ValueError("The Low protocol requires a native model")
    profile=requested_profile or config["cell_profiles"].get(model_name)
    profile,id_checkpoint=checkpoint(root,model_name,profile)
    metadata=dict(model=model_name,profile=profile,checkpoint=id_checkpoint,
                  policy_sha256=digest(generation),root_seed=None if hosted else root_seed,
                  panel="reserve" if reserve else "primary")
    prior=read_json(dest) if dest.exists() else []
    if any(any(r.get(k)!=v for k,v in metadata.items()) for r in prior):
        raise ValueError("Existing proposals use another checkpoint, panel or policy")
    reps=range(generation["attempts_per_task"]) if repetitions is None else tuple(repetitions)
    if any(r["rep"] not in reps for r in prior):
        raise ValueError("Existing proposals use repetitions outside the requested evaluation")
    if len({(r["id"],r["rep"]) for r in prior})!=len(prior):
        raise ValueError("Duplicate generations")
    output=[r for r in prior if completed_attempt(r,generation)]
    done={(r["id"],r["rep"]) for r in output}
    if not hosted:
        from cell_genesis import load
        model=load(root,model_name,profile)
    for r in rows:
        for rep in reps:
            if (r["id"],rep) in done:
                continue
            receipt=[]
            for retry,cap in enumerate(generation["budgets"]):
                if hosted:
                    raw,thinking,info=hosted_generate(model_name,r["prompt"],cap)
                else:
                    seed=root_seed+int(r["id"][:6],16)+1000003*rep+retry
                    raw,thinking,info=native_generate(model,r["prompt"],cap,seed,generation=generation)
                receipt.append(info)
                if info["finish"]!="length":
                    break
            stopped=info["finish"]=="stop"
            output.append(dict(id=r["id"],variant=f"{model_name}-{profile}-{rep}",stopped=stopped,
                    source=extract(raw) if stopped else "",rep=rep,reasoning=thinking,receipt=receipt,
                    prompt_sha256=hashlib.sha256(r["prompt"].encode()).hexdigest(),**metadata))
            write(dest,output)
            print(r["id"][:8],rep,info,flush=True)


def validate_attempts(root,config,rows,attempts,reserve,*,repetitions=None,generation=GENERATION):
    chosen={r["id"] for r in rows}
    grouped=defaultdict(list)
    for a in attempts:
        grouped[a["id"]].append(a)
    reps=set(range(generation["attempts_per_task"])) if repetitions is None else set(repetitions)
    if set(grouped)!=chosen or any({x["rep"] for x in g}!=reps or len(g)!=len(reps)
                                 or len({a["variant"] for a in g})!=len(reps) for g in grouped.values()):
        raise ValueError("Proposal file does not cover the frozen panel exactly")
    labels=("model","profile","checkpoint","root_seed","policy_sha256","panel")
    first={k:attempts[0][k] for k in labels}
    if any({k:a[k] for k in labels}!=first for a in attempts):
        raise ValueError("Mixing profiles or generation policies in one score is forbidden")
    profile,chk=checkpoint(root,first["model"],first["profile"])
    selection="reserve" if reserve else "primary"
    policy_sha=config["policy_sha256"] if generation==GENERATION else digest(generation)
    if (first["policy_sha256"],first["profile"],first["checkpoint"],first["panel"])!=(policy_sha,profile,chk,selection):
        raise ValueError("Proposal metadata does not match the frozen profile or policy")
    if first["model"] in HOSTED and generation!=GENERATION:
        raise ValueError("The Low protocol requires a native model")
    for attempt in attempts:
        row=next(r for r in rows if r["id"]==attempt["id"])
        if attempt["prompt_sha256"]!=hashlib.sha256(row["prompt"].encode()).hexdigest():
            raise ValueError("Proposal prompt does not match the frozen text")
        records=attempt["receipt"]
        if not records or [r["cap"] for r in records]!=generation["budgets"][:len(records)]:
            raise ValueError("Unexpected generation caps")
        if len(records)>1 and records[0]["finish"]!="length":
            raise ValueError("Retry occurred before the first generation exhausted its budget")
        if not completed_attempt(attempt,generation):
            raise ValueError(f"Attempt has no final benchmark outcome: {attempt['id']} repetition {attempt['rep']}")
        if attempt["stopped"]!=(records[-1]["finish"]=="stop"):
            raise ValueError("Completion flag does not match the final generation receipt")
        if first["model"] in HOSTED:
            route=HOSTED[first["model"]]
            expected={k:GENERATION[k] for k in ("temperature","top_p","top_k")}
            expected["reasoning"]={"effort":route["effort"],"exclude":False}
            if first["root_seed"] is not None or any(x["requested_sampling"]!=expected or x["model"]!=route["model"] for x in records):
                raise ValueError("Hosted generation options did not match the protocol")
        else:
            seed=first["root_seed"]+int(attempt["id"][:6],16)+1000003*attempt["rep"]
            if [x["seed"] for x in records]!=list(range(seed,seed+len(records))):
                raise ValueError("Native seed schedule does not match the protocol")
            if any(x["finish"]=="length" and x["tokens"]!=x["cap"] for x in records):
                raise ValueError("Native generation did not reach the recorded token cap")
    return first


def count_scores(rows,attempts,scores,metadata):
    grades=[]
    counts={r["id"]:r["test_count"] for r in rows}
    for id,n in counts.items():
        ref=scores[id+"_reference"]
        prev=scores[id+"_previous"]
        if not ref or ref[:3]!=[n,n,0] or not prev or prev[0]!=n or not prev[3]:
            raise ValueError(f"Reference and previous-code controls did not qualify: {id}")
    for a in attempts:
        v=scores[a["id"]+"_"+a["variant"]]
        n=counts[a["id"]]
        grades.append(dict(id=a["id"],variant=a["variant"],passed=bool(a["stopped"] and v and
                           v[:3]==[n,n,0]),tests=v))
    return dict(n_pass=sum(r["passed"] for r in grades),attempts=len(grades),scores=grades,**metadata)


def evaluate(root,proposals,reserve,backend,node,compatible_node,container,*,repetitions=None,
             generation=GENERATION):
    config,rows=panel(root,reserve)
    attempts=read_json(proposals)
    identity=validate_attempts(root,config,rows,attempts,reserve,repetitions=repetitions,generation=generation)
    prep=root/"scratch"/(proposals.stem+"-"+hashlib.file_digest(proposals.open("rb"),"sha256").hexdigest()[:10])
    if backend=="local":
        from local_judge import grade
        scores=grade(root,rows,attempts,node=node,docker=container,compatible_node=compatible_node)
    else:
        from judge import submit
        work=prep/"genesis"
        work.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/"dataset"/"evaluation"/"simple_statistics_candidates.json",work/"test.json")
        shutil.copyfile(proposals,work/"proposals.json")
        submit(prep,"test","proposals.json",seal_path=root/"dataset"/"provenance"/"genesis_seal.json",
               pins_path=root/"dataset"/"reproduction-repositories.json")
        scores=read_json(work/"proposals-scores.json")
    report=count_scores(rows,attempts,scores,identity)
    write(prep/"result.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="scores"},indent=2))


def replay(root,node,compatible_node,container):
    from local_judge import grade
    _,rows=panel(root)
    data=root/"dataset"/"evaluation"
    archived=read_json(data/"hosted_attempts.json")
    expected=read_json(data/"hosted_scores.json")
    scores=grade(root,rows,archived,node=node,docker=container,compatible_node=compatible_node)
    if any((scores[k] or [])[:4]!=(expected[k] or [])[:4] for k in scores):
        differences=[k for k in scores if (scores[k] or [])[:4]!=(expected[k] or [])[:4]]
        raise ValueError(f"Local replay diverged for {differences}")
    result={}
    for arm in ("qwen","deepseek"):
        records=[a for a in archived if a["variant"].startswith(arm+"-")]
        output=count_scores(rows,records,scores,dict(policy=ARCHIVE))
        result[arm]=dict(passed=output["n_pass"],attempts=output["attempts"])
    print(json.dumps({"local_parity":len(scores),"historical_provider_defaults":result},indent=2))


def report(root):
    verify(root)
    evidence=root/"reproduction"/"evidence"
    results=read_json(evidence/"reintegrate-results.json")
    ramda=read_json(evidence/"bounded-all-comparison.json")["summary"]
    masks=read_json(evidence/"auxiliary-results.json")
    hosted=read_json(evidence/"extended-attempts-results.json")
    archived={}
    for arm in ("qwen","deepseek"):
        attempts=[a for r in hosted.values() if r["qualified"] for a in r["attempts"][arm]]
        archived[arm]=dict(passed=sum(a["reward"]==1 for a in attempts),attempts=len(attempts))
    result={
        "simple_statistics_archived_provider_defaults":archived,
        "simple_statistics_cell_matched":None,
        "ramda_qwen4_ancestral":ramda["ancestor"],
        "Cell-Genesis-35B-Hereditary/post-grpo":ramda["hereditary"],
        "Cell-Genesis-35B-Hereditary/retention":{"retained_from_D":len(masks["integrated-hereditary"]["passed"])},
        "Cell-Genesis-36B/integrated-auxiliary":dict(passed=len(results["integrated"]["passed"]),nll=results["integrated"]["nll"],
                   lost=sorted(set(results["D"]["passed"])-set(results["integrated"]["passed"])))
    }
    print(json.dumps(result,indent=2))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("action",choices=["report","replay","plan","generate","judge","run"])
    a.add_argument("--bundle",type=Path,default=Path(__file__).resolve().parents[1])
    a.add_argument("--reserve",action="store_true")
    a.add_argument("--model")
    a.add_argument("--profile")
    a.add_argument("--seed",type=int,default=DEFAULT_SEED)
    a.add_argument("--one-per-task",action="store_true",
                   help="Evaluate one sample on every frozen task for this seed")
    a.add_argument("--halo-low",action="store_true",
                   help="Use the native Low protocol with one sample and a 3072-token ceiling")
    a.add_argument("--backend",choices=["local","daytona"],default="local")
    a.add_argument("--node",default="node")
    a.add_argument("--allow-compatible-node",action="store_true")
    a.add_argument("--container",action="store_true")
    a.add_argument("--proposals",type=Path)
    p=a.parse_args()
    if p.action=="report":
        report(p.bundle)
    elif p.action=="replay":
        replay(p.bundle,p.node,p.allow_compatible_node,p.container)
    elif p.action=="plan":
        config,rows=panel(p.bundle,p.reserve)
        print(json.dumps(dict(config=config,selected=[r["id"] for r in rows],
                         prompt_sha256={r["id"]:hashlib.sha256(r["prompt"].encode()).hexdigest() for r in rows}),indent=2))
    else:
        if not p.proposals:
            a.error("set --proposals")
        repetitions=(0,) if p.one_per_task else None
        generation=HALO_LOW_GENERATION if p.halo_low else GENERATION
        if p.action in ("generate","run"):
            if not p.model:
                a.error("set --model")
            generate(p.bundle,p.model,p.profile,p.proposals,p.reserve,p.seed,repetitions=repetitions,
                     generation=generation)
        if p.action in ("judge","run"):
            evaluate(p.bundle,p.proposals,p.reserve,p.backend,p.node,p.allow_compatible_node,p.container,
                     repetitions=repetitions,generation=generation)


if __name__=="__main__":
    main()
