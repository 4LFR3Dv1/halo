"""Regrade generated bodies locally, verify lineage, and compare matched before/after states."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from huggingface_hub import HfApi,hf_hub_download
from reward import grade

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"contrasts"))
from readout import measure
from qualify import read


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def passed(rows):
    return {r["id"] for r in rows if r["passed"]==r["total"]}


def change(before,after):
    return {"gain":sorted(after-before),"loss":sorted(before-after),"retained":sorted(before&after)}


def serialize(obj):
    return json.dumps(obj,indent=2,ensure_ascii=True)+"\n"


def main(lab):
    api=HfApi()
    data="4lFREDv3/cell-structural-probe-dev01"
    cfg=read(HERE/"jobs.json")
    old=read(HERE.parent/"contrasts"/"receipt.json")
    rev=api.dataset_info(data).sha
    tasks={t["id"]:t for t in read(HERE/"tasks.json")}
    stress=read(HERE/"stress-fixtures.json")
    root=lab/"generation-two"/cfg["input"]
    root.mkdir(exist_ok=True,parents=True)
    receipt={"input":cfg["input"],"dataset":data,"result_revision":rev,"jobs":{}}
    scores={};historical={}
    for arm,jid in cfg["jobs"].items():
        info=api.inspect_job(job_id=jid)
        assert info.status.stage=="COMPLETED" and info.environment["CELL_INPUT"]==cfg["input"]
        prefix=f"gen2-results/{cfg['input']}/{arm}/"
        files={}
        for name in ("outcome.json",f"{arm}.safetensors",f"{arm}-probe.safetensors"):
            src=Path(hf_hub_download(data,prefix+name,repo_type="dataset",revision=rev))
            folder=root/arm;folder.mkdir(exist_ok=True)
            dest=folder/name;shutil.copy(src,dest);files[name]=digest(dest)
        r=read(folder/"outcome.json")
        assert r["arm"]==arm and r["sha256"]==files[arm+".safetensors"] and r["probe_sha256"]==files[arm+"-probe.safetensors"]
        assert r["parent_sha"]==(old["ancestor"] if r["parent"]=="A" else old["per_arm"][r["parent"]])
        receipt["jobs"][arm]=dict(id=jid,seconds=info.durations.running_secs,files=files,parent=r["parent_sha"],prefix=prefix)
        metrics={}
        for field in ("pre","mid","post","probe_pre","probe_post"):
            items=r[field]
            assert {x["id"] for x in items}=={k for k,v in tasks.items() if v["split"]==("probe_eval" if field.startswith("probe") else "eval")}
            for x in items:
                g=grade(tasks[x["id"]],x["text"],x["stop"])
                assert g["passed"]==x["passed"] and g["total"]==x["total"],(arm,field,x["id"])
            extra={x["id"]:grade(dict(tasks[x["id"]],cases=stress[x["id"]]),x["text"],x["stop"])["passed"] for x in items}
            metrics[field]={"solved":sorted(passed(items)),"fixture_passes":sum(x["passed"] for x in items),
                            "out_of":sum(x["total"] for x in items),"tokens":sum(x["tokens"] for x in items),
                            "per_contract":{x["id"]:x["passed"] for x in items},"stress_per_contract":extra,
                            "both_solved":sorted(x["id"] for x in items if x["passed"]==x["total"] and extra[x["id"]]==len(stress[x["id"]]))}
        for field in ("updates","probe_updates"):
            updates=r[field];assert len(updates)==(18 if field=="updates" else 4)
            for u in updates:
                assert len(u["actions"])==4
                for a in u["actions"]:
                    assert grade(tasks[u["task"]],a["text"],a["stop"])["passed"]==a["passed"]
            acts=[a for u in updates for a in u["actions"]]
            metrics[field]=dict(steps=len(updates),samples=len(acts),tokens=sum(a["tokens"] for a in acts),
                                cap=192*len(acts),stops=sum(a["stop"] for a in acts),
                                mixed=sum(len({a["passed"] for a in u["actions"]})>1 for u in updates),
                                mean_reward=sum(a["reward"] for a in acts)/len(acts),
                                aux_input_tokens=sum(u["aux"][0] for u in updates if u["aux"]),
                                aux_target_tokens=sum(u["aux"][1] for u in updates if u["aux"]),
                                aux_active=sum(u["aux"] is not None and u["aux"][2] is not None for u in updates),
                                schedule=[[u["task"],u["seed"]] for u in updates],
                                scoreable_tokens=sum(min(a["tokens"],192) for a in acts))
        metrics["acquisition"]=change(passed(r["pre"]),passed(r["post"]))
        metrics["plasticity"]=change(passed(r["probe_pre"]),passed(r["probe_post"]))
        metrics["main_seconds_with_mid_eval"]=r["main_seconds_including_mid_eval"]
        scores[arm]=metrics
        for stage in ("pre","post"):
            historical[arm+"_"+stage]={"edits":r["old_"+stage]}
    for field in ("updates","probe_updates"):
        base=scores["F"][field]
        for m in scores.values():
            for k in ("steps","samples","cap","schedule","aux_input_tokens","aux_target_tokens"):
                assert m[field][k]==base[k]
    historical=measure(lab,{"arms":historical},edits_only=True)
    for arm,metrics in scores.items():
        b,a=[{r["id"] for r in historical[arm+"_"+p] if all(r["tests"])} for p in ("pre","post")]
        metrics["old"]={"pre":sorted(b),"post":sorted(a),**change(b,a),"sentinel_before":"transfer/3/0" in b,"sentinel_after":"transfer/3/0" in a}
    pairs={}
    universe={k for k,v in tasks.items() if v["split"]=="eval"}
    for left,right in (("H","F"),("G","F"),("H","G"),("I","H")):
        a,b=(scores[key] for key in (left,right))
        common=universe-set(a["pre"]["solved"])-set(b["pre"]["solved"])
        pairs[left+"-"+right]=dict(common_failures=sorted(common),left_acquired=sorted(common & set(a["post"]["solved"])),
                                   right_acquired=sorted(common & set(b["post"]["solved"])))
    result={"arms":scores,"contrasts":pairs}
    (HERE/"scores.json").write_text(serialize(result));(HERE/"receipt.json").write_text(serialize(receipt))
    print({a:[len(m["pre"]["solved"]),len(m["mid"]["solved"]),len(m["post"]["solved"]),m["old"]["sentinel_after"],len(m["probe_pre"]["solved"]),len(m["probe_post"]["solved"])] for a,m in scores.items()})


if __name__=="__main__":
    main(Path(sys.argv[1]))
