"""One resident H200 experiment for Cell Moderator. Launch only after CPU qualification."""
import argparse
from base64 import b64encode
from hashlib import sha256 as bytes_sha
import json
from math import floor
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4
from zipfile import ZipFile

from huggingface_hub import CommitOperationAdd, HfApi, get_token, hf_hub_download
from bundle import read_json, sha256
from evaluate import write
import moderator_compact as compact
from moderator_cpu import ARMS, E01_REV, POLICY, git
from policy import NATIVE_BASE, checkpoint, digest

HERE = Path(__file__).resolve().parent
CELL = "Cell-Genesis-35B-Hereditary"
PROFILE = "halo-grpo"
TIMEOUT_SECONDS = 31 * 60 + 12
COMPACT_TIMEOUT_SECONDS = 28 * 60 + 55
MARKER = "CELL_MODERATOR_RESULT "
RATE = 8
UPLOAD_RESERVE = 65
VERIFY_RESERVE = 125
TRAIN_AND_VERIFY_RESERVE = 310


def seal(bundle, qualification, sne):
    report = read_json(qualification / "qualification.json")
    panel = read_json(qualification / "panel.json")
    corpus = qualification / "train-tokenized.json"
    wire=report.get("response_contract")
    policy, timeout = protocol(wire)
    if report["policy"] != policy or report["arms"] != list(ARMS) or len(panel) != 8:
        raise ValueError("The CPU-qualified comparison changed")
    if wire is not None and report["grammar_sha256"]!=sha256(HERE/"moderator_compact.py"):
        raise ValueError("The CPU-qualified grammar changed")
    if sha256(corpus) != report["train_sha256"] or sha256(qualification/"panel.json") != report["panel_sha256"]:
        raise ValueError("The CPU artifacts no longer match the receipt")
    contract = git(sne,"moderator/contract.py")
    if bytes_sha(contract).hexdigest() != report["input_sha256"]["contract.py"]:
        raise ValueError("The pinned evaluation contract changed")
    dev_bytes = git(sne,"data/e01/release/dev.jsonl")
    if bytes_sha(dev_bytes).hexdigest() != report["input_sha256"]["dev.jsonl"]:
        raise ValueError("The declared development set changed")
    scope = {}
    for case in sorted(map(json.loads,dev_bytes.splitlines()), key=lambda r:r["id"]):
        scope.setdefault(case["pair"]["id"],case)
    selected = list(scope.values())[:2]
    if len(selected) != 2 or any(c["split"] != "dev" for c in selected):
        raise ValueError("Two preselected development cases from distinct pairs are required")
    module = {}
    exec(compile(contract,"E01 contract","exec"),module)
    def prompt(case):
        format_prompt=compact.messages if wire is not None else module["messages"]
        return dict(id=case["id"],messages=format_prompt(case))
    eval_prompts=[prompt(case) for case in panel]
    _, ancestor=checkpoint(bundle,NATIVE_BASE,"base")
    _, parent=checkpoint(bundle,CELL,PROFILE)
    lineage=read_json(bundle/"lineage.json")
    repo=lineage["artifacts"]["experts-halo-grpo"]["repo"]
    spec=dict(policy=policy, arms=ARMS, parent=parent, ancestor=ancestor, repo=repo,
              training_sha256=report["train_sha256"],panel_digest=report["panel_digest"],
              e01_revision=E01_REV, dev=[prompt(c) for c in selected], test=eval_prompts,
              gate="Both development responses in each arm must be complete and valid JSON under the E01 contract",
              max_seconds=timeout, reserved_generation_seconds=78*policy["max_new_tokens"]/RATE)
    if wire is not None:
        spec.update(response_contract=wire,supervised_tokens=report["cpu"]["training_supervised_tokens"],
                    grammar_sha256=report["grammar_sha256"])
    return spec,contract


def protocol(wire):
    if wire is None:
        return POLICY,TIMEOUT_SECONDS
    if wire==compact.VERSION:
        return {**POLICY,"max_new_tokens":compact.CAP},COMPACT_TIMEOUT_SECONDS
    raise ValueError("Unknown Moderator response contract")


def budget(deadline, pending, extra=0, *, rate=RATE, cap=POLICY["max_new_tokens"]):
    remaining=deadline-time.monotonic()
    required=pending*cap/rate+UPLOAD_RESERVE+extra
    if remaining<required:
        raise RuntimeError(f"Budget gate needs {required:.0f}s for {pending} generations and has {remaining:.0f}s")


def development_rate(rows):
    if len(rows)!=2 or any(row["tokens"]<1 or row["seconds"]<=0 for row in rows):
        raise ValueError("Two timed development generations are required")
    # Startup is already deducted from the deadline. Forecast the remaining decode from the warm request.
    return rows[1]["tokens"]/rows[1]["seconds"]


def upload(api, plan, name, payloads):
    operations=[CommitOperationAdd(path_in_repo=plan["prefix"]+"/"+path,path_or_fileobj=body)
                for path,body in payloads.items()]
    commit=api.create_commit(repo_id=plan["repo"],repo_type="dataset",commit_message=name,operations=operations)
    return dict(revision=commit.oid,files={path:bytes_sha(body).hexdigest() if isinstance(body,bytes) else sha256(body)
                                         for path,body in payloads.items()})


def encode(value):
    return json.dumps(value,ensure_ascii=True,sort_keys=True).encode()


def termination_ids(generation_config, tokenizer):
    configured = generation_config.eos_token_id
    ids = [configured] if isinstance(configured, int) else list(configured or [])
    if tokenizer.eos_token_id not in ids:
        ids.append(tokenizer.eos_token_id)
    if any(token is None for token in ids):
        raise ValueError("Missing Qwen4 termination token")
    return list(dict.fromkeys(ids))


def generation_evidence(tokenizer, token_ids, eos_ids, cap):
    stop_index = next((i for i, token in enumerate(token_ids) if token in eos_ids), None)
    emitted = token_ids if stop_index is None else token_ids[:stop_index + 1]
    response = tokenizer.decode(emitted if stop_index is None else emitted[:-1], skip_special_tokens=False)
    stripped = response.lstrip()
    try:
        parsed, end = json.JSONDecoder().raw_decode(stripped)
        shape = ("json_with_trailing_text" if stripped[end:].strip() else "complete_json") if isinstance(parsed, dict) else "non_object_json"
    except ValueError:
        shape = "no_complete_json_at_start"
    return dict(response=response, raw_response=tokenizer.decode(emitted, skip_special_tokens=False),
                token_ids=emitted, tokens=len(emitted), finished=stop_index is not None,
                finish_reason="eos" if stop_index is not None else "length" if len(emitted) == cap else "unknown",
                eos_ids=eos_ids, stop_token_id=None if stop_index is None else emitted[-1], json_shape=shape)


def append_generation(journal, row):
    journal.parent.mkdir(parents=True, exist_ok=True)
    with journal.open("ab") as handle:
        handle.write(encode(row) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def run_arm(node, arm, plan, deadline, pending, journal, extra=0, rate=RATE):
    import torch
    from contract import validate_answer

    tok=node.tokenizer
    policy=plan["policy"]
    cap=policy["max_new_tokens"]
    constrained=plan.get("response_contract")==compact.VERSION
    eos_ids=termination_ids(node.model.generation_config,tok)
    pad_id=node.model.generation_config.pad_token_id
    if pad_id is None:
        pad_id=eos_ids[0]
    count=0
    development=[]
    for designation, pairs in (
        ("dev",[(plan["policy"]["seeds"][0],c) for c in plan["dev"]]),
        ("test",[(seed,c) for seed in plan["policy"]["seeds"] for c in plan["test"]]),
    ):
        for seed,case in pairs:
            budget(deadline,pending,extra,rate=rate,cap=cap)
            ids=tok.apply_chat_template(case["messages"],tokenize=True,return_dict=True,return_tensors="pt",
                                        reasoning_effort="off",add_generation_prompt=True).to(node.model.device)
            torch.manual_seed(seed+int(digest(case["id"])[:7],16))
            inputs=json.loads(case["messages"][-1]["content"])
            grammar={}
            if constrained:
                options=compact.TokenGrammar(inputs,lambda value:tok.encode(value,add_special_tokens=False),
                                             tok.eos_token_id,cap)
                grammar["prefix_allowed_tokens_fn"]=options.callback(ids["input_ids"].shape[1])
            started=time.monotonic()
            with torch.inference_mode(),node.active():
                output=node.model.generate(**ids,max_new_tokens=cap,do_sample=True,
                    temperature=policy["temperature"],top_p=policy["top_p"],top_k=policy["top_k"],
                    eos_token_id=eos_ids,pad_token_id=pad_id,use_cache=True,**grammar)
            generated=output[0,ids["input_ids"].shape[1]:].tolist()
            row=dict(arm=arm,seed=seed,id=case["id"],split=designation,
                     seconds=round(time.monotonic()-started,3),
                     **generation_evidence(tok,generated,eos_ids,cap))
            append_generation(journal,row)
            count+=1
            pending-=1
            if designation=="dev":
                development.append(row)
                print("CELL_MODERATOR_DEV",arm,case["id"],row["tokens"],row["seconds"],
                      row["finish_reason"],row["stop_token_id"],row["json_shape"],flush=True)
                try:
                    if not row["finished"]:
                        raise ValueError(f"Generation stopped at {row['finish_reason']} with {row['json_shape']}")
                    answer=json.loads(row["response"])
                    if constrained:
                        answer=compact.score_adapter(answer)
                    validate_answer(answer,{e["id"] for e in inputs["evidencias"]})
                except ValueError as error:
                    raise RuntimeError(f"Predeclared development gate failed for {arm}/{case['id']}: {error}") from error
        if designation=="dev":
            measured=development_rate(development)
            # Keep the conservative planning rate unless the measured rate is lower.
            rate=min(rate,measured)
            print("CELL_MODERATOR_PROJECTION "+json.dumps(dict(arm=arm,pending=pending,warm_tokens_per_second=measured,
                cold_seconds=development[0]["seconds"],warm_seconds=development[1]["seconds"],
                planned_rate=rate,seconds_left=deadline-time.monotonic(),
                seconds_required=pending*cap/rate+UPLOAD_RESERVE+extra)),flush=True)
            budget(deadline,pending,extra,rate=rate,cap=cap)
        print("CELL_MODERATOR_PHASE",arm,designation,count,flush=True)
    return rate


def record_arm(node, arm, plan, deadline, pending, root, api, *, extra=0, rate=RATE):
    journal=root/"generation-journals"/(arm+".jsonl")
    if journal.exists():
        raise FileExistsError(journal)
    failure=None
    try:
        rate=run_arm(node,arm,plan,deadline,pending,journal,extra,rate)
    except Exception as error:
        failure=error
    if journal.is_file():
        rows=[json.loads(line) for line in journal.read_bytes().splitlines()]
        try:
            record=upload(api,plan,"Archive Moderator generations",
                {arm+".json":encode(rows),journal.name:journal})
        except Exception as error:
            if failure is not None:
                raise RuntimeError("Failed to archive local generation journal") from ExceptionGroup(
                    "Generation and journal upload failed",[failure,error])
            raise
        print("CELL_MODERATOR_ARCHIVE",arm,len(rows),record["revision"],flush=True)
    if failure is not None:
        raise failure
    if not journal.is_file():
        raise RuntimeError("Generation returned without a journal")
    return record,rate


def update(node, root, plan, deadline, rate):
    import gc
    import math
    import torch
    from datasets import Dataset
    from safetensors.torch import load_file,save_file
    from transformers import TrainerCallback,default_data_collator,set_seed
    from trl import SFTConfig
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.entrypoints.data_setup import disable_trl_dataset_prep
    from halo.trainers.sft import DistributedSFTTrainer
    from halo_sft_smoke import SyncChildren, child_rows, delta_state, frozen_state, probe_logits, sync_children

    file=root/"train-tokenized.json"
    if sha256(file)!=plan["training_sha256"]:
        raise ValueError("Masked tokenized examples differ from the sealed corpus")
    data=read_json(file)
    supervised=plan.get("supervised_tokens",5181)
    if len(data)!=64 or sum(sum(x!=-100 for x in r["labels"]) for r in data)!=supervised:
        raise ValueError("Prepared training counts changed")
    rows=[{key:r[key] for key in ("input_ids","attention_mask","labels")} for r in data]
    eos=node.tokenizer.eos_token_id
    if any(r["labels"][-1]!=eos or r["input_ids"][-1]!=eos for r in rows):
        raise ValueError("End-of-message token differs from the CPU recipe")
    seed=37
    set_seed(seed)
    node.model.add_module("cell_families",node.families)
    node.families.requires_grad_(True)
    names={key for key,param in node.model.named_parameters() if param.requires_grad}
    if names!={"cell_families."+key for key,_ in node.families.named_parameters()} or len(names)!=16:
        raise RuntimeError("Unexpected trainable 8-expert boundary")
    n=sum(p.numel() for p in node.families.parameters())
    original=frozen_state(node)
    if n!=25165824 or len(original)!=1003:
        raise RuntimeError("Unexpected frozen or trainable inventory")
    parent={k:v.detach().cpu().clone() for k,v in node.families.state_dict().items()}
    before=delta_state(node)
    parent_packed=child_rows(node)
    probe=rows[0]["input_ids"][:32]
    parent_logits=probe_logits(node,probe)
    node.model.config.use_cache=False

    class StepLimit(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            budget(deadline,26,VERIFY_RESERVE,rate=rate,cap=plan["policy"]["max_new_tokens"])
            if state.global_step%8==0:
                print("CELL_MODERATOR_STEP",state.global_step,flush=True)

    config=SFTConfig(output_dir=str(root/"trainer"),max_steps=64,per_device_train_batch_size=1,
        gradient_accumulation_steps=1,max_length=max(len(r["input_ids"]) for r in rows),
        gradient_checkpointing=False,learning_rate=1e-5,weight_decay=0,optim="adamw_torch",
        lr_scheduler_type="constant",bf16=True,use_liger_kernel=False,remove_unused_columns=False,
        save_strategy="no",logging_steps=1,report_to=[],disable_tqdm=True,seed=seed)
    disable_trl_dataset_prep(config)
    trainer=DistributedSFTTrainer(model=node.model,args=config,train_dataset=Dataset.from_list(rows),
        processing_class=node.tokenizer,data_collator=default_data_collator,
        parallelism_config=ParallelismConfig(use_grouped_gemm=False),moe_balancing="none",
        callbacks=[SyncChildren(node),StepLimit()])
    with node.active():
        result=trainer.train()
    if result.global_step!=64 or not math.isfinite(result.training_loss):
        raise RuntimeError("The prescribed Halo SFT did not complete")
    changed=delta_state(node)
    packed=child_rows(node)
    if changed==before or frozen_state(node)!=original:
        raise RuntimeError("SFT did not preserve the frozen inventory")
    reference=probe_logits(node,probe)
    delta=root/"experts-moderator-e01.safetensors"
    save_file({"hereditary."+k:v.detach().cpu().contiguous() for k,v in node.families.state_dict().items()},str(delta))
    del trainer
    gc.collect()
    node.families.load_state_dict(parent,strict=True)
    sync_children(node)
    if delta_state(node)!=before or child_rows(node)!=parent_packed:
        raise RuntimeError("The resident parent cannot be restored exactly")
    torch.testing.assert_close(probe_logits(node,probe),parent_logits,rtol=0,atol=0)
    node.families.load_state_dict({k.removeprefix("hereditary."):v for k,v in load_file(str(delta)).items()},strict=True)
    sync_children(node)
    if delta_state(node)!=changed or child_rows(node)!=packed or frozen_state(node)!=original:
        raise RuntimeError("The reloaded descendant differs from the trained descendant")
    torch.testing.assert_close(probe_logits(node,probe),reference,rtol=0,atol=0)
    node.families.requires_grad_(False)
    delattr(node.model,"cell_families")
    node.model.config.use_cache=True
    return delta,dict(parent=plan["parent"],steps=64,supervised_tokens=supervised,trainable=n,frozen=1003,
        frozen_changed=0,restore_parent_logits_exact=True,reload_delta_logits_exact=True,
        delta_sha256=sha256(delta),loss=result.training_loss,optimizer="adamw_torch",lr=1e-5,seed=seed)


def worker(root):
    from cell_genesis import load

    plan=read_json(root/"moderator-plan.json")
    policy,timeout=protocol(plan.get("response_contract"))
    if plan["policy"]!=policy or plan["max_seconds"]!=timeout:
        raise ValueError("The worker no longer matches the frozen protocol")
    if plan.get("response_contract") is not None and plan["grammar_sha256"]!=sha256(HERE/"moderator_compact.py"):
        raise ValueError("The worker grammar differs from the CPU-qualified grammar")
    actual_timeout=int(os.environ.get("CELL_MODERATOR_TIMEOUT_SECONDS",timeout))
    if not 0<actual_timeout<=timeout:
        raise ValueError("Provider time limit exceeds the sealed plan")
    deadline=float(os.environ["CELL_MODERATOR_STARTED"])+actual_timeout-30
    if (checkpoint(root,CELL,PROFILE)[1]!=plan["parent"]
            or checkpoint(root,NATIVE_BASE,"base")[1]!=plan["ancestor"]):
        raise ValueError("Model fingerprint changed")
    api=HfApi(token=os.environ.pop("CELL_MODERATOR_TOKEN"))
    if not api.dataset_info(plan["repo"]).private:
        raise ValueError("Trajectory storage must stay private")
    base=load(root,NATIVE_BASE,"base",offline=True)
    records={}
    records[ARMS[0]],rate=record_arm(base,ARMS[0],plan,deadline,78,root,api,
        extra=TRAIN_AND_VERIFY_RESERVE+80)
    parent=load(root,CELL,PROFILE,offline=True,resident=base)
    records[ARMS[1]],rate=record_arm(parent,ARMS[1],plan,deadline,52,root,api,
        extra=TRAIN_AND_VERIFY_RESERVE+40,rate=rate)
    budget(deadline,26,TRAIN_AND_VERIFY_RESERVE,rate=rate,cap=policy["max_new_tokens"])
    delta,measurement=update(parent,root,plan,deadline,rate)
    records["candidate"]=upload(api,plan,"Freeze and verify Cell Moderator checkpoint",
        {delta.name:delta,"measurement.json":encode(measurement)})
    records[ARMS[2]],_=record_arm(parent,ARMS[2],plan,deadline,26,root,api,rate=rate)
    print(MARKER+json.dumps(dict(records=records,measurement=measurement)),flush=True)


def package(bundle, out, sne):
    from qualify_h100 import SCRIPT, archive
    plan, contract=seal(bundle,out,sne)
    if plan.get("response_contract") is not None and digest(read_json(out/"frozen-plan.json"))!=digest(plan):
        raise ValueError("The compact launch differs from the precommitted plan")
    plan["prefix"]="cell-moderator-e01/"+digest(plan)[:12]+"-"+uuid4().hex[:6]
    shell,_,_=SCRIPT.rpartition("unset HF_TOKEN")
    shell+='export CELL_MODERATOR_TOKEN="$HF_TOKEN"\nunset HF_TOKEN\nexec python -u runtime/moderator_job.py worker\n'
    extras={"moderator-plan.json":encode(plan),"train-tokenized.json":(out/"train-tokenized.json").read_bytes(),
            "runtime/contract.py":contract}
    for name in ("moderator_cpu.py","moderator_job.py","moderator_compact.py","halo_sft_smoke.py","cell_genesis.py"):
        extras["runtime/"+name]=(HERE/name).read_bytes()
    packed=archive(bundle,extra_files=extras,run_script=shell)
    from io import BytesIO
    with TemporaryDirectory() as scratch, ZipFile(BytesIO(packed)) as source:
        if len(set(source.namelist())) != len(source.namelist()):
            raise ValueError("Packaged job has duplicate paths")
        source.extractall(scratch)
        subprocess.run([sys.executable,"-P","-c","import sys;sys.path.insert(0,sys.argv[1]);import moderator_job",
                        str(Path(scratch)/"runtime")],cwd=scratch,check=True)
    return plan,packed


def launch(bundle, qualified, sne, out, *, recover=None):
    from qualify_h100 import IMAGE
    from qualify_h200_hf import ENTRYPOINT, monitor
    image=IMAGE.rsplit(":",1)[0]+"@sha256:3defddf3fa00265119fd36cb1914f045ac9ea94c78027fb5acd050e0c30eb112"
    plan,packed=package(bundle,qualified,sne)
    api=HfApi()
    tariff=next(item for item in api.list_jobs_hardware() if item.name=="h200")
    if tariff.unit_label!="minute" or not 0<tariff.unit_cost_usd<=5/60 or not api.dataset_info(plan["repo"]).private:
        raise ValueError("The approved compute price or artifact visibility changed")
    timeout=plan["max_seconds"]
    prior_seconds=0
    if recover is not None:
        prior=read_json(recover/"hf-receipt.json")
        previous_plan=read_json(recover/"plan.json")
        log=(recover/"probe.log").read_text(encoding="utf8")
        job=api.inspect_job(job_id=prior["job_id"])
        if (job.status.stage!="ERROR" or not job.started_at or not job.finished_at
                or digest({k:v for k,v in plan.items() if k!="prefix"})!=digest({k:v for k,v in previous_plan.items() if k!="prefix"})
                or "RuntimeError: Budget gate needs" not in log
                or "CELL_MODERATOR_ARCHIVE qwen4-base 2 " not in log
                or "CELL_MODERATOR_PHASE qwen4-base test" in log
                or "CELL_MODERATOR_STEP" in log or prior.get("recovered_from")):
            raise ValueError("Only the confirmed cold-start forecast failure can be recovered")
        prior_seconds=(job.finished_at-job.started_at).total_seconds()
        timeout=floor(timeout-prior_seconds)
        if timeout<plan["reserved_generation_seconds"]+TRAIN_AND_VERIFY_RESERVE+UPLOAD_RESERVE:
            raise ValueError("The remaining approved GPU time is too short for recovery")
    out.mkdir(parents=True,exist_ok=False)
    write(out/"plan.json",plan)
    entry=ENTRYPOINT.replace("import os, subprocess, sys","import os, subprocess, sys, time\n"
        'os.environ["CELL_MODERATOR_STARTED"] = str(time.monotonic())')
    job=api.run_job(image=image,command=["python","-u","-c",entry,b64encode(packed).decode()],flavor="h200",
        timeout=f"{timeout}s",scheduling_timeout="3m",attempts=1,name="cell-genesis-moderator-e01",
        labels={"cell-phase":"moderator-e01"},env={"HF_XET_HIGH_PERFORMANCE":"1",
            "HF_HUB_DISABLE_PROGRESS_BARS":"1","CELL_STAGE_PROFILES":json.dumps({CELL:PROFILE}),
            "CELL_MODERATOR_TIMEOUT_SECONDS":str(timeout)},
        secrets={"HF_TOKEN":get_token()})
    receipt=dict(job_id=job.id,url=job.url,price_usd_per_hour=5,maximum_gpu_usd=(timeout+prior_seconds)*5/3600,
                 timeout_seconds=timeout,prior_runtime_seconds=prior_seconds,
                 archive_sha256=bytes_sha(packed).hexdigest())
    if recover is not None:
        receipt["recovered_from"]=prior["job_id"]
    write(out/"hf-receipt.json",receipt)
    print(job.url,flush=True)
    monitor(api,out,receipt,MARKER)


def score_on_daytona(sne, qualified, out):
    from daytona.v0 import CreateSandboxFromImageParams, Image

    sys.path.insert(0,str(HERE.parent))
    from daytona_judge import client

    service=client()
    box=service.create(CreateSandboxFromImageParams(image=Image.base("python:3.12-slim-bookworm"),
        ephemeral=True,public=False,auto_stop_interval=5,ttl_minutes=10),timeout=160)
    remote="/tmp/cell-moderator-score"
    try:
        ready=box.process.exec(f"mkdir -p {remote}",timeout=20)
        if ready.exit_code:
            raise RuntimeError(ready.result)
        assets={name:(HERE/name).read_bytes() for name in ("moderator_cpu.py","moderator_compact.py","bundle.py","evaluate.py","policy.py")}
        assets["contract.py"]=git(sne,"moderator/contract.py")
        for name in ("panel.json","qualification.json"):
            assets[name]=(qualified/name).read_bytes()
        assets["generations.json"]=(out/"generations.json").read_bytes()
        for path,body in assets.items():
            box.fs.upload_file(body,remote+"/"+path)
        result=box.process.exec(
            f"cd {remote} && python moderator_cpu.py score contract.py . generations.json scores.json",timeout=60)
        if result.exit_code:
            raise RuntimeError(result.result)
        (out/"scores.json").write_bytes(box.fs.download_file(remote+"/scores.json"))
        write(out/"judge-receipt.json",dict(sandbox=box.id,scores_sha256=sha256(out/"scores.json")))
    finally:
        service.delete(box)


def collect(sne, qualified, out):
    plan=read_json(out/"plan.json")
    result=read_json(out/"result.json")
    rows=[]
    for arm in ARMS:
        record=result["records"][arm]
        file=arm+".json"
        source=Path(hf_hub_download(plan["repo"],plan["prefix"]+"/"+file,revision=record["revision"],repo_type="dataset"))
        if sha256(source)!=record["files"][file]:
            raise ValueError("Generation archive mismatch")
        rows.extend(a for a in read_json(source) if a["split"]=="test")
    candidate=result["records"]["candidate"]
    file="experts-moderator-e01.safetensors"
    delta=Path(hf_hub_download(plan["repo"],plan["prefix"]+"/"+file,revision=candidate["revision"],repo_type="dataset"))
    if sha256(delta)!=candidate["files"][file] or sha256(delta)!=result["measurement"]["delta_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    write(out/"generations.json",rows)
    score_on_daytona(sne,qualified,out)
    print(json.dumps(read_json(out/"scores.json"),ensure_ascii=True),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","worker","launch","collect"))
    parser.add_argument("paths",nargs="*",type=Path)
    parser.add_argument("--recover",type=Path)
    args=parser.parse_intermixed_args()
    if args.action=="check":
        spec,payload=package(*args.paths)
        print(json.dumps(dict(dev=[c["id"] for c in spec["dev"]],tests=len(spec["test"]),arms=spec["arms"],
                              generation_seconds=spec["reserved_generation_seconds"],archive_bytes=len(payload))))
    else:
        {"worker":lambda:worker(Path("/tmp/cell-cg01")),"launch":lambda:launch(*args.paths,recover=args.recover),
         "collect":lambda:collect(*args.paths)}[args.action]()
