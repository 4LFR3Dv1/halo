"""Qualify three paired E01 inference repetitions on the historical Halo image."""
import argparse
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

SOURCE = "1ee5c5b7bdd818f1067d57b9653788fb15e67f47"
HALO_BASE = "d18283633f241412d888c2d9a3c3858698be38bd"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
REPO = "4lFREDv3/sne-moderator-sm-e01"
TIMEOUT = 480
MARKER = "SM_E01_REPEATS "
TEST_PATH = "data/e01/execution/evaluation/frozen-test.json"
PERSISTENCE = "data/e01/execution/training/persistence.json"
TEMPLATE_PATH = "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja"
SEEDS = (205,29,47)
BOOTSTRAP = """
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys, tempfile, zipfile
payload=b64decode(sys.argv[1],validate=True)
if sha256(payload).hexdigest()!=sys.argv[2]:
    raise ValueError("Invalid bundle hash")
with tempfile.TemporaryDirectory(prefix="sm-e01-repeats-") as folder:
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        archive.extractall(folder)
    sys.path.insert(0,folder)
    from e01_repeat import worker
    worker(Path(folder),sys.argv[3])
"""


def git(repo, *args):
    return subprocess.check_output(["git","-C",str(repo),*args])


def package(sne, halo):
    files=("moderator","data/e01/release/manifest.json","data/e01/release/halo-train.jsonl",
           "data/gibench-v1.lock.json","data/gibench-v1-eval.jsonl",TEST_PATH,PERSISTENCE)
    template=git(halo,"show",f"{HALO_BASE}:{TEMPLATE_PATH}")
    tracked=git(sne,"archive","--format=zip",SOURCE,*files)
    with ZipFile(BytesIO(tracked)) as archive:
        historical=json.loads(archive.read(TEST_PATH))
        if sha256(template).hexdigest()!=historical["template_sha256"]:
            raise ValueError("Halo template differs from the E01 evaluation")
    with BytesIO() as buf:
        buf.write(tracked)
        with ZipFile(buf,"a",compression=ZIP_DEFLATED) as archive:
            archive.writestr("e01_repeat.py",Path(__file__).read_bytes())
            archive.writestr(TEMPLATE_PATH,template)
        result=buf.getvalue()
    with TemporaryDirectory() as work, ZipFile(BytesIO(result)) as archive:
        archive.extractall(work)
        subprocess.run(["python","-P","-c",
            "import sys;sys.path.insert(0,sys.argv[1]);import e01_repeat;import moderator.e01_experiment",work],
            cwd=work,check=True)
    return result


def worker(root,prefix,*,local_checkpoint=None,local_output=None):
    import gc
    import os
    import torch
    import transformers
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer,GenerationConfig,Mxfp4Config
    from moderator.assess import run as assess
    from moderator.contract import read_cases
    from moderator.corpus import digest,read_lock
    from moderator.e01_experiment import MODEL,REVISION,EVALUATION,checkpoint_files,file_sha,final_channel,merged_model_view
    from moderator.e01_hf import hardware,prefetch

    gpus=hardware()
    if len(gpus)!=1 or "H200" not in gpus[0]:
        raise ValueError("Expected a single H200 and an isolated result prefix")
    document=json.loads((root/TEST_PATH).read_bytes())
    receipt=json.loads((root/PERSISTENCE).read_bytes())
    frozen=read_lock(root/"data/gibench-v1.lock.json")
    manifest=root/"data/e01/release/manifest.json"
    if (file_sha(root/TEMPLATE_PATH)!=document["template_sha256"]
            or document["base_revision"]!=REVISION or document["eval"]!=EVALUATION
            or document["versions"]!={"torch":torch.__version__,"transformers":transformers.__version__}
            or file_sha(manifest)!=document["qualified_manifest_sha256"]
            or file_sha(frozen)!=json.loads(manifest.read_bytes())["evaluation_sha256"]):
        raise ValueError("The historical evaluation environment or panel changed")
    cases=read_cases([frozen])
    api=None
    if local_checkpoint is None:
        if not prefix.startswith("e01/repeats-v1/"):
            raise ValueError("Unexpected result prefix")
        token=os.environ.pop("HF_TOKEN")
        api=HfApi(token=token)
        if not api.repo_info(REPO).private:
            raise ValueError("The evaluation archive must remain private")
        checkpoint=Path(snapshot_download(REPO,revision=receipt["revision"],token=token,
                                         allow_patterns=[receipt["path"]+"/**"])) / receipt["path"]
    else:
        checkpoint=local_checkpoint.resolve(strict=True)
        local_output.mkdir(parents=True,exist_ok=False)
    for name,file in receipt["files"].items():
        if file_sha(checkpoint/name)!=file["sha256"]:
            raise ValueError(f"Checkpoint integrity error: {name}")
    if checkpoint_files(checkpoint)!=document["checkpoint_files"]:
        raise ValueError("The checkpoint differs from the evaluated E01 artifact")
    print("SM_E01_CHECKPOINT_VERIFIED",receipt["revision"],flush=True)
    prefetch()
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    tokenizer.chat_template=(root/TEMPLATE_PATH).read_text(encoding="utf8")
    config=GenerationConfig.from_pretrained(MODEL,revision=REVISION)
    config.do_sample=False
    config.max_new_tokens=1600
    references={}
    encodings={}
    summaries={}
    signature=None
    for name,arm in document["results"].items():
        references[name]={x["id"]:x["input_sha256"] for x in arm["rows"]}
    with merged_model_view(checkpoint) as merged:
        for arm,location,extra in (
            ("base",MODEL,dict(revision=REVISION,quantization_config=Mxfp4Config(dequantize=True))),
            ("checkpoint",merged,{}),
        ):
            model,report=AutoModelForCausalLM.from_pretrained(location,device_map={"":0},dtype=torch.bfloat16,
                attn_implementation="eager",output_loading_info=True,**extra)
            if any(report.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys","error_msgs")):
                raise ValueError(f"Incomplete {arm} checkpoint load")
            model.eval()
            descriptor=sorted((key,tuple(p.shape),str(p.dtype),str(p.device)) for key,p in model.named_parameters())
            if any(p[-1]!="cuda:0" for p in descriptor) or signature is not None and signature!=descriptor:
                raise ValueError("The two arms must use the same model layout and H200 device")
            signature=descriptor
            payload=[]
            for replicate,seed in enumerate(SEEDS,1):
                torch.manual_seed(seed)

                def generate(request):
                    key=digest(request["messages"])
                    if key not in encodings:
                        encodings[key]=tokenizer.apply_chat_template(request["messages"],tokenize=True,return_dict=True,
                            return_tensors="pt",add_generation_prompt=True,reasoning_effort="low")
                    encoded=encodings[key].to(model.device)
                    started=time.monotonic()
                    with torch.inference_mode():
                        tokens=model.generate(**encoded,generation_config=config)[0,encoded["input_ids"].shape[1]:]
                    text=tokenizer.decode(tokens,skip_special_tokens=False)
                    return dict(model=arm,choices=[dict(message=dict(content=final_channel(text)))],
                                usage=dict(prompt_tokens=encoded["input_ids"].shape[1], completion_tokens=tokens.numel(),
                                           generation_seconds=time.monotonic()-started))

                result=assess(cases,arm,generate)
                if {x["id"]:x["input_sha256"] for x in result["rows"]}!=references[arm]:
                    raise ValueError("The repeated prompts differ from historical E01 inputs")
                metrics=result["metrics"]
                payload.append(dict(repetition=replicate,seed=seed,**result))
                print("SM_E01_ARM",arm,replicate,metrics["grounded_accuracy"],flush=True)
            arm_bytes=(json.dumps(payload,ensure_ascii=True)+"\n").encode()
            artifact=dict(sha256=sha256(arm_bytes).hexdigest(),metrics=[r["metrics"] for r in payload])
            if api is None:
                path=local_output/f"{arm}.json"
                path.write_bytes(arm_bytes)
                artifact["path"]=path.name
            else:
                path=f"{prefix}/{arm}.json"
                commit=api.upload_file(repo_id=REPO,path_in_repo=path,path_or_fileobj=arm_bytes,
                                       commit_message=f"Archive three E01 {arm} inference repetitions")
                artifact.update(revision=commit.oid,path=path)
            summaries[arm]=artifact
            del model
            gc.collect()
            torch.cuda.empty_cache()
    tokens={k:digest(v["input_ids"].tolist()) for k,v in encodings.items()}
    if document["tokenized_inputs_sha256"]!=tokens:
        raise ValueError("Tokenization differs from the original E01 evaluation")
    output=dict(protocol=EVALUATION,checkpoint=receipt["revision"],baseline=REVISION,seeds=SEEDS,arms=summaries)
    body=(json.dumps(output,ensure_ascii=True)+"\n").encode()
    if api is None:
        (local_output/"receipt.json").write_bytes(body)
    else:
        report=api.upload_file(repo_id=REPO,path_in_repo=prefix+"/receipt.json",path_or_fileobj=body,
                               commit_message="Verify paired E01 inference repetitions")
        output["revision"]=report.oid
    print(MARKER+json.dumps(output,ensure_ascii=True),flush=True)


def launch(sne,halo,output,*,recover_image=None):
    from huggingface_hub import HfApi,get_token
    from uuid import uuid4
    from qualify_h200_hf import monitor,write_json

    data=package(sne,halo)
    prefix="e01/repeats-v1/"+uuid4().hex[:10]
    api=HfApi()
    tariff=next(item for item in api.list_jobs_hardware() if item.name=="h200")
    if tariff.unit_label!="minute" or not 0<tariff.unit_cost_usd<=5/60 or not api.repo_info(REPO).private:
        raise ValueError("The approved H200 rate or checkpoint visibility changed")
    image=IMAGE
    if recover_image is not None:
        from urllib.request import Request,urlopen

        prior=json.loads((recover_image/"hf-receipt.json").read_text(encoding="utf8"))
        previous=api.inspect_job(job_id=prior["job_id"])
        if (previous.status.stage!="ERROR" or previous.started_at is not None
                or "429 Too Many Requests" not in (previous.status.message or "")
                or prior.get("image")!=IMAGE or prior.get("recovered_from")):
            raise ValueError("Retry requires the original unstarted registry rate-limit error")
        registry="https://public.ecr.aws"
        with urlopen(registry+"/token/?service=public.ecr.aws&scope=repository:whitecircle/halo:pull",timeout=15) as response:
            registry_token=json.load(response)["token"]
        request=Request(registry+"/v2/whitecircle/halo/manifests/hopper-1.3.0",
            headers={"Authorization":"Bearer "+registry_token,
                     "Accept":"application/vnd.docker.distribution.manifest.v2+json"})
        with urlopen(request,timeout=15) as response:
            if sha256(response.read()).hexdigest()!=IMAGE.split("sha256:")[1]:
                raise ValueError("The released tag differs from the pinned historical image")
        image=IMAGE.split("@")[0]+":hopper-1.3.0"
    output.mkdir(parents=True,exist_ok=False)
    bundle_hash=sha256(data).hexdigest()
    receipt=dict(prefix=prefix,source=SOURCE,base_commit=HALO_BASE,image=image,timeout_seconds=TIMEOUT,
                 maximum_gpu_usd=.75,attempts=1,archive_sha256=bundle_hash)
    if recover_image is not None:
        receipt.update(recovered_from=previous.id,resolved_image=IMAGE)
    write_json(output/"hf-receipt.json",receipt)
    job=api.run_job(image=image,command=["python","-u","-c",BOOTSTRAP,base64.b64encode(data).decode(),bundle_hash,prefix],
        flavor="h200",timeout=f"{TIMEOUT}s",scheduling_timeout="3m",attempts=1,name="sne-moderator-e01-repeat-qualification",
        env={"HF_XET_HIGH_PERFORMANCE":"1","HF_HUB_DISABLE_PROGRESS_BARS":"1","HF_HUB_DOWNLOAD_TIMEOUT":"120"},
        secrets={"HF_TOKEN":get_token()})
    receipt.update(job_id=job.id,url=job.url)
    write_json(output/"hf-receipt.json",receipt)
    print(job.url,flush=True)
    monitor(api,output,receipt,MARKER)


def verify(sne,output):
    from huggingface_hub import hf_hub_download
    from types import ModuleType

    receipt=json.loads((output/"hf-receipt.json").read_bytes())
    run=json.loads((output/"result.json").read_bytes())
    if receipt["stage"]!="COMPLETED" or run["seeds"]!=list(SEEDS):
        raise ValueError("Expected the completed three-repetition job")
    contract=ModuleType("e01_contract")
    exec(compile(git(sne,"show",f"{SOURCE}:moderator/contract.py"),"pinned E01 contract","exec"),contract.__dict__)
    raw=git(sne,"show",f"{SOURCE}:data/gibench-v1-eval.jsonl")
    lock=json.loads(git(sne,"show",f"{SOURCE}:data/gibench-v1.lock.json"))
    if sha256(raw).hexdigest()!=lock["sha256"]:
        raise ValueError("The GIBench digest changed")
    cases={row["id"]:row for row in map(json.loads,raw.splitlines())}
    arms={}
    for name,artifact in run["arms"].items():
        file=Path(hf_hub_download(REPO,artifact["path"],revision=artifact["revision"]))
        body=file.read_bytes()
        if sha256(body).hexdigest()!=artifact["sha256"]:
            raise ValueError(f"Private evidence digest changed for {name}")
        repetitions=json.loads(body)
        if [rep["seed"] for rep in repetitions]!=list(SEEDS):
            raise ValueError(f"Missing paired repetitions for {name}")
        records=[]
        for rep in repetitions:
            rows=rep["rows"]
            if len(rows)!=lock["cases"] or {row["id"] for row in rows}!=cases.keys():
                raise ValueError(f"Incomplete archived cases for {name}")
            m=contract.metrics([contract.response_score(cases[row["id"]],row["answer"]) for row in rows])
            if any(rep["metrics"][key]!=value for key,value in m.items() if key!="mean_latency_seconds"):
                raise ValueError(f"Replayed metric differs for {name}")
            records.append(dict(seed=rep["seed"],cases=len(rows),
                verdict=round(m["accuracy"]*len(rows)),grounded=round(m["grounded_accuracy"]*len(rows)),
                invalid=m["invalid_count"],unsupported_acceptance=m["unsupported_acceptance"]))
        arms[name]=records
    summary=dict(arms=arms,receipt_revision=run["revision"],gpu_cost_usd=receipt["runtime_cost_estimate_usd"],
                 gpu_seconds=receipt["provider_runtime_seconds"],job=receipt["job_id"])
    (output/"verified-summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","launch","judge","verify"))
    parser.add_argument("sne",type=Path)
    parser.add_argument("halo",type=Path)
    parser.add_argument("output",type=Path,nargs="?")
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--recover-image",type=Path)
    args=parser.parse_intermixed_args()
    if args.action=="check":
        print("Bundle SHA-256",sha256(package(args.sne,args.halo)).hexdigest())
    elif args.action=="verify":
        verify(args.sne,args.output)
    elif args.action=="judge":
        if args.checkpoint is None or args.output is None:
            parser.error("judge requires a verified checkpoint directory and an output directory")
        with TemporaryDirectory() as work, ZipFile(BytesIO(package(args.sne,args.halo))) as archive:
            archive.extractall(work)
            import sys
            sys.path.insert(0,work)
            worker(Path(work),"",local_checkpoint=args.checkpoint,local_output=args.output)
    else:
        launch(args.sne,args.halo,args.output,recover_image=args.recover_image)
