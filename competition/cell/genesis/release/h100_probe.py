"""Measure two frozen Genesis profiles on a single GPU."""
import gc
import json
from pathlib import Path
import subprocess
import sys
from threading import Event,Thread
import time

import torch

from bundle import read_json,sha256
from cell_genesis import load

BUNDLE=Path(sys.argv[1])
OUTPUT=Path(sys.argv[2])
CHOICES={"Cell-Genesis-35B-Hereditary":"post-grpo","Cell-Genesis-36B":"integrated-auxiliary"}
PROMPT=("Write a JavaScript function ranks(values) that returns ranks in the original order. Rank from smallest "
        "to largest starting at one. Values that are equal receive the average of the positions they occupy. "
        "Preserve the input array. Return only the function.")


def persist(data):
    tmp=OUTPUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    tmp.replace(OUTPUT)
    print("CG01_RECORD",json.dumps(data,separators=(",",":")),flush=True)


def memory_mib():
    cmd=["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"]
    return int(subprocess.check_output(cmd,text=True,timeout=5).splitlines()[0])


def measured(function):
    samples=[]
    stop=Event()
    def poll():
        while not stop.is_set():
            try:
                samples.append(memory_mib())
            except (OSError,ValueError,subprocess.SubprocessError):
                pass
            stop.wait(.5)
    watcher=Thread(target=poll,daemon=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    watcher.start()
    try:
        outcome=function()
        torch.cuda.synchronize()
    finally:
        stop.set()
        watcher.join(6)
    mib=1<<20
    return outcome,dict(seconds=round(time.monotonic()-start,4),
                       torch_peak_allocated_mib=round(torch.cuda.max_memory_allocated()/mib,2),
                       torch_peak_reserved_mib=round(torch.cuda.max_memory_reserved()/mib,2),
                       gpu_peak_sampled_mib=max(samples) if samples else None)


def one(model_name,profile,result):
    entry=result["profiles"].setdefault(model_name,{"profile":profile,"state":"loading","results":{}})
    persist(result)
    print("LOAD",model_name,profile,flush=True)
    node,timing=measured(lambda:load(BUNDLE,model_name,profile,offline=True))
    entry["load"]=timing
    entry["state"]="measuring"
    persist(result)
    tok=node.tokenizer
    eos=tok.eos_token_id
    close=tok.convert_tokens_to_ids("</think>")
    for name,effort,cap in (("short","off",96),("xhigh","xhigh",768)):
        torch.manual_seed(10673)
        output,measurement=measured(lambda:node.generate(PROMPT,effort=effort,max_new_tokens=cap,
                  do_sample=effort=="xhigh",temperature=.7,top_p=1.,top_k=0,
                  pad_token_id=eos,eos_token_id=eos))
        seq=output[0].tolist()
        prompt_tokens=len(tok.apply_chat_template([{"role":"user","content":PROMPT}],tokenize=True,return_dict=True,
                          reasoning_effort=effort,add_generation_prompt=True)["input_ids"])
        entry["results"][name]=measurement|dict(generation_cap=cap,prompt_tokens=prompt_tokens,
               output_tokens=len(seq),tokens_per_second=round(len(seq)/measurement["seconds"],2),
               eos=eos in seq,reasoning_closed=close in seq if effort=="xhigh" else None)
        print("GEN",model_name,name,json.dumps(entry["results"][name]),flush=True)
        persist(result)
        del output
    for n in (4096,16384,32768):
        print("PREFILL",model_name,n,flush=True)
        ids=tok.encode("function rank(values) { return values.map(x => x + 1); }\n",add_special_tokens=False)
        sequence=(ids*((n+len(ids)-1)//len(ids)))[:n]
        token_ids=torch.tensor([sequence],device="cuda")
        try:
            def prefill():
                with torch.inference_mode(),node.active():
                    packet=node.model(input_ids=token_ids,use_cache=True,logits_to_keep=1)
                    return len(getattr(packet.past_key_values,"layers",()))
            cache,timing=measured(prefill)
            entry["results"]["prefill_"+str(n)]=timing|dict(tokens=n,cache_layers=cache,state="ok")
        except torch.cuda.OutOfMemoryError:
            entry["results"]["prefill_"+str(n)]=dict(tokens=n,state="oom",
                         torch_peak_reserved_mib=round(torch.cuda.max_memory_reserved()/(1<<20),2))
            torch.cuda.empty_cache()
            break
        finally:
            del token_ids
            persist(result)
    entry["state"]="complete"
    persist(result)
    del node


if __name__=="__main__":
    gpu=torch.cuda.get_device_properties(0)
    result=dict(gpu=gpu.name,gpu_total_mib=round(gpu.total_memory/(1<<20),2),torch=torch.__version__,
                lineage_sha256=sha256(BUNDLE/"lineage.json"),profiles={})
    persist(result)
    for model_name,profile in CHOICES.items():
        try:
            one(model_name,profile,result)
        except torch.cuda.OutOfMemoryError as error:
            result["profiles"][model_name].update(state="oom",error=str(error))
            persist(result)
            print("OOM",model_name,flush=True)
        except Exception as error:
            result["profiles"][model_name].update(state="error",error=f"{type(error).__name__}: {error}")
            persist(result)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    if any(entry["state"] != "complete" for entry in result["profiles"].values()):
        raise SystemExit(1)
