"""One stage per OS process to free all model and trainer allocations between stages."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import yaml
from peft import PeftModel
from transformers import AutoTokenizer, set_seed
from halo.model_loading.model_preparation import auto_load_model, resolve_build_config, apply_family_patches
from halo.model_loading.finalization import finalize_loaded_model

ROOT=Path(os.environ.get('CELL_FROZEN','/cell/frozen'))
OUT=Path(os.environ['CELL_OUTPUT'])
MODEL=os.environ['CELL_MODEL']
P=json.loads((ROOT/'protocol.json').read_text())

def read_rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

def adapter():
    candidates=[p.parent for p in (OUT/'sft').rglob('adapter_config.json') if (p.parent/'adapter_model.safetensors').is_file()]
    if not candidates:raise RuntimeError('Could not find saved adapter')
    return max(candidates,key=lambda p:(p.name=='sft',int(p.name.split('-')[-1]) if p.name.startswith('checkpoint-') else 0))

def train():
    marker=OUT/'trained.json'
    if marker.is_file():
        assert (adapter()/'adapter_model.safetensors').stat().st_size==json.loads(marker.read_text())['bytes']
        return
    rows=read_rows(ROOT/'train.jsonl')
    dataset=OUT/'sft-input.jsonl'
    dataset.write_text(''.join(json.dumps(dict(r,effort='off'))+'\n' for r in rows))
    cfg=yaml.safe_load(Path('/workspace/examples/sft/qwen4/qwen4-35b-a3b-1gpu-lora.yaml').read_text())
    cfg.update(P['sft_overrides'])
    cfg.update(model_name_or_path=MODEL,dataset=[str(dataset)],output_dir=str(OUT/'sft'),reasoning_effort_field='effort')
    recipe=OUT/'sft.yaml';recipe.write_text(yaml.safe_dump(cfg))
    cmd=['halo','launch','sft',str(recipe)]
    with (OUT/'train.log').open('a') as log:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
        for line in proc.stdout:
            log.write(line); log.flush(); print(line.rstrip(),flush=True)
        if proc.wait():raise RuntimeError('Halo SFT failed')
    from safetensors import safe_open
    f=adapter()/'adapter_model.safetensors'
    with safe_open(str(f),framework='pt',device='cpu') as weights:
        bs=[k for k in weights.keys() if 'lora_B' in k]
        assert bs and any(torch.count_nonzero(weights.get_tensor(k)).item()>0 for k in bs)
    marker.write_text(json.dumps({'adapter':str(f.parent),'bytes':f.stat().st_size,'b_tensors':len(bs),'sha256':hashlib.file_digest(f.open('rb'),'sha256').hexdigest()}))

def evaluate(phase):
    rows=read_rows(ROOT/'eval.jsonl')
    file=OUT/(phase+'.jsonl')
    done={(x['id'],x['seed']) for x in read_rows(file)} if file.exists() else set()
    if len(done)==len(rows)*len(P['seeds']):return
    cfg=resolve_build_config(MODEL,revision=None,trust_remote_code=False)
    implementation=apply_family_patches(cfg,'sdpa') or 'sdpa'
    model=auto_load_model(MODEL,config=cfg,text_only=True,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation=implementation)
    finalize_loaded_model(model,weights_dir=MODEL)
    if phase!='base':
        model=PeftModel.from_pretrained(model,str(adapter()),is_trainable=False)
        if phase=='removed':
            model=model.unload()
            assert not any('lora_' in k for k,_ in model.named_parameters())
    tok=AutoTokenizer.from_pretrained(MODEL,subfolder='tokenizer-compat',trust_remote_code=False)
    model.eval()
    print('Loaded',phase,torch.cuda.get_device_name(0),flush=True)
    with file.open('a',buffering=1) as f, torch.inference_mode():
        for row in rows:
            encoded=tok.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=True,reasoning_effort='off',return_tensors='pt',return_dict=True).to('cuda')
            for seed in P['seeds']:
                if (row['id'],seed) in done:continue
                set_seed(seed)
                start=time.monotonic()
                ids=model.generate(**encoded,do_sample=True,temperature=P['temperature'],top_p=P['top_p'],top_k=0,
                                   max_new_tokens=P['max_new_tokens'],eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id)
                new=ids[0,encoded['input_ids'].shape[-1]:].tolist()
                answer=tok.decode(new,skip_special_tokens=True)
                f.write(json.dumps(dict(phase=phase,id=row['id'],seed=seed,answer=answer,token_ids=new,seconds=time.monotonic()-start))+'\n')
            print(phase,row['id'],flush=True)

if __name__=='__main__':
    for name,digest in P['input_sha256'].items():
        actual=(ROOT/name).read_bytes().replace(b'\r\n',b'\n')
        assert hashlib.sha256(actual).hexdigest()==digest
    stage=sys.argv[1]
    if stage=='train':train()
    else:evaluate(stage)
