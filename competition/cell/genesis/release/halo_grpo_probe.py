"""One matched update from post-PSD. Run inside the pinned Halo H200 image."""

import gc
import json
import math
import os
from pathlib import Path
import time
from zipfile import ZipFile

from datasets import Dataset
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from safetensors.torch import load_file, save_file
import torch
from transformers import set_seed

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo_sft_smoke import MODEL, SEED, SyncChildren, child_rows, delta_state, frozen_state, probe_logits, sync_children
from bundle import read_json, sha256
from cell_genesis import load
from policy import checkpoint


PARENT = 'post-psd'
LR = 1e-5


def open_parent(root):
    node = load(root, MODEL, PARENT, offline=True)
    node.model.add_module('cell_families', node.families)
    node.families.requires_grad_(True)
    node.model.config.use_cache = False
    names = {k for k, v in node.model.named_parameters() if v.requires_grad}
    assert names == {'cell_families.' + k for k, _ in node.families.named_parameters()}
    assert len(names) == 16 and sum(p.numel() for p in node.families.parameters()) == 25165824
    return node


def input_group(root, plan, token):
    path = hf_hub_download(plan['repo'],plan['input_file'],revision=plan['input_revision'],repo_type='dataset',token=token)
    assert sha256(path) == plan['input_sha256']
    with ZipFile(path) as pack:
        manifest=json.loads(pack.read('manifest.json'))
        row=json.loads(pack.read('train.jsonl').splitlines()[manifest['probe']['row']])
    return row, manifest['probe']


def run(root, row, selector):
    set_seed(SEED)
    parent = checkpoint(root, MODEL, PARENT)[1]
    node = open_parent(root)
    tok = node.tokenizer
    prompt = tok.apply_chat_template(row['prompt'], tokenize=False, reasoning_effort='xhigh',add_generation_prompt=True)
    prompt_ids = tok.apply_chat_template(row['prompt'],tokenize=True,return_dict=True,reasoning_effort='xhigh',
                                         add_generation_prompt=True)['input_ids']
    completions = [c[0]['reasoning_content'] + '</think>' + c[0]['content'] for c in row['completions']]
    ids = [tok.encode(c,add_special_tokens=False)+[tok.eos_token_id] for c in completions]
    before = frozen_state(node)
    assert len(before) == 1003
    start_delta, start_packed = delta_state(node), child_rows(node)
    config=OfflineGRPOConfig(output_dir=str(root/'halo-grpo'),max_steps=1,per_device_train_batch_size=1,
        gradient_accumulation_steps=len(ids),gradient_checkpointing=False,learning_rate=LR,weight_decay=0.,
        max_grad_norm=1.,optim='adamw_torch',lr_scheduler_type='constant',seed=SEED,bf16=True,
        loss_type='grpo',policy_gradient_formulation='reinforce',advantage_method='z_norm',min_log_prob=None,
        kl_beta=0.,max_prompt_length=None,max_completion_length=None,save_strategy='no',report_to=[],
        logging_steps=1,remove_unused_columns=False,disable_tqdm=True)
    data=Dataset.from_list([dict(prompt=prompt,completions=completions,rewards=row['rewards'])])
    trainer=OfflineGRPOTrainer(model=node.model,args=config,train_dataset=data,processing_class=tok,
        parallelism_config=ParallelismConfig(use_grouped_gemm=False),callbacks=[SyncChildren(node)])
    encoded=list(trainer.train_dataset)
    assert len(encoded)==4 and all(r['prompt_input_ids']==prompt_ids for r in encoded)
    assert [r['completion_input_ids'] for r in encoded]==ids
    assert all(r['group_size']==4 for r in encoded)
    torch.cuda.synchronize()
    start=time.monotonic()
    with node.active():
        update=trainer.train()
    torch.cuda.synchronize()
    seconds=time.monotonic()-start
    assert update.global_step==1 and math.isfinite(update.training_loss)
    changed=delta_state(node)
    packed=child_rows(node)
    changed_keys=[k for k in changed if changed[k]!=start_delta[k]]
    assert changed_keys and packed!=start_packed and frozen_state(node)==before
    reference_logits=probe_logits(node,prompt_ids[:32])
    target=root/'grpo-delta.safetensors'
    save_file({'hereditary.'+k:v.detach().cpu().contiguous() for k,v in node.families.state_dict().items()},str(target))
    result=dict(parent_profile=PARENT,parent_checkpoint=parent,group=selector,trainer=type(trainer).__name__,
        seed=SEED,learning_rate=LR,global_step=1,loss=update.training_loss,update_seconds=seconds,
        trainable_parameters=25165824,trainable_tensors=16,changed=changed_keys,
        frozen_tensors=1003,changed_frozen_tensors=0,delta_sha256=sha256(target),completion_lengths=[len(x) for x in ids],
        advantages=[r['advantage'] for r in encoded],peak_mib=torch.cuda.max_memory_allocated()/2**20)
    del trainer,node
    gc.collect()
    torch.cuda.empty_cache()
    restored=open_parent(root)
    assert delta_state(restored)==start_delta and child_rows(restored)==start_packed
    initial={k:v.detach().cpu().clone() for k,v in restored.families.state_dict().items()}
    stored=load_file(str(target))
    restored.families.load_state_dict({k.removeprefix('hereditary.'):v for k,v in stored.items()},strict=True)
    sync_children(restored)
    assert frozen_state(restored)==before and child_rows(restored)==packed and delta_state(restored)==changed
    torch.testing.assert_close(reference_logits,probe_logits(restored,prompt_ids[:32]),rtol=0,atol=0)
    result['reload_logits_exact']=True
    yield target, result

    # Replay the historical clipped ratio on exactly the same four stored completions.
    restored.families.load_state_dict(initial,strict=True)
    sync_children(restored)
    assert delta_state(restored)==start_delta and child_rows(restored)==start_packed
    params=list(restored.families.parameters())
    assert all(p.dtype==torch.float32 for p in params)
    optimizer=torch.optim.AdamW(params,lr=LR,weight_decay=0.,foreach=False)
    rewards=torch.tensor(row['rewards'],device='cuda')
    advantage=(rewards-rewards.mean())/rewards.std(unbiased=False)
    def logps(seq):
        x=torch.tensor([prompt_ids+seq[:-1]],device='cuda')
        logits=restored.model(input_ids=x,use_cache=False,logits_to_keep=len(seq)).logits[0].float()
        return logits.log_softmax(-1).gather(1,torch.tensor(seq,device='cuda')[:,None])[:,0]
    start=time.monotonic()
    with restored.active():
        with torch.no_grad():
            old=[logps(seq).detach() for seq in ids]
        for seq,ref,a in zip(ids,old,advantage,strict=True):
            ratio=(logps(seq)-ref).clamp(-8,8).exp()
            (-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()/len(ids)).backward()
        grad=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
        optimizer.step()
        sync_children(restored)
    torch.cuda.synchronize()
    control_seconds=time.monotonic()-start
    assert grad>0 and delta_state(restored)!=start_delta and frozen_state(restored)==before
    control=root/'custom-grpo-delta.safetensors'
    save_file({'hereditary.'+k:v.detach().cpu().contiguous() for k,v in restored.families.state_dict().items()},str(control))
    result.update(control_seconds=control_seconds,control_grad_norm=grad,control_delta_sha256=sha256(control),
                  control_changed_frozen_tensors=0,control_advantages=advantage.tolist())
    yield control,result


def main():
    root=Path('/tmp/cell-cg01')
    token=os.environ.pop('CELL_GRPO_TOKEN')
    plan=read_json(root/'grpo-plan.json')
    api=HfApi(token=token)
    assert api.dataset_info(plan['repo']).private
    row,selection=input_group(root,plan,token)
    for file, result in run(root,row,selection):
        result.update(input_sha256=plan['input_sha256'],input_revision=plan['input_revision'])
        prefix=plan['prefix']+'/'
        commit=api.create_commit(repo_id=plan['repo'],repo_type='dataset',commit_message='Save verified Cell GRPO integration probe',
            operations=[CommitOperationAdd(path_in_repo=prefix+file.name,path_or_fileobj=file),
                        CommitOperationAdd(path_in_repo=prefix+'receipt.json',path_or_fileobj=json.dumps(result).encode())])
        print('CELL_GRPO_RECORD '+json.dumps(dict(result,revision=commit.oid,path=prefix,repo=plan['repo'])),flush=True)


if __name__=='__main__':
    main()
