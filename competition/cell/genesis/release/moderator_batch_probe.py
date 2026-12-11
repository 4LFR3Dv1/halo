"""CPU qualification of Qwen4 cached batching with Cell's actual expert hooks."""
import json
import sys

import torch
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

from families import Family
from growth_loader import install_expert_delta

PAD = 1
TOLERANCE = 1e-4
CONFIG = dict(vocab_size=128, hidden_size=64, num_hidden_layers=4,
    layer_types=["linear_attention"] * 3 + ["full_attention"],
    num_attention_heads=4, num_key_value_heads=2, head_dim=64,
    rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=.25,
                         mrope_section=[3,3,2], mrope_interleaved=True),
    linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_num_key_heads=2, linear_num_value_heads=6, num_experts=256,
    num_experts_per_tok=8, moe_intermediate_size=16, shared_expert_intermediate_size=32,
    norm_topk_prob=True, hc_count=4, hc_lowrank=16, ple_layer_ids=[2],
    ple_embed_dim=64, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=127,
    split_ngram_parts=4, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
    indexer_budget=8, indexer_compress_ratio=4, pad_token_id=PAD, eos_token_id=PAD,
    max_position_embeddings=512, router_aux_loss_coef=0., tie_word_embeddings=False)


def attach_child(model):
    block=model.model.layers[0].mlp
    parent=3
    bootstrap={"0.gate_up_proj":block.experts.gate_up_proj[parent].detach().clone(),
               "0.down_proj":block.experts.down_proj[parent].detach().clone(),
               "0.router":block.gate.weight[parent:parent+1].detach().clone()}
    rule=install_expert_delta({0:block},{0:{"parent":parent,"threshold":0.}},bootstrap)[0]
    child=Family(block,rule)
    child.mode="learned"
    child.coef=torch.linspace(-1.,1.,64)
    child.bias=torch.tensor(2.)
    child.up.mul_(1.12)
    child.down.mul_(.8)
    child.sync(block)
    return block


def pack(rows):
    width=max(map(len,rows))
    mask=torch.tensor([[0]*(width-len(row))+[1]*len(row) for row in rows])
    ids=torch.tensor([[PAD]*(width-len(row))+row for row in rows])
    return ids,mask


def trace(model, routes, rows, steps=5):
    tokens,mask=pack(rows)
    cache=None
    logits,ids,weights,cache_isolation=[],[],[],[]
    initial_width=tokens.shape[1]
    first=mask.cumsum(-1).masked_fill(mask==0,0)-mask
    for step in range(steps+1):
        positions=first if step==0 else (mask.sum(-1)-1).unsqueeze(-1)
        response=model(input_ids=tokens,attention_mask=mask,position_ids=positions,
                       cache=cache,use_cache=True,logits_to_keep=1)
        cache=response.cache
        scores=response.logits[:,-1].clone()
        logits.append(scores)
        routed,route_weights=routes[-1]
        width=tokens.shape[1]
        ids.append(routed.view(len(rows),width,-1)[:,-1].clone())
        weights.append(route_weights.view(len(rows),width,-1)[:,-1].clone())
        cache_shapes={}
        for layer in cache.layers:
            for name in ("keys","values","conv_states","recurrent_states","compressed_states","compression_tails"):
                value=getattr(layer,name,None)
                if isinstance(value,torch.Tensor):
                    cache_shapes.setdefault(name, []).append(value.shape[0])
                elif isinstance(value,dict):
                    cache_shapes.setdefault(name, []).extend(v.shape[0] for v in value.values()
                                                              if isinstance(v,torch.Tensor))
        if (not all(cache_shapes.get(k) for k in ("keys","values","conv_states","recurrent_states"))
                or any(n!=len(rows) for axes in cache_shapes.values() for n in axes)):
            raise ValueError(f"Unexpected cache batch axes {cache_shapes}")
        cache_isolation.append({key:len(axes) for key,axes in cache_shapes.items() if axes})
        # Feed an identical deterministic continuation per row, including when logits differ.
        tokens=torch.tensor([[41+step+(row[0]%4)] for row in rows])
        mask=torch.cat([mask,torch.ones(len(rows),1,dtype=mask.dtype)],dim=-1)
    generated=model.generate(input_ids=pack(rows)[0],attention_mask=pack(rows)[1],do_sample=False,
                             max_new_tokens=5,use_cache=True,pad_token_id=PAD,eos_token_id=None)
    return (torch.stack(logits),torch.stack(ids),torch.stack(weights),generated[:,initial_width:],
            cache_isolation[-1])


def compare(reference, candidate, row):
    logits,ids,weights,tokens,cache=reference
    batch_logits,batch_ids,batch_weights,batch_tokens,batch_cache=candidate
    return dict(max_abs_logits=float((logits[:,0]-batch_logits[:,row]).abs().max()),
                within_tolerance=bool(torch.allclose(logits[:,0],batch_logits[:,row],atol=TOLERANCE,rtol=0)),
                same_routes=bool(torch.equal(ids[:,0],batch_ids[:,row])),
                max_abs_route_weights=float((weights[:,0]-batch_weights[:,row]).abs().max()),
                same_greedy_tokens=bool(torch.equal(tokens[0],batch_tokens[row])),
                observed_cache_tensors=batch_cache)


@torch.inference_mode()
def main():
    torch.manual_seed(37)
    torch.set_num_threads(1)
    model=Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**CONFIG,attn_implementation="sdpa")).eval()
    block=attach_child(model)
    routes=[]
    hook=block.gate.register_forward_hook(lambda _,args,out:routes.append((out[2],out[1])))
    a=[13,4,6,9,11,8,7,9,18,30,27,28]
    b=[14,2,8,7,15,20,28,9,25,7,22,21]
    c=[23,8,9,21,14,1,23]
    d=[41,3,2,12,14,3,32]
    def run(rows):
        return trace(model,routes,rows)

    def compare_checked(single,batch,row):
        try:
            return compare(run([single]),run(batch),row)
        except (RuntimeError,ValueError) as error:
            return dict(error=str(error))

    single=run([a])
    child_hits=sum(int((ids==256).sum()) for ids,_ in routes)
    if not child_hits:
        raise AssertionError("The probe must route tokens to the child")
    result=dict(torch_version=torch.__version__,transformers_version=sys.modules["transformers"].__version__,
                device="cpu",dtype=str(model.dtype),probe="transformers Qwen4MoE with actual Cell expert hooks",
                child_hits=child_hits,tolerance=TOLERANCE,
                equal_length=compare_checked(a,[a,b],0),
                equal_length_reversed=compare_checked(a,[b,a],1),
                mixed_length_long=compare_checked(a,[a,c],0),
                mixed_length_short=compare_checked(c,[a,c],1),
                unrelated_neighbor=compare_checked(c,[b,c],1),
                short_row_next_to_short=compare_checked(c,[d,c],1),
                four_rows=compare_checked(c,[a,d,c,b],2))
    hook.remove()
    print(json.dumps(result))


if __name__=="__main__":
    main()
