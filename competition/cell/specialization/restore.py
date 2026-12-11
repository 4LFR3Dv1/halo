"""Reconstruct a specialized set of hereditary families on a fresh D model."""
import torch
from torch import nn
from growth_loader import install_expert_delta
from families import Family


def restore_families(blocks, manifest, bootstrap, checkpoint, router):
    expected = {f"{i}.{name}" for i in blocks for name in ("coef","bias")}
    if set(router)!=expected:
        raise ValueError("Conditional router keys disagree with the family manifest")
    rules = install_expert_delta(blocks,manifest,bootstrap)
    family = nn.ModuleDict()
    for i,b in blocks.items():
        b.gate.child_row.requires_grad_(False)
        family[str(i)] = Family(b,rules[i])
    family.load_state_dict(checkpoint, strict=True)
    for i,b in blocks.items():
        f=family[str(i)]
        f.sync(b)
        f.coef=router[f"{i}.coef"].to(f.up.device)
        f.bias=router[f"{i}.bias"].to(f.up.device)
        if f.coef.shape!=(b.gate.hidden_dim,) or f.bias.ndim:
            raise ValueError("Conditional router shape disagrees with the family manifest")
        f.mode="learned"
    return family.requires_grad_(False)
