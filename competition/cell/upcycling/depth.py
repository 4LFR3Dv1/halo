"""The appended Qwen4 decoder and its independent attention cache."""
import copy
import torch
from torch import nn


class Depth(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.block = copy.deepcopy(layer)
        if self.block.self_attn.layer_idx != 39:
            raise ValueError("Expected Qwen4 decoder layer 39")
        self.block.self_attn.layer_idx = 40
        self.alpha = nn.Parameter(torch.zeros((), device="cuda"))
        self.hits = 0

    def forward(self, hidden_states, **kwargs):
        self.hits += 1
        transformed = self.block(hidden_states, **kwargs)
        return hidden_states + self.alpha.to(hidden_states.dtype) * (transformed - hidden_states)


def append_decoder(model, text, weights):
    depth = Depth(text.layers[-1])
    depth.load_state_dict(weights, strict=True)
    configs = {
        id(cfg): cfg
        for cfg in (model.config, text.config, getattr(model.config, "text_config", None))
        if cfg is not None and getattr(cfg, "num_hidden_layers", None) == 40 and hasattr(cfg, "layer_types")
    }
    for cfg in configs.values():
        cfg.num_hidden_layers += 1
        cfg.layer_types = list(cfg.layer_types) + [cfg.layer_types[-1]]
    text.layers.append(depth)
    return depth
