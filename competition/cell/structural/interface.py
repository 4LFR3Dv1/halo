"""A functional side channel and a parameter-matched text-only LoRA control."""
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F


class LowRank(nn.Module):
    def __init__(self, projection, rank):
        super().__init__()
        self.down = nn.Linear(projection.in_features, rank, bias=False)
        self.up = nn.Linear(rank, projection.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.down(x.float())).to(x.dtype)


class Interface(nn.Module):
    def __init__(self, model, structural):
        super().__init__()
        self.structural = structural
        self.width = 2048
        self.projections = nn.ModuleDict()
        self.paths = {}
        modules = dict(model.named_modules())
        for i in (31, 35):
            for letter, size in (("q", 8192), ("v", 512)):
                suffix = f"layers.{i}.self_attn.{letter}_proj"
                matches = [p for p, m in modules.items() if p.endswith(suffix) and
                           tuple(m.weight.shape) == (size, self.width)]
                if len(matches) != 1:
                    raise ValueError(f"Ambiguous Qwen4 projection {suffix}: {matches}")
                key = f"{i}_{letter}"
                self.paths[key] = matches[0]
                rank = 8 if structural else {"q": 12, "v": 11}[letter]
                self.projections[key] = LowRank(modules[matches[0]], rank)
        self.writer_path = self.paths["31_q"].rsplit("layers.", 1)[0] + "layers.27"
        if structural:
            self.context = nn.Linear(self.width, 24)
            self.message = nn.Linear(2, 24)
            self.write = nn.Linear(24, self.width, bias=False)
            nn.init.zeros_(self.write.weight)
        count = sum(p.numel() for p in self.parameters())
        expected = 303200 if structural else 302080
        if count != expected:
            raise ValueError(f"Expected {expected}, got {count}")

    @contextmanager
    def attached(self, model, positions, message, *, prefill_only=False):
        handles = []
        modules = dict(model.named_modules())
        hits = set()

        def adapter(key):
            def hook(module, args, result):
                hits.add(key)
                return result + self.projections[key](args[0]).to(result.dtype)
            return hook

        def writer(module, args, result):
            if prefill_only and "writer" in hits:
                return result
            hidden = result[0] if isinstance(result, tuple) else result
            rows = torch.arange(len(positions), device=hidden.device)
            selected = hidden[rows, positions]
            if selected.shape[1:] not in ((4 * self.width,), (4, self.width)):
                raise ValueError(f"Unexpected four-stream residual {selected.shape}")
            streams = selected.reshape(len(rows), 4, self.width).float()
            context = self.context(F.layer_norm(streams, (self.width,))).tanh()
            delta = self.write(context * self.message(message.float()).unsqueeze(1))
            updated = hidden.clone()
            updated[rows, positions] = selected + delta.reshape_as(selected).to(selected.dtype)
            hits.add("writer")
            return (updated, *result[1:]) if isinstance(result, tuple) else updated

        try:
            for key, path in self.paths.items():
                handles.append(modules[path].register_forward_hook(adapter(key)))
            if self.structural:
                handles.append(modules[self.writer_path].register_forward_hook(writer))
            yield
            if hits != set(self.paths) | ({"writer"} if self.structural else set()):
                raise RuntimeError(f"Inactive forward hooks: got {hits}")
        finally:
            for handle in handles:
                handle.remove()
