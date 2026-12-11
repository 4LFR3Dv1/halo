"""Specialize only the appended FFN rows and keep the ancestral top-k family weights."""
import torch
from torch import nn
from torch.nn import functional as F


class ChildGradient(torch.autograd.Function):
    """Give the native packed FFN a gradient for its child slice only."""

    @staticmethod
    def forward(ctx, native, up, down, x, weights, rows):
        ctx.save_for_backward(up, down, x, weights, rows)
        return native

    @staticmethod
    def backward(ctx, grad):
        up, down, x, weights, rows = ctx.saved_tensors
        if not len(rows):
            return grad, None, None, None, None, None
        with torch.enable_grad():
            a = up.detach().requires_grad_()
            b = down.detach().requires_grad_()
            gate, value = F.linear(x, a.to(x.dtype)).chunk(2, -1)
            y = F.linear(F.silu(gate) * value, b.to(x.dtype)) * weights[:, None]
            ga, gb = torch.autograd.grad(y, (a, b), grad[rows].to(y))
        return grad, ga, gb, None, None, None


class Family(nn.Module):
    def __init__(self, block, rule):
        super().__init__()
        self.parent = rule.parent
        self.cutoff = rule.cutoff
        self.up = nn.Parameter(block.experts.gate_up_proj[-1].detach().float().clone())
        self.down = nn.Parameter(block.experts.down_proj[-1].detach().float().clone())
        self.mode = "parents"
        self.slot = None
        self.features = None
        self.applied = 0
        self.training_slots = 0
        self.coef = None
        self.bias = None
        self.handles = [block.gate.register_forward_hook(self.route),
                        block.experts.register_forward_hook(self.gradient)]

    def route(self, gate, args, output):
        logits, weights, ids = output
        x = args[0].reshape(-1, gate.hidden_dim)
        eligible = (ids == self.parent).any(-1)
        if self.mode == "observe":
            self.features = (eligible.detach(), x.detach())
        if self.mode in ("parents", "observe"):
            return output
        if self.mode == "fixed":
            choose = logits[:, self.parent] > self.cutoff
        elif self.mode == "slot":
            choose = torch.arange(len(ids), device=ids.device) == self.slot if self.slot is not None else torch.zeros_like(eligible)
        elif self.mode == "learned":
            choose = F.normalize(x.float(), dim=-1) @ self.coef + self.bias > 0
        else:
            raise ValueError(self.mode)
        use = (choose & eligible)[:, None] & (ids == self.parent)
        if self.mode == "slot":
            self.applied = int(use.sum())
        if torch.is_grad_enabled():
            self.training_slots += int(use.sum())
        # Replace one admitted member, conserving the native top-k weights.
        effective = logits.clone()
        effective[:, -1] = torch.where(choose, logits[:, self.parent], -torch.inf)
        effective[:, self.parent] = torch.where(choose, -torch.inf, logits[:, self.parent])
        return effective, weights, torch.where(use, 256, ids)

    def gradient(self, experts, args, native):
        if not torch.is_grad_enabled():
            return native
        x, ids, weights = args[:3]
        rows, slots = (ids == 256).nonzero(as_tuple=True)
        return ChildGradient.apply(native, self.up, self.down, x.reshape(-1, x.shape[-1])[rows].detach(),
                                   weights[rows, slots].detach(), rows)

    @torch.no_grad()
    def sync(self, block):
        block.experts.gate_up_proj[-1].copy_(self.up)
        block.experts.down_proj[-1].copy_(self.down)


def fit_router(samples, dim):
    """Ridge regression on normalized pre-FFN states, with unpenalized intercept."""
    if not samples:
        return torch.zeros(dim, device="cuda"), torch.tensor(-1., device="cuda")
    x = torch.stack([s[0] for s in samples]).float().cuda()
    y = torch.tensor([s[1] for s in samples], device=x.device)
    mean_x, mean_y = x.mean(0), y.mean()
    centered = x - mean_x
    dual = torch.linalg.solve(centered @ centered.T + .1 * torch.eye(len(x), device=x.device), y - mean_y)
    coef = centered.T @ dual
    return coef, mean_y - mean_x @ coef
