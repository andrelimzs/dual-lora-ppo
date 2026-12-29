"""Muon optimizer with auxiliary AdamW for 1D / non-matrix / output-head parameters.

Implements 5-step quintic Newton-Schulz orthogonalization (Keller Jordan, 2024) with
Moonlight RMS-matched scaling `0.2 * sqrt(max(m, n))` (Liu et al., 2025) so Muon's
elementwise update RMS (~0.2) matches AdamW across rectangular LoRA A/B matrices.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximate the orthogonal polar factor U @ V^T of a 2D gradient matrix in bf16."""
    if grad.ndim != 2:
        raise ValueError(f"Newton-Schulz expects a 2D tensor, got shape {tuple(grad.shape)}")
    a, b, c = 3.4445, -4.7750, 2.0315
    # Normalize in fp32 before bf16 cast so extreme gradient norms cannot overflow/underflow.
    x_fp32 = grad.float()
    x = (x_fp32 / (x_fp32.norm() + 1e-7)).to(dtype=torch.bfloat16)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


def is_muon_eligible(param: torch.Tensor) -> bool:
    """True for genuine 2D weight matrices (excludes 1D params and 1xH scalar heads)."""
    return param.ndim == 2 and min(param.shape) > 1


class MuonWithAuxAdam(Optimizer):
    """Hybrid optimizer: Muon on 2D matrix groups (`use_muon=True`), AdamW on aux groups (`use_muon=False`).

    Each param group may specify:
      - `use_muon` (bool, default False)
      - `lr` (float)
      - `weight_decay` (float, default 0.01)
      - Muon-only: `momentum` (default 0.95), `nesterov` (default True), `ns_steps` (default 5)
      - AdamW-only: `betas` (default (0.9, 0.999)), `eps` (default 1e-8)
    """

    def __init__(
        self,
        param_groups: Iterable[dict[str, Any]],
        lr: float = 5e-5,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            use_muon=False,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=betas,
            eps=eps,
        )
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])

            if group["use_muon"]:
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    update_grad = g.add(buf, alpha=momentum) if nesterov else buf

                    ortho = zeropower_via_newtonschulz5(update_grad, steps=ns_steps)
                    # Moonlight RMS-matched scaling: RMS(ortho) = 1/sqrt(max(m,n)),
                    # so multiplying by 0.2 * sqrt(max(m,n)) yields update RMS ~= 0.2.
                    scale = 0.2 * math.sqrt(max(p.shape))

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(ortho.to(dtype=p.dtype), alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(g)
                        state["exp_avg_sq"] = torch.zeros_like(g)

                    state["step"] += 1
                    t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bias_c1 = 1.0 - beta1**t
                    bias_c2 = 1.0 - beta2**t
                    step_size = lr / bias_c1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_c2)).add_(eps)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    if p.dtype == torch.float32:
                        p.addcdiv_(exp_avg, denom, value=-step_size)
                    else:
                        p.add_((exp_avg / denom).to(dtype=p.dtype), alpha=-step_size)

        return loss


def build_muon_param_groups(
    named_groups: list[tuple[Iterable[torch.nn.Parameter], float, float, bool]],
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
) -> list[dict[str, Any]]:
    """Split each (params, lr, wd, allow_muon) spec into Muon (2D matrix) and AdamW (aux) groups."""
    out: list[dict[str, Any]] = []
    for params, lr, wd, allow_muon in named_groups:
        params_list = list(params)
        if allow_muon:
            muon_ps = [p for p in params_list if is_muon_eligible(p)]
            aux_ps = [p for p in params_list if not is_muon_eligible(p)]
        else:
            muon_ps = []
            aux_ps = params_list

        if muon_ps:
            out.append(
                {
                    "params": muon_ps,
                    "use_muon": True,
                    "lr": lr,
                    "weight_decay": wd,
                    "momentum": muon_momentum,
                    "nesterov": True,
                    "ns_steps": muon_ns_steps,
                }
            )
        if aux_ps:
            out.append(
                {
                    "params": aux_ps,
                    "use_muon": False,
                    "lr": lr,
                    "weight_decay": wd,
                }
            )
    return out
