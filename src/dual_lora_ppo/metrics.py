"""LoRA spectral diagnostics: exact QR-based effective rank, stable rank & Frobenius norm for W&B."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import TrainerCallback


@torch.no_grad()
def _lora_core_matrix(lora_a: torch.Tensor, lora_b: torch.Tensor) -> torch.Tensor:
    """Compute `(r, r)` core matrix `R_B @ R_A^T` sharing exact nonzero singular values with `B @ A`."""
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError(f"Expected 2D LoRA weights, got A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}")
    _, rb = torch.linalg.qr(lora_b.detach().float(), mode="reduced")
    _, ra = torch.linalg.qr(lora_a.detach().float().T, mode="reduced")
    return rb @ ra.T


@torch.no_grad()
def lora_singular_values(lora_a: torch.Tensor, lora_b: torch.Tensor) -> torch.Tensor:
    """Compute exact nonzero singular values of `Delta W = B @ A` via O(r^2 (m+n)) reduced QR."""
    return torch.linalg.svdvals(_lora_core_matrix(lora_a, lora_b))


@torch.no_grad()
def compute_effective_and_stable_rank(svals: torch.Tensor, eps: float = 1e-12) -> tuple[float, float]:
    """Compute (effective_rank, stable_rank) from singular values `svals` (descending, >= 0).

    - Effective rank (Roy & Vetterli, 2007): `exp(-sum(p_i * log(p_i)))`, `p_i = sigma_i / sum(sigma)`.
    - Stable rank (Vershynin): `||W||_F^2 / ||W||_2^2 = sum((sigma_i / sigma_1)^2)`.
    Returns `(0.0, 0.0)` for zero updates and `(nan, nan)` if singular values are non-finite.
    """
    if svals.numel() == 0:
        return 0.0, 0.0
    s = svals.detach().float()
    if not bool(torch.isfinite(s).all().item()):
        return float("nan"), float("nan")
    s_max = float(s.max().item())
    if s_max <= eps:
        return 0.0, 0.0

    stable_rank = float((s / s_max).pow(2).sum().item())
    p = s / s.sum().clamp_min(eps)
    p_pos = p[p > eps]
    entropy = -(p_pos * p_pos.log()).sum()
    effective_rank = float(torch.exp(entropy).item())
    return effective_rank, stable_rank


@torch.no_grad()
def compute_peft_lora_rank_metrics(
    model: nn.Module,
    adapter_aliases: Optional[dict[str, str]] = None,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute mean effective rank, stable rank, rank ratios, and Delta-W Frobenius norm per LoRA adapter.

    Batches `svdvals` per `(adapter, r)` group so all 196+ LoRA layers transfer to CPU in a single sync.
    """
    grouped: dict[tuple[str, int], tuple[list[torch.Tensor], list[float]]] = {}

    for module in model.modules():
        lora_a_dict = getattr(module, "lora_A", None)
        lora_b_dict = getattr(module, "lora_B", None)
        if not (isinstance(lora_a_dict, nn.ModuleDict) and isinstance(lora_b_dict, nn.ModuleDict)):
            continue
        scaling_dict = getattr(module, "scaling", None)

        for adapter_name in lora_a_dict.keys():
            if adapter_name not in lora_b_dict:
                continue
            if adapter_aliases is not None and adapter_name not in adapter_aliases:
                continue
            a_weight = getattr(lora_a_dict[adapter_name], "weight", None)
            b_weight = getattr(lora_b_dict[adapter_name], "weight", None)
            if a_weight is None or b_weight is None or a_weight.ndim != 2 or b_weight.ndim != 2:
                continue

            core = _lora_core_matrix(a_weight, b_weight)
            scale = (
                abs(float(scaling_dict[adapter_name]))
                if isinstance(scaling_dict, dict) and adapter_name in scaling_dict
                else 1.0
            )
            alias = adapter_aliases[adapter_name] if adapter_aliases is not None else adapter_name
            r = int(core.shape[0])
            cores, scales = grouped.setdefault((alias, r), ([], []))
            cores.append(core)
            scales.append(scale)

    per_alias: dict[str, tuple[list[float], list[float], list[int], list[float]]] = {}
    for (alias, r), (cores, scales) in grouped.items():
        s = torch.linalg.svdvals(torch.stack(cores, dim=0))  # (N, r)
        s_max = s.max(dim=-1).values  # (N,)
        finite = torch.isfinite(s).all(dim=-1)
        active = finite & (s_max > eps)

        safe_s_max = torch.where(active, s_max, torch.ones_like(s_max))
        srank = torch.where(active, (s / safe_s_max.unsqueeze(-1)).pow(2).sum(dim=-1), torch.zeros_like(s_max))
        srank = torch.where(finite, srank, torch.full_like(srank, float("nan")))

        p = s / s.sum(dim=-1, keepdim=True).clamp_min(eps)
        p_log_p = torch.where(p > eps, p * p.clamp_min(eps).log(), torch.zeros_like(p))
        erank = torch.where(active, torch.exp(-p_log_p.sum(dim=-1)), torch.zeros_like(s_max))
        erank = torch.where(finite, erank, torch.full_like(erank, float("nan")))

        scales_t = torch.tensor(scales, device=s.device, dtype=torch.float32)
        fro = scales_t * s.norm(dim=-1)
        fro = torch.where(finite, fro, torch.full_like(fro, float("nan")))

        # Single D2H sync per (adapter, r) group instead of ~4 syncs per layer.
        erank_list, srank_list, fro_list = torch.stack([erank, srank, fro], dim=0).tolist()
        eranks, sranks, ranks, fros = per_alias.setdefault(alias, ([], [], [], []))
        eranks.extend(erank_list)
        sranks.extend(srank_list)
        ranks.extend([r] * len(erank_list))
        fros.extend(fro_list)

    metrics: dict[str, float] = {}
    for alias, (eranks, sranks, ranks, fros) in per_alias.items():
        if not eranks:
            continue
        mean_erank = sum(eranks) / len(eranks)
        mean_srank = sum(sranks) / len(sranks)
        mean_r = max(sum(ranks) / len(ranks), 1.0)
        mean_fro = sum(fros) / len(fros)
        total_fro = math.sqrt(sum(f * f for f in fros)) if all(math.isfinite(f) for f in fros) else float("nan")
        metrics[f"rank/{alias}_effective_rank"] = mean_erank
        metrics[f"rank/{alias}_stable_rank"] = mean_srank
        metrics[f"rank/{alias}_effective_rank_ratio"] = mean_erank / mean_r
        metrics[f"rank/{alias}_stable_rank_ratio"] = mean_srank / mean_r
        metrics[f"rank/{alias}_fro_norm"] = mean_fro
        metrics[f"rank/{alias}_fro_norm_total"] = total_fro
    return metrics


class LoRARankCallback(TrainerCallback):
    """Inject LoRA effective/stable rank & Frobenius norm diagnostics into HF Trainer logs (W&B)."""

    def __init__(self, adapter_aliases: Optional[dict[str, str]] = None) -> None:
        self.adapter_aliases = adapter_aliases

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        model: Optional[nn.Module] = None,
        logs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ):
        if model is None or logs is None:
            return control
        if "train_runtime" in logs or ("loss" not in logs and "learning_rate" not in logs):
            return control
        if not getattr(state, "is_world_process_zero", True):
            return control
        logs.update(compute_peft_lora_rank_metrics(model, adapter_aliases=self.adapter_aliases))
        return control
