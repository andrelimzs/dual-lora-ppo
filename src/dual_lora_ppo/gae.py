"""Pure-PyTorch PPO math: token-level rewards, masked GAE, clipped policy & value losses."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

from dual_lora_ppo.value_head import two_hot_indices_and_weights


def compute_overlong_penalty(
    completion_mask: torch.Tensor,
    max_completion_length: int,
    buffer_len: int = 0,
    max_penalty: float = 0.0,
) -> torch.Tensor:
    """DAPO soft overlong penalty in `[-max_penalty, 0.0]` ramping linearly over the tail buffer.

    Zero penalty for completions `<= max_completion_length - buffer_len`; ramps linearly to
    `-max_penalty` at `max_completion_length`. When `buffer_len == 0`, applies `-max_penalty`
    only to completions reaching `max_completion_length`.
    """
    n_rows = completion_mask.size(0)
    if max_penalty <= 0.0 or max_completion_length <= 0:
        return torch.zeros(n_rows, dtype=torch.float32, device=completion_mask.device)

    lengths = completion_mask.float().sum(dim=1)
    if buffer_len <= 0:
        return torch.where(lengths >= float(max_completion_length), -float(max_penalty), 0.0)

    soft_start = max(float(max_completion_length - buffer_len), 0.0)
    denom = max(float(max_completion_length) - soft_start, 1.0)
    frac = ((lengths - soft_start) / denom).clamp(0.0, 1.0)
    return -float(max_penalty) * frac


def build_token_rewards(
    outcome_rewards: torch.Tensor,
    completion_mask: torch.Tensor,
    old_per_token_logps: torch.Tensor | None = None,
    ref_per_token_logps: torch.Tensor | None = None,
    kl_coef: float = 0.0,
) -> torch.Tensor:
    """Place scalar outcome rewards on the final valid completion token, with optional per-token KL."""
    mask = completion_mask.to(dtype=torch.float32)
    mask_bool = mask > 0
    batch_size, seq_len = mask.shape
    token_rewards = torch.zeros((batch_size, seq_len), dtype=torch.float32, device=mask.device)

    if kl_coef > 0.0 and old_per_token_logps is not None and ref_per_token_logps is not None:
        kl = torch.where(
            mask_bool,
            old_per_token_logps.float() - ref_per_token_logps.float(),
            0.0,
        )
        token_rewards = token_rewards - kl_coef * kl

    has_tokens = mask_bool.any(dim=1)
    if seq_len > 0:
        positions = torch.arange(1, seq_len + 1, device=mask.device).unsqueeze(0)
        last_idx = (positions * mask_bool.long()).argmax(dim=1)
        token_rewards.scatter_add_(
            1,
            last_idx.unsqueeze(1),
            (outcome_rewards.float() * has_tokens.float()).unsqueeze(1),
        )

    return token_rewards


def _compute_gae_loop(
    rewards: torch.Tensor,
    vals: torch.Tensor,
    mask: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    batch_size, seq_len = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(batch_size, dtype=torch.float32, device=rewards.device)
    next_mask = torch.zeros(batch_size, dtype=torch.float32, device=rewards.device)
    next_value = torch.zeros(batch_size, dtype=torch.float32, device=rewards.device)

    for t in reversed(range(seq_len)):
        delta = rewards[:, t] + gamma * next_value - vals[:, t]
        last_gae = (delta + gamma * gae_lambda * next_mask * last_gae) * mask[:, t]
        advantages[:, t] = last_gae
        next_mask = mask[:, t]
        next_value = vals[:, t] * next_mask
    return advantages


def _compute_gae_scan(
    rewards: torch.Tensor,
    vals: torch.Tensor,
    mask: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> torch.Tensor:
    """Exact reverse Hillis-Steele parallel prefix scan: O(log T) vectorized kernel launches."""
    seq_len = rewards.size(1)
    if seq_len == 0:
        return torch.zeros_like(rewards)

    next_mask = torch.zeros_like(mask)
    next_value = torch.zeros_like(vals)
    if seq_len > 1:
        next_mask[:, :-1] = mask[:, 1:]
        next_value[:, :-1] = vals[:, 1:] * next_mask[:, :-1]

    d = (rewards + gamma * next_value - vals) * mask
    a = (gamma * gae_lambda * next_mask) * mask

    # Ping-pong buffers avoid extra allocations on each doubling step.
    d_buf = torch.empty_like(d)
    a_buf = torch.empty_like(a)
    step = 1
    while step < seq_len:
        d_buf[:, :-step] = torch.addcmul(d[:, :-step], a[:, :-step], d[:, step:])
        d_buf[:, -step:] = d[:, -step:]
        d, d_buf = d_buf, d
        if step * 2 < seq_len:
            a_buf[:, :-step] = a[:, :-step] * a[:, step:]
            a_buf[:, -step:] = a[:, -step:]
            a, a_buf = a_buf, a
        step *= 2
    return d


def compute_gae(
    token_rewards: torch.Tensor,
    values: torch.Tensor,
    completion_mask: torch.Tensor,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    method: str = "scan",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) and value targets over masked completions.

    Args:
        method:
            - "scan" (default): O(log T) vectorized parallel prefix scan on device.
            - "cpu": copy to CPU, run sequential recurrence, copy back.
            - "loop": original sequential Python loop directly on device.
    """
    rewards = token_rewards.float()
    vals = values.float()
    mask = completion_mask.float()

    if method == "scan":
        advantages = _compute_gae_scan(rewards, vals, mask, gamma, gae_lambda)
    elif method == "cpu":
        orig_device = rewards.device
        adv_cpu = _compute_gae_loop(rewards.cpu(), vals.cpu(), mask.cpu(), gamma, gae_lambda)
        advantages = adv_cpu.to(device=orig_device)
    elif method == "loop":
        advantages = _compute_gae_loop(rewards, vals, mask, gamma, gae_lambda)
    else:
        raise ValueError(f"Unknown GAE method {method!r}; expected 'scan', 'cpu', or 'loop'.")

    returns = (advantages + vals) * mask
    return advantages, returns


def masked_whiten(
    tensor: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Zero-mean, unit-variance normalization over masked elements only."""
    x = tensor.float()
    m = mask.float()
    count = m.sum().clamp_min(1.0)
    mean = (x * m).sum() / count
    var = (((x - mean) ** 2) * m).sum() / count
    return ((x - mean) * torch.rsqrt(var + eps)) * m


def _resolve_loss_denom(denom: torch.Tensor, normalizer: float | torch.Tensor | None) -> float | torch.Tensor:
    if normalizer is None:
        return denom
    if isinstance(normalizer, torch.Tensor):
        return normalizer.to(device=denom.device, dtype=torch.float32).clamp_min(1.0)
    return max(float(normalizer), 1.0)


def _format_stats(
    tensors: dict[str, torch.Tensor],
    sync_metrics: bool,
) -> dict[str, float | torch.Tensor]:
    if sync_metrics:
        return {k: float(v.item()) for k, v in tensors.items()}
    return {k: v.detach() for k, v in tensors.items()}


def compute_ppo_policy_loss(
    per_token_logps: torch.Tensor,
    old_per_token_logps: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    epsilon_low: float = 0.2,
    epsilon_high: float | None = None,
    ref_per_token_logps: torch.Tensor | None = None,
    beta: float = 0.0,
    sync_metrics: bool = True,
    normalizer: float | torch.Tensor | None = None,
) -> Tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
    """Compute clipped PPO surrogate policy loss + optional Schulman k3 KL penalty.

    Zeros masked positions before `torch.exp` to prevent `inf * 0 = NaN` on padding tokens.
    Set `sync_metrics=False` to return detached scalar tensors and avoid CUDA->CPU syncs.
    Pass `normalizer` (mean valid tokens per micro-batch across the optimizer step) for
    DAPO-style global token normalization without length-sorting micro-batch bias.
    """
    eps_high = epsilon_low if epsilon_high is None else epsilon_high
    mask = completion_mask.float()
    mask_bool = mask > 0
    denom = mask.sum().clamp_min(1.0)
    loss_denom = _resolve_loss_denom(denom, normalizer)

    logps = per_token_logps.float()
    old_logps = old_per_token_logps.detach().float()
    log_ratio = torch.where(mask_bool, logps - old_logps, 0.0).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - epsilon_low, 1.0 + eps_high)

    adv = advantages.detach().float()
    pg_loss_per_token = -torch.min(ratio * adv, clipped_ratio * adv)

    kl_ref_t = torch.zeros((), device=logps.device, dtype=torch.float32)
    kl_ref_seq_t = torch.zeros((), device=logps.device, dtype=torch.float32)
    if beta > 0.0 and ref_per_token_logps is not None:
        ref_diff = torch.where(
            mask_bool,
            ref_per_token_logps.detach().float() - logps,
            0.0,
        ).clamp(-20.0, 20.0)
        per_token_kl = torch.exp(ref_diff) - ref_diff - 1.0
        pg_loss_per_token = pg_loss_per_token + beta * per_token_kl
        kl_ref_t = ((per_token_kl * mask).sum() / denom).detach()
        kl_ref_seq_t = ((per_token_kl * mask).sum(dim=-1).mean()).detach()

    loss = (pg_loss_per_token * mask).sum() / loss_denom

    with torch.no_grad():
        is_clipped = ((adv > 0) & (ratio > 1.0 + eps_high)) | ((adv < 0) & (ratio < 1.0 - epsilon_low))
        stats = _format_stats(
            {
                "clip_frac": (is_clipped.float() * mask).sum() / denom,
                "approx_kl": (((ratio - 1.0) - log_ratio) * mask).sum() / denom,
                "kl_ref": kl_ref_t,
                "kl_ref_seq": kl_ref_seq_t,
            },
            sync_metrics=sync_metrics,
        )

    return loss, stats


def _masked_explained_variance(
    returns: torch.Tensor,
    err: torch.Tensor,
    mask: torch.Tensor,
    denom: torch.Tensor,
) -> torch.Tensor:
    """Compute masked explained variance `1 - Var(ret - v) / Var(ret)`, returning 0 on empty masks."""
    ret_mean = (returns * mask).sum() / denom
    ret_var = (((returns - ret_mean) ** 2) * mask).sum() / denom
    err_mean = (err * mask).sum() / denom
    err_var = (((err - err_mean) ** 2) * mask).sum() / denom
    ev = (1.0 - err_var / (ret_var + 1e-8)).clamp(-1.0, 1.0)
    return torch.where(mask.sum() > 0.0, ev, 0.0)


def compute_ppo_value_loss(
    values: torch.Tensor,
    old_values: torch.Tensor,
    returns: torch.Tensor,
    completion_mask: torch.Tensor,
    cliprange_value: float = 0.2,
    sync_metrics: bool = True,
    normalizer: float | torch.Tensor | None = None,
) -> Tuple[torch.Tensor, dict[str, float | torch.Tensor]]:
    """Compute PPO clipped value function MSE loss and explained variance diagnostic.

    Set `sync_metrics=False` to return detached scalar tensors and avoid CUDA->CPU syncs.
    Pass `normalizer` (mean valid tokens per micro-batch across the optimizer step) for
    global token normalization matching the policy loss.
    """
    mask = completion_mask.float()
    mask_bool = mask > 0
    denom = mask.sum().clamp_min(1.0)
    loss_denom = _resolve_loss_denom(denom, normalizer)

    v = torch.where(mask_bool, values.float(), 0.0)
    v_old = torch.where(mask_bool, old_values.detach().float(), 0.0)
    ret = torch.where(mask_bool, returns.detach().float(), 0.0)

    v_clipped = v_old + torch.clamp(v - v_old, -cliprange_value, cliprange_value)
    vf_loss = 0.5 * (torch.max((v - ret) ** 2, (v_clipped - ret) ** 2) * mask).sum() / loss_denom

    with torch.no_grad():
        err = ret - v
        stats = _format_stats(
            {
                "value_clip_frac": ((v - v_old).abs() > cliprange_value).float().mul(mask).sum() / denom,
                "explained_variance": _masked_explained_variance(ret, err, mask, denom),
            },
            sync_metrics=sync_metrics,
        )

    return vf_loss, stats


def compute_two_hot_value_loss(
    logits: torch.Tensor,
    support: torch.Tensor,
    returns: torch.Tensor,
    completion_mask: torch.Tensor,
    sync_metrics: bool = True,
    normalizer: float | torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, dict[str, float | torch.Tensor]]:
    """Compute masked two-hot categorical cross-entropy value loss and distributional diagnostics.

    Avoids materializing a dense `(B, T, K)` two-hot target tensor by gathering the two bracketing
    log-probabilities `(lower, upper)` directly from `log_softmax(logits)`.

    Returns:
        `(vf_loss, expected_values, stats)` where `expected_values` is detached `(B, T)` fp32
        `sum_k softmax(logits)_k * support_k` (zeroed on masked positions) for EV tracking.
    """
    if logits.ndim < 1 or support.ndim != 1 or logits.shape[-1] != support.numel():
        raise ValueError(
            f"Expected logits shape (*, K) matching 1D support (K,), got logits={tuple(logits.shape)} "
            f"and support={tuple(support.shape)}."
        )
    if returns.shape != logits.shape[:-1] or completion_mask.shape != logits.shape[:-1]:
        raise ValueError(
            f"returns {tuple(returns.shape)} and completion_mask {tuple(completion_mask.shape)} "
            f"must match logits.shape[:-1] {tuple(logits.shape[:-1])}."
        )

    mask = completion_mask.float()
    mask_bool = mask > 0
    denom = mask.sum().clamp_min(1.0)
    loss_denom = _resolve_loss_denom(denom, normalizer)

    # Zero masked positions before log_softmax / two-hot encoding so padding NaN/Inf cannot leak.
    logits_f = torch.where(mask_bool.unsqueeze(-1), logits.float(), 0.0)
    ret = torch.where(mask_bool, returns.detach().float(), 0.0)
    support_f = support.detach().to(device=logits_f.device, dtype=torch.float32)

    lower, upper, w_low, w_high = two_hot_indices_and_weights(ret, support_f)
    log_probs = F.log_softmax(logits_f, dim=-1)
    lp_low = log_probs.gather(-1, lower.unsqueeze(-1)).squeeze(-1)
    lp_high = log_probs.gather(-1, upper.unsqueeze(-1)).squeeze(-1)

    # Guard 0.0 * (-inf) when a target lands exactly on an atom and the adjacent bin has -inf log-prob.
    ce_per_token = -(
        torch.where(w_low > 0.0, w_low * lp_low, 0.0)
        + torch.where(w_high > 0.0, w_high * lp_high, 0.0)
    )
    vf_loss = (ce_per_token * mask).sum() / loss_denom

    with torch.no_grad():
        probs = log_probs.exp()
        values = torch.where(mask_bool, probs @ support_f, 0.0)
        err = ret - values

        entropy_per_token = -torch.where(probs > 0.0, probs * log_probs, 0.0).sum(dim=-1)
        var_per_token = (probs * (support_f - values.unsqueeze(-1)).pow(2)).sum(dim=-1)
        std_per_token = var_per_token.clamp_min(0.0).sqrt()
        oob_per_token = ((ret < support_f[0]) | (ret > support_f[-1])).float()

        stats = _format_stats(
            {
                "explained_variance": _masked_explained_variance(ret, err, mask, denom),
                "value_mse": 0.5 * ((err ** 2) * mask).sum() / denom,
                "value_entropy": (entropy_per_token * mask).sum() / denom,
                "value_std": (std_per_token * mask).sum() / denom,
                "value_oob_frac": (oob_per_token * mask).sum() / denom,
            },
            sync_metrics=sync_metrics,
        )

    return vf_loss, values, stats
