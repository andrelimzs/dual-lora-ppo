"""Lightweight fp32 scalar and two-hot distributional value heads kept external to CausalLM."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithm: sign(x) * log(1 + |x|)."""
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog: sign(x) * (exp(|x|) - 1)."""
    return torch.sign(x) * torch.expm1(torch.abs(x))


def build_value_support(
    num_bins: int,
    v_min: float,
    v_max: float,
    use_symlog: bool = False,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Construct monotonically increasing 1D support atoms `(num_bins,)` over `[v_min, v_max]`.

    When `use_symlog=False` (default), atoms are uniformly spaced in value space.
    When `use_symlog=True`, atoms are uniformly spaced in `symlog` space (computed in fp64)
    and mapped back via `symexp` (DreamerV3-style) with exact endpoint pinning.
    """
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}")
    if not (math.isfinite(v_min) and math.isfinite(v_max)):
        raise ValueError(f"v_min and v_max must be finite, got v_min={v_min}, v_max={v_max}")
    if v_min >= v_max:
        raise ValueError(f"v_min ({v_min}) must be strictly less than v_max ({v_max})")

    if use_symlog:
        bounds = symlog(torch.tensor([v_min, v_max], dtype=torch.float64))
        z = torch.linspace(float(bounds[0].item()), float(bounds[1].item()), num_bins, dtype=torch.float64)
        support = symexp(z).to(device=device, dtype=dtype)
        support[0] = v_min
        support[-1] = v_max
        return support

    return torch.linspace(v_min, v_max, num_bins, device=device, dtype=dtype)


def two_hot_indices_and_weights(
    targets: torch.Tensor,
    support: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute bracketing bin indices `(lower, upper)` and linear weights `(w_low, w_high)`.

    For any strictly increasing 1D support `s_0 < ... < s_{K-1}` and target `y`,
    clamping `y` to `[s_0, s_{K-1}]` guarantees:
      `w_low * s[lower] + w_high * s[upper] == clamp(y, s_0, s_{K-1})`
    and `lower < upper` everywhere, giving exact unbiased expectations for both
    uniform and symlog-spaced supports (including multimodal return distributions).
    """
    if support.ndim != 1 or support.numel() < 2:
        raise ValueError(f"Expected 1D support with >= 2 bins, got shape {tuple(support.shape)}")

    support_f = support.to(device=targets.device, dtype=torch.float32).contiguous()
    num_bins = support_f.numel()
    y = targets.float().clamp(min=support_f[0], max=support_f[-1])

    upper = torch.searchsorted(support_f, y.contiguous(), right=True).clamp(1, num_bins - 1)
    lower = upper - 1

    s_low = support_f[lower]
    s_high = support_f[upper]
    span = (s_high - s_low).clamp_min(1e-12)
    w_high = ((y - s_low) / span).clamp(0.0, 1.0)
    w_low = 1.0 - w_high
    return lower, upper, w_low, w_high


def two_hot_encode(targets: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Encode scalar `targets` (`...`) into a dense two-hot categorical distribution `(..., K)`."""
    lower, upper, w_low, w_high = two_hot_indices_and_weights(targets, support)
    num_bins = support.numel()
    probs = torch.zeros((*targets.shape, num_bins), dtype=torch.float32, device=targets.device)
    probs.scatter_(-1, lower.unsqueeze(-1), w_low.unsqueeze(-1))
    probs.scatter_(-1, upper.unsqueeze(-1), w_high.unsqueeze(-1))
    return probs


class _BaseValueHead(nn.Module):
    """Shared fp32 linear projection and checkpointing for external value heads."""

    head_type: str = ""

    def __init__(self, hidden_size: int, out_features: int, init_std: float) -> None:
        super().__init__()
        if init_std < 0.0:
            raise ValueError(f"init_std must be >= 0.0, got {init_std}")
        self.hidden_size = int(hidden_size)
        self.summary = nn.Linear(self.hidden_size, int(out_features))
        if init_std > 0.0:
            nn.init.normal_(self.summary.weight, mean=0.0, std=init_std)
        else:
            nn.init.zeros_(self.summary.weight)
        nn.init.zeros_(self.summary.bias)

    def _project(self, hidden_states: torch.Tensor, fast_cast: bool = True) -> torch.Tensor:
        """Project `(..., H) -> (..., out_features)` in fp32 (casting only weights in bf16)."""
        # Restrict fast weight cast to bf16 (same exponent range as fp32); fp16 runs in fp32 to avoid overflow.
        if fast_cast and hidden_states.dtype == torch.bfloat16 and self.summary.weight.dtype != torch.bfloat16:
            w = self.summary.weight.to(dtype=torch.bfloat16)
            b = self.summary.bias.to(dtype=torch.bfloat16) if self.summary.bias is not None else None
            return F.linear(hidden_states, w, b).float()
        return self.summary(hidden_states.float())

    def _checkpoint_config(self) -> dict[str, Any]:
        return {"head_type": self.head_type, "hidden_size": self.hidden_size}

    def save_pretrained(self, save_directory: str | os.PathLike[str]) -> str:
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)
        out_file = path / "value_head.pt"
        payload = dict(self._checkpoint_config())
        payload["state_dict"] = self.state_dict()
        torch.save(payload, out_file)
        return str(out_file)

    @classmethod
    def _from_checkpoint(cls, ckpt: dict[str, Any]) -> "_BaseValueHead":
        raise NotImplementedError

    @classmethod
    def from_pretrained(
        cls,
        load_directory: str | os.PathLike[str],
        map_location: str | torch.device = "cpu",
    ) -> Any:
        ckpt = torch.load(
            Path(load_directory) / "value_head.pt",
            map_location="cpu",
            weights_only=True,
        )
        head_type = ckpt.get("head_type", "scalar")
        if head_type != cls.head_type:
            raise ValueError(
                f"Expected {cls.head_type!r} value_head.pt, got head_type={head_type!r}. "
                "Use load_value_head() to auto-dispatch."
            )
        head = cls._from_checkpoint(ckpt)
        head.load_state_dict(ckpt["state_dict"])
        if isinstance(map_location, (str, torch.device)):
            head = head.to(device=map_location)
        return head


class ValueHead(_BaseValueHead):
    """Projects transformer last_hidden_state (B, T, H) -> scalar state values (B, T).

    Weights are kept in float32 (~14 KB for 7B models) so AdamW updates never underflow in bf16,
    and stored on the trainer so TRL's vLLM weight sync never sees value-head keys.
    """

    head_type: str = "scalar"

    def __init__(self, hidden_size: int, init_std: float = 0.01) -> None:
        super().__init__(hidden_size=hidden_size, out_features=1, init_std=init_std)

    def forward(self, hidden_states: torch.Tensor, fast_cast: bool = True) -> torch.Tensor:
        return self._project(hidden_states, fast_cast=fast_cast).squeeze(-1)

    @classmethod
    def _from_checkpoint(cls, ckpt: dict[str, Any]) -> "ValueHead":
        return cls(hidden_size=int(ckpt["hidden_size"]))


class DistributionalValueHead(_BaseValueHead):
    """Categorical two-hot distributional critic head kept external to CausalLM in fp32.

    Projects `last_hidden_state (B, T, H) -> bin logits (B, T, K)` over discrete support atoms
    `support (K,)`. Calling `forward()` returns expected scalar state values `E[Z] = sum_k p_k * s_k`
    of shape `(B, T)` in fp32 (drop-in compatible with `ValueHead` for GAE rollout scoring),
    while `forward_logits()` exposes `(B, T, K)` fp32 logits for two-hot cross-entropy training.

    Defaults to DreamerV3-style zero init (`init_std=0.0`) so initial bin probabilities are
    uniform (`1/K`) instead of saturating softmax across high-dimensional LLM hidden states.
    """

    head_type: str = "two_hot"
    support: torch.Tensor

    def __init__(
        self,
        hidden_size: int,
        num_bins: int = 51,
        v_min: float = -1.0,
        v_max: float = 2.0,
        use_symlog: bool = False,
        init_std: float = 0.0,
    ) -> None:
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.use_symlog = bool(use_symlog)
        support = build_value_support(
            num_bins=self.num_bins,
            v_min=self.v_min,
            v_max=self.v_max,
            use_symlog=self.use_symlog,
            dtype=torch.float32,
        )
        super().__init__(hidden_size=hidden_size, out_features=self.num_bins, init_std=init_std)
        self.register_buffer("support", support)

    def _checkpoint_config(self) -> dict[str, Any]:
        return {
            **super()._checkpoint_config(),
            "num_bins": self.num_bins,
            "v_min": self.v_min,
            "v_max": self.v_max,
            "use_symlog": self.use_symlog,
        }

    def forward_logits(self, hidden_states: torch.Tensor, fast_cast: bool = True) -> torch.Tensor:
        """Project `(B, T, H)` hidden states to fp32 bin logits `(B, T, K)`."""
        return self._project(hidden_states, fast_cast=fast_cast)

    def logits_to_values(self, logits: torch.Tensor) -> torch.Tensor:
        """Compute expected scalar values `sum_k softmax(logits)_k * support_k` in fp32."""
        probs = F.softmax(logits.float(), dim=-1)
        return probs @ self.support.to(device=logits.device, dtype=torch.float32)

    def forward(self, hidden_states: torch.Tensor, fast_cast: bool = True) -> torch.Tensor:
        """Compute expected scalar state values `(B, T)` in fp32."""
        return self.logits_to_values(self.forward_logits(hidden_states, fast_cast=fast_cast))

    @classmethod
    def _from_checkpoint(cls, ckpt: dict[str, Any]) -> "DistributionalValueHead":
        return cls(
            hidden_size=int(ckpt["hidden_size"]),
            num_bins=int(ckpt["num_bins"]),
            v_min=float(ckpt["v_min"]),
            v_max=float(ckpt["v_max"]),
            use_symlog=bool(ckpt.get("use_symlog", False)),
        )


_VALUE_HEAD_CLASSES: dict[str, type[_BaseValueHead]] = {
    ValueHead.head_type: ValueHead,
    DistributionalValueHead.head_type: DistributionalValueHead,
}


def load_value_head(
    load_directory: str | os.PathLike[str],
    map_location: str | torch.device = "cpu",
) -> ValueHead | DistributionalValueHead:
    """Load either a scalar `ValueHead` or a `DistributionalValueHead` from `value_head.pt`."""
    ckpt = torch.load(
        Path(load_directory) / "value_head.pt",
        map_location="cpu",
        weights_only=True,
    )
    head_type = ckpt.get("head_type", "scalar")
    head_cls = _VALUE_HEAD_CLASSES.get(head_type)
    if head_cls is None:
        raise ValueError(f"Unsupported value head_type in checkpoint: {head_type!r}")
    head = head_cls._from_checkpoint(ckpt)
    head.load_state_dict(ckpt["state_dict"])
    if isinstance(map_location, (str, torch.device)):
        head = head.to(device=map_location)
    return head  # type: ignore[return-value]
