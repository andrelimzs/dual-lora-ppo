"""RLVR task environments (datasets + shared <think>/<answer> verifiers)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

_FORMAT_RE = re.compile(
    r"^\s*<think>\s*\S.*?</think>\s*<answer>\s*\S.*?</answer>\s*$",
    re.DOTALL,
)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


@dataclass
class RLVRTask:
    """Container bundling train/eval datasets, TRL reward functions, and eval scorer."""

    name: str
    train_dataset: Any
    eval_datasets: dict[str, Any]
    reward_funcs: list[Callable[..., list[float]]]
    score_completion: Callable[[str, dict[str, Any]], dict[str, Any]]
    reward_weights: list[float] | None = None


def extract_completion_text(completion: Any) -> str:
    """Normalize TRL completion format (str or list[dict] chat messages) to plain text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        return str(last.get("content", "")) if isinstance(last, dict) else str(last)
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion)


def has_valid_format(text: str) -> bool:
    """Check strict <think>...</think> followed by <answer>...</answer> structure."""
    if text.count("<think>") != 1 or text.count("</think>") != 1:
        return False
    if text.count("<answer>") != 1 or text.count("</answer>") != 1:
        return False
    return _FORMAT_RE.match(text) is not None


def extract_answer_tag(text: str) -> str | None:
    """Extract the last <answer>...</answer> block if present."""
    matches = _ANSWER_RE.findall(text)
    return matches[-1].strip() if matches else None


def think_answer_format_reward(completions: list[Any], **kwargs: Any) -> list[float]:
    """Shared TRL-compatible structural format reward (+1.0 valid tags, scaled by reward_weights)."""
    return [1.0 if has_valid_format(extract_completion_text(c)) else 0.0 for c in completions]


def make_overlong_penalty_reward(
    max_completion_length: int,
    buffer_len: int = 0,
    max_penalty: float = 0.0,
    tokenizer: Any = None,
) -> Callable[..., list[float]]:
    """Build a TRL-compatible DAPO soft overlong penalty reward in `[-max_penalty, 0.0]`.

    Uses `completion_ids` passed by TRL's `GRPOTrainer` for exact token lengths, falling back to
    `tokenizer.encode` if `completion_ids` is absent. Matches `dual_lora_ppo.gae.compute_overlong_penalty`.
    """
    max_len = int(max_completion_length)
    buf = int(buffer_len)
    pen = float(max_penalty)

    def overlong_penalty_reward(
        completions: list[Any],
        completion_ids: list[list[int]] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        n = len(completions)
        if pen <= 0.0 or max_len <= 0:
            return [0.0] * n

        if completion_ids is not None and len(completion_ids) == n:
            lengths = [len(ids) for ids in completion_ids]
        elif tokenizer is not None:
            lengths = [
                len(tokenizer.encode(extract_completion_text(c), add_special_tokens=False))
                for c in completions
            ]
        else:
            raise ValueError("overlong_penalty_reward requires `completion_ids` or a `tokenizer`.")

        if buf <= 0:
            return [-pen if L >= max_len else 0.0 for L in lengths]

        soft_start = max(float(max_len - buf), 0.0)
        denom = max(float(max_len) - soft_start, 1.0)
        out: list[float] = []
        for L in lengths:
            frac = min(max((float(L) - soft_start) / denom, 0.0), 1.0)
            out.append(-pen * frac)
        return out

    return overlong_penalty_reward


def get_env(name: str, **kwargs: Any) -> RLVRTask:
    """Factory returning an RLVRTask for 'countdown' or 'knights_and_knaves'."""
    key = name.lower().strip()
    if key in ("countdown", "tinyzero"):
        from dual_lora_ppo.envs.countdown import load_countdown_task

        return load_countdown_task(**kwargs)
    if key in ("knights_and_knaves", "logic_rl", "logic-rl", "kk", "k_and_k"):
        from dual_lora_ppo.envs.knights_and_knaves import load_knights_and_knaves_task

        return load_knights_and_knaves_task(**kwargs)
    raise ValueError(
        f"Unknown environment {name!r}. Supported: 'countdown', 'knights_and_knaves'."
    )


__all__ = [
    "RLVRTask",
    "extract_answer_tag",
    "extract_completion_text",
    "get_env",
    "has_valid_format",
    "make_overlong_penalty_reward",
    "think_answer_format_reward",
]
