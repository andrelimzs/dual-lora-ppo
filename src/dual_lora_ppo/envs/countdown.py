"""Countdown arithmetic search environment (TinyZero-style RLVR).

Dataset: https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4
Schema:  nums (list[int], length 3-4), target (int)
"""

from __future__ import annotations

import ast
import operator
import re
from collections import Counter
from typing import Any

from dual_lora_ppo.envs import (
    RLVRTask,
    extract_answer_tag,
    extract_completion_text,
    has_valid_format,
    think_answer_format_reward,
)

COUNTDOWN_SYSTEM_PROMPT = (
    "You are a helpful mathematical reasoning assistant. "
    "First think through the problem step by step inside <think>...</think> tags. "
    "Then provide ONLY the final arithmetic expression inside <answer>...</answer> tags, "
    "with no equals sign or extra text."
)

COUNTDOWN_USER_TEMPLATE = (
    "Using each of the numbers {nums} exactly once, create an arithmetic expression "
    "that evaluates to {target}. You may only use addition (+), subtraction (-), "
    "multiplication (*), division (/), and parentheses.\n\n"
    "Example format:\n"
    "<think>step-by-step reasoning here</think>\n"
    "<answer>(10 + 5) * 2</answer>"
)

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST, used_numbers: list[int]) -> float:
    """Safely evaluate a restricted arithmetic AST and collect integer operands."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, used_numbers)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError("Only integer literals are allowed in Countdown expressions.")
        used_numbers.append(int(node.value))
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand, used_numbers)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast_node(node.left, used_numbers)
        right = _eval_ast_node(node.right, used_numbers)
        if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
            raise ZeroDivisionError("Division by zero.")
        return float(_BIN_OPS[type(node.op)](left, right))
    raise ValueError(f"Disallowed syntax in expression: {type(node).__name__}")


def safe_eval_countdown(expression: str) -> tuple[float, list[int]] | None:
    """Parse and safely evaluate a pure arithmetic expression.

    Returns (result_float, used_integers) or None if invalid/disallowed.
    """
    cleaned = expression.strip()
    if not cleaned or len(cleaned) > 128 or not re.fullmatch(r"[0-9+\-*/()\s]+", cleaned):
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        used_numbers: list[int] = []
        value = _eval_ast_node(tree, used_numbers)
        return value, used_numbers
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return None


def score_countdown_completion(
    text: str,
    nums: list[int],
    target: int,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Deterministically score a single Countdown completion."""
    fmt_ok = has_valid_format(text)
    answer = extract_answer_tag(text)
    parsed = safe_eval_countdown(answer) if answer is not None else None

    if parsed is None:
        return {
            "exact_match": False,
            "valid_format": fmt_ok,
            "valid_numbers": False,
            "value": None,
            "accuracy_reward": 0.0,
        }

    value, used_numbers = parsed
    valid_numbers = Counter(used_numbers) == Counter(int(n) for n in nums)
    exact_match = valid_numbers and abs(value - float(target)) < tol
    return {
        "exact_match": exact_match,
        "valid_format": fmt_ok,
        "valid_numbers": valid_numbers,
        "value": value,
        "accuracy_reward": 1.0 if exact_match else 0.0,
    }


def countdown_accuracy_reward(
    completions: list[Any],
    nums: list[list[int]],
    target: list[int],
    **kwargs: Any,
) -> list[float]:
    """TRL-compatible verifiable accuracy reward (+1.0 exact match, 0.0 otherwise)."""
    return [
        score_countdown_completion(extract_completion_text(c), n, t)["accuracy_reward"]
        for c, n, t in zip(completions, nums, target)
    ]


def format_countdown_prompt(nums: list[int], target: int) -> list[dict[str, str]]:
    """Build Qwen-compatible chat messages for a Countdown instance."""
    return [
        {"role": "system", "content": COUNTDOWN_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": COUNTDOWN_USER_TEMPLATE.format(nums=list(nums), target=int(target)),
        },
    ]


_LEGACY_EVAL_HEAD = 512


def _countdown_split_indices(
    total_rows: int,
    *,
    train_size: int | None,
    eval_size: int,
    max_eval_samples: int | None = None,
) -> tuple[list[int], list[int]]:
    """Compute strictly disjoint (train_indices, eval_indices) preserving the [512 : 512+N) train slice.

    The first `train_start = min(512, total_rows // 5)` rows form the legacy held-out head, so
    training always starts at index 512 (keeping resumed runs and backfilled evals identical).
    Any eval rows beyond 512 are drawn from the tail `[total_rows - tail_n : total_rows)`,
    guaranteeing zero overlap with existing `[512 : 20512)` training splits and future runs.
    """
    held_out = min(eval_size, total_rows // 5)
    train_start = min(_LEGACY_EVAL_HEAD, total_rows // 5)
    eval_count = held_out if max_eval_samples is None else min(held_out, max_eval_samples)

    head_n = min(eval_count, train_start)
    tail_n = max(eval_count - head_n, 0)
    reserved_tail = max(held_out - train_start, 0)

    eval_indices = list(range(head_n)) + list(range(total_rows - tail_n, total_rows))
    max_train_end = max(train_start, total_rows - reserved_tail)
    train_end = max_train_end if train_size is None else min(max_train_end, train_start + train_size)
    train_indices = list(range(train_start, train_end))
    return train_indices, eval_indices


def load_countdown_task(
    dataset_name: str = "Jiayi-Pan/Countdown-Tasks-3to4",
    train_size: int | None = 20000,
    eval_size: int = 2048,
    max_eval_samples: int | None = None,
    seed: int = 42,
    format_reward_weight: float = 0.1,
    load_train: bool = True,
    load_eval: bool = True,
) -> RLVRTask:
    """Load Countdown-Tasks-3to4 with deterministic leakage-free held-out eval split and verifiers.

    Training rows always start at index 512 (`[512 : 512 + train_size)`). Held-out evaluation
    draws the first 512 rows `[0 : 512)` plus any additional rows (`eval_size - 512`) from the
    tail of the shuffled dataset so expanding `eval_size` (e.g. `512 -> 2048`) never overlaps
    existing or future training splits.
    """
    from datasets import load_dataset

    raw = load_dataset(dataset_name, split="train").shuffle(seed=seed)
    train_indices, eval_indices = _countdown_split_indices(
        len(raw),
        train_size=train_size,
        eval_size=eval_size,
        max_eval_samples=max_eval_samples,
    )

    def _add_prompt(example: dict[str, Any]) -> dict[str, Any]:
        return {
            "prompt": format_countdown_prompt(example["nums"], example["target"]),
            "nums": [int(x) for x in example["nums"]],
            "target": int(example["target"]),
        }

    train_ds = None
    if load_train:
        train_ds = raw.select(train_indices).map(_add_prompt, remove_columns=raw.column_names)

    eval_datasets: dict[str, Any] = {}
    if load_eval:
        eval_datasets["test"] = raw.select(eval_indices).map(
            _add_prompt, remove_columns=raw.column_names
        )

    return RLVRTask(
        name="countdown",
        train_dataset=train_ds,
        eval_datasets=eval_datasets,
        reward_funcs=[countdown_accuracy_reward, think_answer_format_reward],
        score_completion=lambda text, row: score_countdown_completion(text, row["nums"], row["target"]),
        reward_weights=[1.0, format_reward_weight],
    )
