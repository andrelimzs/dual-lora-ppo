"""Knights & Knaves (Logic-RL) procedural deductive reasoning environment.

Dataset: https://huggingface.co/datasets/K-and-K/knights-and-knaves
Configs: "train", "test"
Splits:  "2ppl", "3ppl", "4ppl", "5ppl", "6ppl", "7ppl", "8ppl"
"""

from __future__ import annotations

import json
import re
from typing import Any

from dual_lora_ppo.envs import (
    RLVRTask,
    extract_answer_tag,
    extract_completion_text,
    has_valid_format,
    think_answer_format_reward,
)

KK_SYSTEM_PROMPT = (
    "You are a helpful logic reasoning assistant. "
    "In Knights and Knaves puzzles, knights always tell the truth and knaves always lie. "
    "First reason step by step inside <think>...</think> tags. "
    "Then provide the final identity of every inhabitant inside <answer>...</answer> tags, "
    "one per line, in the format '<Name> is a knight' or '<Name> is a knave'."
)

KK_USER_TEMPLATE = (
    "{quiz}\n\n"
    "Determine whether each inhabitant ({names_str}) is a knight or a knave.\n"
    "Respond strictly in this format:\n"
    "<think>your logical deduction here</think>\n"
    "<answer>\n"
    "{example_lines}\n"
    "</answer>"
)


def normalize_ground_truth_roles(example: dict[str, Any]) -> dict[str, str]:
    """Normalize K-and-K dataset fields into {name: 'knight' | 'knave'}."""
    if "ground_truth" in example:
        gt = example["ground_truth"]
        if isinstance(gt, str):
            gt = json.loads(gt)
        if isinstance(gt, dict):
            return {str(k): str(v).lower() for k, v in gt.items()}

    names = example.get("names")
    solution = example.get("solution")

    if isinstance(names, list) and isinstance(solution, list) and len(names) == len(solution):
        roles: dict[str, str] = {}
        for name, val in zip(names, solution):
            if isinstance(val, bool):
                roles[str(name)] = "knight" if val else "knave"
            elif isinstance(val, str):
                low = val.strip().lower()
                if "knight" in low:
                    roles[str(name)] = "knight"
                elif "knave" in low:
                    roles[str(name)] = "knave"
                else:
                    raise ValueError(f"Unrecognized role string: {val!r}")
            else:
                roles[str(name)] = "knight" if bool(val) else "knave"
        return roles

    sol_text = example.get("solution_text") or (solution if isinstance(solution, str) else "")
    if sol_text and isinstance(names, list):
        parsed = parse_predicted_roles(sol_text, [str(n) for n in names])
        if parsed and len(parsed) == len(names):
            return parsed

    raise ValueError(f"Could not extract ground-truth roles from keys: {list(example.keys())}")


def parse_predicted_roles(answer_text: str, expected_names: list[str]) -> dict[str, str] | None:
    """Parse predicted knight/knave assignments for all expected_names inside <answer>.

    Accepts flexible natural formats:
      - 'Alice is a knight' / 'Alice: a knight' / '1. **Alice**: Knave' / 'Alice - knight'
    Rejects missing or contradictory assignments.
    """
    roles: dict[str, str] = {}

    for name in expected_names:
        escaped = re.escape(name)
        line_pattern = re.compile(
            rf"(?<![A-Za-z]){escaped}(?![A-Za-z])"
            rf"[ \t\*\:\-\–\—]*(?:(?:is|are)[ \t]+)?\**(?:a[ \t]+)?\**(knight|knave)\b",
            re.IGNORECASE,
        )
        found = {match.group(1).lower() for match in line_pattern.finditer(answer_text)}
        if len(found) != 1:
            return None
        roles[name] = next(iter(found))

    return roles


def score_kk_completion(
    text: str,
    ground_truth: dict[str, str],
    partial_credit: bool = False,
) -> dict[str, Any]:
    """Deterministically score a single Knights & Knaves completion."""
    fmt_ok = has_valid_format(text)
    answer = extract_answer_tag(text)
    expected_names = list(ground_truth.keys())
    predicted = parse_predicted_roles(answer, expected_names) if answer is not None else None

    if predicted is None:
        return {
            "exact_match": False,
            "fraction_correct": 0.0,
            "valid_format": fmt_ok,
            "accuracy_reward": 0.0,
        }

    correct = sum(1 for name in expected_names if predicted.get(name) == ground_truth[name])
    frac = correct / max(len(expected_names), 1)
    exact = correct == len(expected_names)
    return {
        "exact_match": exact,
        "fraction_correct": frac,
        "valid_format": fmt_ok,
        "accuracy_reward": frac if partial_credit else (1.0 if exact else 0.0),
    }


def make_kk_accuracy_reward(partial_credit: bool = False):
    """Build a TRL-compatible Knights & Knaves accuracy reward function."""

    def kk_accuracy_reward(
        completions: list[Any],
        ground_truth: list[str | dict[str, str]],
        **kwargs: Any,
    ) -> list[float]:
        rewards: list[float] = []
        for completion, gt in zip(completions, ground_truth):
            gt_dict = json.loads(gt) if isinstance(gt, str) else gt
            res = score_kk_completion(
                extract_completion_text(completion), gt_dict, partial_credit=partial_credit
            )
            rewards.append(res["accuracy_reward"])
        return rewards

    kk_accuracy_reward.__name__ = "kk_accuracy_reward"
    return kk_accuracy_reward


def format_kk_prompt(quiz: str, names: list[str]) -> list[dict[str, str]]:
    """Build Qwen-compatible chat messages for a Knights & Knaves puzzle."""
    names_str = ", ".join(names)
    example_lines = "\n".join(
        f"{n} is a {'knight' if i % 2 == 0 else 'knave'}" for i, n in enumerate(names[:2])
    )
    if len(names) > 2:
        example_lines += "\n..."
    return [
        {"role": "system", "content": KK_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": KK_USER_TEMPLATE.format(
                quiz=quiz.strip(),
                names_str=names_str,
                example_lines=example_lines,
            ),
        },
    ]


def load_knights_and_knaves_task(
    dataset_name: str = "K-and-K/knights-and-knaves",
    train_splits: list[str] | None = None,
    eval_splits: list[str] | None = None,
    max_train_per_split: int | None = None,
    max_eval_per_split: int | None = 100,
    seed: int = 42,
    partial_credit: bool = False,
    format_reward_weight: float = 0.1,
    load_train: bool = True,
    load_eval: bool = True,
) -> RLVRTask:
    """Load K-and-K/knights-and-knaves (Logic-RL default: train 3-5 PPL, eval 2-8 PPL)."""
    from datasets import concatenate_datasets, load_dataset

    if train_splits is None:
        train_splits = ["3ppl", "4ppl", "5ppl"]
    if eval_splits is None:
        eval_splits = ["2ppl", "3ppl", "4ppl", "5ppl", "6ppl", "7ppl", "8ppl"]

    def _prepare_split(ds, split_label: str):
        def _transform(example: dict[str, Any]) -> dict[str, Any]:
            quiz = example.get("quiz") or example.get("puzzle") or example.get("prompt")
            if quiz is None:
                raise KeyError(f"No quiz/puzzle column found in {list(example.keys())}")
            gt = normalize_ground_truth_roles(example)
            names = list(gt.keys())
            return {
                "prompt": format_kk_prompt(quiz, names),
                "ground_truth": json.dumps(gt),
                "num_people": len(names),
                "split_label": split_label,
            }

        return ds.map(_transform, remove_columns=ds.column_names)

    train_ds = None
    if load_train and train_splits:
        train_parts = []
        for sp in train_splits:
            ds = load_dataset(dataset_name, "train", split=sp)
            if max_train_per_split is not None:
                ds = ds.select(range(min(len(ds), max_train_per_split)))
            train_parts.append(_prepare_split(ds, sp))
        train_ds = concatenate_datasets(train_parts).shuffle(seed=seed)

    eval_datasets: dict[str, Any] = {}
    if load_eval and eval_splits:
        for sp in eval_splits:
            ds = load_dataset(dataset_name, "test", split=sp)
            if max_eval_per_split is not None:
                ds = ds.select(range(min(len(ds), max_eval_per_split)))
            eval_datasets[sp] = _prepare_split(ds, sp)

    return RLVRTask(
        name="knights_and_knaves",
        train_dataset=train_ds,
        eval_datasets=eval_datasets,
        reward_funcs=[make_kk_accuracy_reward(partial_credit=partial_credit), think_answer_format_reward],
        score_completion=lambda text, row: score_kk_completion(
            text, json.loads(row["ground_truth"]), partial_credit=partial_credit
        ),
        reward_weights=[1.0, format_reward_weight],
    )
