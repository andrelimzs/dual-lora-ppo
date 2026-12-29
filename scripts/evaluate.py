#!/usr/bin/env python3
"""Evaluate Base, Dual-LoRA PPO, or LoRA GRPO checkpoints on Countdown or Knights & Knaves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml
from transformers import AutoTokenizer

from dual_lora_ppo.envs import get_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Pass@1 accuracy on Countdown or K&K.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML training config to match env/model/length.")
    parser.add_argument("--env", choices=["countdown", "knights_and_knaves"], default=None)
    parser.add_argument("--model", type=str, default=None, help="Base model ID.")
    parser.add_argument(
        "--adapter",
        type=str,
        default=None,
        help="Optional path to trained LoRA checkpoint directory (evaluates base model if omitted).",
    )
    parser.add_argument("--max-eval-per-split", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=None, help="Optional vLLM max_model_len cap.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 = greedy decoding.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--use-hf", action="store_true", help="Use HF transformers instead of vLLM.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size when --use-hf is set.")
    parser.add_argument("--save-json", type=str, default=None, help="Optional path to save metrics JSON.")
    return parser.parse_args()


def generate_vllm(
    model_name: str,
    adapter_path: str | None,
    prompt_token_ids: list[list[int]],
    tokenizer: Any,
    max_tokens: int,
    temperature: float,
    gpu_memory_utilization: float,
    seed: int | None = None,
    trust_remote_code: bool = False,
    max_model_len: int | None = None,
) -> list[str]:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    llm_kwargs: dict[str, Any] = {
        "model": model_name,
        "dtype": "bfloat16",
        "gpu_memory_utilization": gpu_memory_utilization,
        "trust_remote_code": trust_remote_code,
    }
    if max_model_len is not None:
        llm_kwargs["max_model_len"] = int(max_model_len)
    lora_request = None
    if adapter_path is not None:
        cfg_file = Path(adapter_path) / "adapter_config.json"
        if not cfg_file.exists():
            raise FileNotFoundError(f"Missing LoRA adapter_config.json at {cfg_file}")
        adapter_r = int(json.loads(cfg_file.read_text(encoding="utf-8")).get("r", 32))
        max_rank = max(16, 1 << (max(adapter_r, 1) - 1).bit_length())
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = max_rank
        lora_request = LoRARequest("actor", 1, adapter_path)

    llm = LLM(**llm_kwargs)
    sp_kwargs: dict[str, Any] = {
        "temperature": temperature,
        "top_p": 1.0 if temperature == 0.0 else 0.95,
        "max_tokens": max_tokens,
    }
    if getattr(tokenizer, "eos_token_id", None) is not None:
        sp_kwargs["stop_token_ids"] = [int(tokenizer.eos_token_id)]
    if seed is not None:
        sp_kwargs["seed"] = seed
    sampling_params = SamplingParams(**sp_kwargs)
    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_token_ids]
    outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)
    return [o.outputs[0].text for o in outputs]


def generate_hf(
    model_name: str,
    adapter_path: str | None,
    prompts: list[str],
    tokenizer: Any,
    max_tokens: int,
    temperature: float,
    batch_size: int,
    seed: int | None = None,
    trust_remote_code: bool = False,
) -> list[str]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=trust_remote_code,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
    model.eval()

    tokenizer.padding_side = "left"
    results: list[str] = []
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_tokens,
        "do_sample": temperature > 0.0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "repetition_penalty": 1.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95
    else:
        gen_kwargs["temperature"] = None
        gen_kwargs["top_p"] = None
        gen_kwargs["top_k"] = None

    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, **gen_kwargs)
        new_tokens = gen[:, enc["input_ids"].shape[1] :]
        results.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return results


def main() -> None:
    args = parse_args()
    cfg: dict[str, Any] = {}
    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    env_name = args.env or cfg.get("env")
    if not env_name:
        raise ValueError("Provide either --env or --config containing 'env'.")
    model_name = args.model or cfg.get("model_name_or_path", "Qwen/Qwen2.5-7B-Instruct")
    max_tokens = args.max_tokens or int(cfg.get("training", {}).get("max_completion_length", 1536))

    is_countdown = env_name.lower().strip() in ("countdown", "tinyzero")
    cfg_env = str(cfg.get("env", "")).lower().strip()
    same_env = (not args.env) or (cfg_env == env_name.lower().strip())
    env_kwargs = dict(cfg.get("env_kwargs", {})) if same_env else {}
    env_kwargs["load_train"] = False
    env_kwargs["load_eval"] = True
    if args.seed is not None:
        env_kwargs["seed"] = args.seed
    if args.max_eval_per_split is not None:
        if is_countdown:
            env_kwargs["max_eval_samples"] = args.max_eval_per_split
        else:
            env_kwargs["max_eval_per_split"] = args.max_eval_per_split

    task = get_env(env_name, **env_kwargs)

    trust_remote_code = bool(args.trust_remote_code or cfg.get("trust_remote_code", False))
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    eos_override = cfg.get("eos_token")
    if eos_override:
        tokenizer.eos_token = str(eos_override)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_prompts: list[str] = []
    all_prompt_ids: list[list[int]] = []
    slices: dict[str, tuple[int, int, Any]] = {}
    for split_name, ds in task.eval_datasets.items():
        start = len(all_prompts) if args.use_hf else len(all_prompt_ids)
        for row in ds:
            if args.use_hf:
                all_prompts.append(
                    tokenizer.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
                )
            else:
                ids = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)
                if not isinstance(ids, list):
                    ids = list(ids["input_ids"])
                all_prompt_ids.append(ids)
        end = len(all_prompts) if args.use_hf else len(all_prompt_ids)
        slices[split_name] = (start, end, ds)

    max_model_len = args.max_model_len or cfg.get("training", {}).get("vllm_max_model_length")
    if args.use_hf:
        completions = generate_hf(
            model_name,
            args.adapter,
            all_prompts,
            tokenizer,
            max_tokens,
            args.temperature,
            args.batch_size,
            seed=args.seed,
            trust_remote_code=trust_remote_code,
        )
    else:
        completions = generate_vllm(
            model_name,
            args.adapter,
            all_prompt_ids,
            tokenizer,
            max_tokens,
            args.temperature,
            args.gpu_memory_utilization,
            seed=args.seed,
            trust_remote_code=trust_remote_code,
            max_model_len=int(max_model_len) if max_model_len is not None else None,
        )

    summary: dict[str, dict[str, float]] = {}
    print(f"\n=== Evaluation: env={task.name} | model={model_name} | adapter={args.adapter or 'NONE (base)'} ===")
    print(f"{'Split':<10} {'N':>5} {'Exact Match':>14} {'Valid Format':>14}")
    print("-" * 47)

    total_correct = 0
    total_count = 0
    for split_name, (start, end, ds) in slices.items():
        split_comps = completions[start:end]
        exact = 0
        fmt_ok = 0
        for row, comp in zip(ds, split_comps):
            res = task.score_completion(comp, row)
            exact += int(res["exact_match"])
            fmt_ok += int(res["valid_format"])

        n = len(split_comps)
        acc = 100.0 * exact / max(n, 1)
        fmt = 100.0 * fmt_ok / max(n, 1)
        summary[split_name] = {"n": n, "exact_match_pct": round(acc, 2), "valid_format_pct": round(fmt, 2)}
        total_correct += exact
        total_count += n
        print(f"{split_name:<10} {n:>5} {acc:>13.1f}% {fmt:>13.1f}%")

    overall = 100.0 * total_correct / max(total_count, 1)
    summary["overall"] = {"n": total_count, "exact_match_pct": round(overall, 2)}
    print("-" * 47)
    print(f"{'Overall':<10} {total_count:>5} {overall:>13.1f}%\n")

    if args.save_json:
        out = Path(args.save_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved results to {out}")


if __name__ == "__main__":
    main()
