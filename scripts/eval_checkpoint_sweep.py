#!/usr/bin/env python3
"""Fast vLLM LoRA hot-swap evaluation sweep across R2 checkpoints for KL-vs-Eval-Reward frontiers."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from dual_lora_ppo.envs import get_env
from dual_lora_ppo.storage import create_s3_client, parse_storage_uri, upload_file

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate base + R2 LoRA checkpoints via a single vLLM engine.")
    parser.add_argument("--storage-uri", type=str, required=True, help="R2/S3 URI (e.g. r2://my-bucket).")
    parser.add_argument("--runs", nargs="+", required=True, help="Run prefixes (or run_name:min_step) under --storage-uri.")
    parser.add_argument("--skip-base", action="store_true", help="Skip base model evaluation (for incremental deltas).")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--env", type=str, default="countdown")
    parser.add_argument("--eval-size", type=int, default=2048)
    parser.add_argument("--max-eval-per-split", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--format-reward-weight", type=float, default=0.1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=None, help="Optional vLLM max_model_len cap.")
    parser.add_argument("--kv-cache-dtype", type=str, default=None, help="Optional vLLM kv_cache_dtype (e.g. fp8).")
    parser.add_argument("--max-lora-rank", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--save-json", type=str, required=True)
    parser.add_argument("--upload-dest", type=str, default=None, help="Optional remote relpath under --storage-uri.")
    return parser.parse_args()


def list_run_checkpoints(client: Any, bucket: str, prefix: str, run_name: str) -> list[tuple[int, str]]:
    """Return sorted `(step, s3_prefix)` pairs for all `checkpoint-<step>` dirs containing actor adapter."""
    base_prefix = "/".join(p for p in (prefix.strip("/"), run_name.strip("/"), "checkpoints") if p) + "/"
    paginator = client.get_paginator("list_objects_v2")
    ckpt_files: dict[int, set[str]] = {}
    for page in paginator.paginate(Bucket=bucket, Prefix=base_prefix):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(base_prefix) :]
            parts = rel.split("/")
            if len(parts) == 2:
                m = _CKPT_RE.match(parts[0])
                if m:
                    ckpt_files.setdefault(int(m.group(1)), set()).add(parts[1])
    out: list[tuple[int, str]] = []
    for step in sorted(ckpt_files):
        files = ckpt_files[step]
        if "adapter_config.json" in files and (
            "adapter_model.safetensors" in files or "adapter_model.bin" in files
        ):
            out.append((step, f"{base_prefix}checkpoint-{step}/"))
    return out


def download_actor_adapter(client: Any, bucket: str, ckpt_prefix: str, dest_dir: Path) -> Path:
    """Download only actor LoRA config + weights (skips critic/ and tokenizer files)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    paginator = client.get_paginator("list_objects_v2")
    wanted = {"adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"}
    found = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=ckpt_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(ckpt_prefix) :]
            if "/" not in rel and rel in wanted:
                client.download_file(bucket, key, str(dest_dir / rel))
                found += 1
    if found < 2:
        raise FileNotFoundError(f"Incomplete actor adapter under s3://{bucket}/{ckpt_prefix} (found {found} files)")
    return dest_dir


def score_outputs(
    outputs: list[Any],
    ds: Any,
    score_fn: Any,
    max_tokens: int,
    format_weight: float,
) -> dict[str, Any]:
    n = len(outputs)
    correct = 0
    fmt_ok = 0
    truncated = 0
    total_tokens = 0
    for row, out in zip(ds, outputs):
        comp = out.outputs[0]
        res = score_fn(comp.text, row)
        correct += int(res["exact_match"])
        fmt_ok += int(res["valid_format"])
        n_tok = len(comp.token_ids)
        total_tokens += n_tok
        if comp.finish_reason == "length" or n_tok >= max_tokens:
            truncated += 1

    acc = correct / max(n, 1)
    fmt = fmt_ok / max(n, 1)
    eval_reward = acc + format_weight * fmt
    return {
        "n": n,
        "correct": correct,
        "exact_match": round(acc, 5),
        "pass1_pct": round(100.0 * acc, 2),
        "valid_format": round(fmt, 5),
        "valid_format_pct": round(100.0 * fmt, 2),
        "eval_reward": round(eval_reward, 5),
        "mean_tokens": round(total_tokens / max(n, 1), 1),
        "truncated_frac": round(truncated / max(n, 1), 4),
    }


def score_all_splits(
    outputs: list[Any],
    slices: dict[str, tuple[int, int, Any]],
    score_fn: Any,
    max_tokens: int,
    format_weight: float,
) -> dict[str, Any]:
    if len(slices) == 1:
        _, (start, end, ds) = next(iter(slices.items()))
        return score_outputs(
            outputs[start:end],
            ds,
            score_fn,
            max_tokens,
            format_weight,
        )

    per_split: dict[str, Any] = {}
    all_rows: list[Any] = []
    all_outs: list[Any] = []
    for split_name, (start, end, ds) in slices.items():
        sp_outs = outputs[start:end]
        per_split[split_name] = score_outputs(
            sp_outs,
            ds,
            score_fn,
            max_tokens,
            format_weight,
        )
        all_rows.extend(ds)
        all_outs.extend(sp_outs)
    overall = score_outputs(
        all_outs,
        all_rows,
        score_fn,
        max_tokens,
        format_weight,
    )
    overall["splits"] = per_split
    return overall


def main() -> None:
    args = parse_args()
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    scheme, bucket, prefix = parse_storage_uri(args.storage_uri)
    client = create_s3_client(scheme)

    is_countdown = args.env.lower().strip() in ("countdown", "tinyzero")
    env_kwargs: dict[str, Any] = {
        "seed": args.seed,
        "format_reward_weight": args.format_reward_weight,
        "load_train": False,
        "load_eval": True,
    }
    if is_countdown:
        env_kwargs["eval_size"] = args.eval_size
    else:
        env_kwargs["max_eval_per_split"] = args.max_eval_per_split

    task = get_env(args.env, **env_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts: list[Any] = []
    slices: dict[str, tuple[int, int, Any]] = {}
    for split_name, ds in task.eval_datasets.items():
        start = len(prompts)
        for row in ds:
            ids = tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)
            if not isinstance(ids, list):
                ids = list(ids["input_ids"])
            prompts.append(TokensPrompt(prompt_token_ids=ids))
        slices[split_name] = (start, len(prompts), ds)

    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "dtype": "bfloat16",
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enable_lora": True,
        "max_lora_rank": args.max_lora_rank,
        "max_loras": 1,
    }
    if args.max_model_len is not None:
        llm_kwargs["max_model_len"] = int(args.max_model_len)
    if args.kv_cache_dtype:
        llm_kwargs["kv_cache_dtype"] = str(args.kv_cache_dtype)
    llm = LLM(**llm_kwargs)
    sp_kwargs: dict[str, Any] = {
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
    }
    if getattr(tokenizer, "eos_token_id", None) is not None:
        sp_kwargs["stop_token_ids"] = [int(tokenizer.eos_token_id)]
    sampling_params = SamplingParams(**sp_kwargs)

    results: dict[str, Any] = {
        "model": args.model,
        "env": args.env,
        "eval_size": len(prompts),
        "splits": list(slices.keys()),
        "max_tokens": args.max_tokens,
        "format_reward_weight": args.format_reward_weight,
        "base": None,
        "runs": {},
    }

    t0 = time.perf_counter()
    if not args.skip_base:
        print(f"[sweep] Evaluating base model ({args.model}) on {len(prompts)} prompts ({list(slices.keys())})...")
        base_outs = llm.generate(prompts, sampling_params)
        results["base"] = score_all_splits(
            base_outs,
            slices,
            task.score_completion,
            args.max_tokens,
            args.format_reward_weight,
        )
        print(
            f"[sweep] base: pass1={results['base']['pass1_pct']:.2f}% fmt={results['base']['valid_format_pct']:.2f}% "
            f"eval_reward={results['base']['eval_reward']:.4f} len={results['base']['mean_tokens']:.1f} "
            f"({time.perf_counter() - t0:.1f}s)"
        )

    lora_id = 1
    with tempfile.TemporaryDirectory(prefix="dual_lora_ppo_eval_sweep_") as tmp_root:
        tmp_path = Path(tmp_root)
        for run_spec in args.runs:
            if ":" in run_spec:
                run_name, min_step_str = run_spec.rsplit(":", 1)
                min_step = int(min_step_str)
            else:
                run_name, min_step = run_spec, 0
            ckpts = [(s, p) for s, p in list_run_checkpoints(client, bucket, prefix, run_name) if s >= min_step]
            print(f"\n[sweep] Run {run_name} (min_step={min_step}): found {len(ckpts)} checkpoints {[s for s, _ in ckpts]}")
            run_entries: list[dict[str, Any]] = []
            for step, ckpt_prefix in ckpts:
                t_step = time.perf_counter()
                ckpt_dir = tmp_path / f"{run_name}_step{step}"
                download_actor_adapter(client, bucket, ckpt_prefix, ckpt_dir)
                lora_req = LoRARequest(f"ckpt_{lora_id}", lora_id, str(ckpt_dir))
                lora_id += 1
                outs = llm.generate(prompts, sampling_params, lora_request=lora_req)
                metrics = score_all_splits(
                    outs,
                    slices,
                    task.score_completion,
                    args.max_tokens,
                    args.format_reward_weight,
                )
                metrics["step"] = step
                run_entries.append(metrics)
                shutil.rmtree(ckpt_dir, ignore_errors=True)
                print(
                    f"[sweep]   step {step:3d}: pass1={metrics['pass1_pct']:5.2f}% fmt={metrics['valid_format_pct']:5.2f}% "
                    f"eval_reward={metrics['eval_reward']:.4f} len={metrics['mean_tokens']:5.1f} "
                    f"trunc={100*metrics['truncated_frac']:4.1f}% ({time.perf_counter() - t_step:.1f}s)"
                )
            results["runs"][run_name] = run_entries

    out_path = Path(args.save_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[sweep] Saved full sweep to {out_path} (total {time.perf_counter() - t0:.1f}s)")

    if args.upload_dest:
        remote = upload_file(out_path, args.storage_uri, args.upload_dest)
        print(f"[sweep] Uploaded sweep JSON -> {remote}")


if __name__ == "__main__":
    main()
