#!/usr/bin/env python3
"""Unified training entrypoint for Dual-LoRA PPO and LoRA GRPO on RLVR tasks."""

from __future__ import annotations

import argparse
import dataclasses
import os
import subprocess
from pathlib import Path
from typing import Any

import yaml
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import GRPOConfig

from dual_lora_ppo.config import DualLoRAPPOConfig, resolve_model_init_kwargs
from dual_lora_ppo.envs import get_env, make_overlong_penalty_reward
from dual_lora_ppo.metrics import LoRARankCallback
from dual_lora_ppo.optim import MuonWithAuxAdam, build_muon_param_groups
from dual_lora_ppo.storage import ObjectStorageUploadCallback, resolve_checkpoint_path, upload_adapter_dir
from dual_lora_ppo.trainer import DualLoRAPPOTrainer, FastGRPOTrainer


class MuonGRPOTrainer(FastGRPOTrainer):
    """Thin GRPOTrainer subclass that swaps AdamW for MuonWithAuxAdam on 2D LoRA weights."""

    def __init__(self, *args: Any, muon_momentum: float = 0.95, muon_ns_steps: int = 5, **kwargs: Any) -> None:
        self._muon_momentum = muon_momentum
        self._muon_ns_steps = muon_ns_steps
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        param_groups = build_muon_param_groups(
            [(trainable, self.args.learning_rate, self.args.weight_decay, True)],
            muon_momentum=self._muon_momentum,
            muon_ns_steps=self._muon_ns_steps,
        )
        self.optimizer = MuonWithAuxAdam(
            param_groups,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
        )
        return self.optimizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Dual-LoRA PPO or LoRA GRPO via TRL.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--algo", choices=["ppo", "grpo"], default=None, help="Override algorithm.")
    parser.add_argument("--env", type=str, default=None, help="Override environment name.")
    parser.add_argument("--model", type=str, default=None, help="Override base model ID.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output_dir.")
    parser.add_argument("--run-name", type=str, default=None, help="Override W&B / R2 run_name.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps.")
    parser.add_argument("--vllm-mode", choices=["colocate", "server"], default=None)
    parser.add_argument("--vllm-server-host", type=str, default=None)
    parser.add_argument("--vllm-server-port", type=int, default=None)
    parser.add_argument("--no-vllm", action="store_true", help="Disable vLLM (use HF generate).")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging.")
    parser.add_argument(
        "--upload-uri",
        type=str,
        default=None,
        help="Optional R2/S3 URI (e.g. r2://dual-lora-ppo-adapters) to upload checkpoints and final adapters.",
    )
    parser.add_argument("--no-upload", action="store_true", help="Disable R2/S3 adapter uploads (e.g. smoke tests).")
    parser.add_argument("--attn-implementation", type=str, default=None, help="Override attn_implementation.")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override gradient_checkpointing (pass --gradient-checkpointing for 80GB GPUs).",
    )
    parser.add_argument("--scoring-batch-size", type=int, default=None, help="Override no_grad scoring batch size.")
    parser.add_argument("--gae-method", choices=["scan", "cpu", "loop"], default=None, help="Override GAE method.")
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Optional local checkpoint path or r2:///s3:// checkpoint prefix to resume from.",
    )
    parser.add_argument(
        "--min-gpu-power-watts",
        type=float,
        default=None,
        help="Abort startup if any visible GPU has nvidia-smi power.limit below this threshold in Watts.",
    )
    return parser.parse_args()


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


_GRPO_PERF_ARG_DEFAULTS: dict[str, Any] = {
    "scoring_batch_size": None,
    "sort_scoring_by_length": True,
    "defer_old_logps": True,
    "use_liger_block_kernels": True,
    "fast_lora_autocast": True,
}

_SIDE_HANDLED_GRPO_KEYS = frozenset(
    {
        "optimizer_type",
        "muon_momentum",
        "muon_ns_steps",
        "attn_implementation",
        "overlong_buffer_len",
        "overlong_penalty",
        *_GRPO_PERF_ARG_DEFAULTS.keys(),
    }
)


def attach_grpo_perf_args(training_args: Any, raw_kwargs: dict[str, Any]) -> Any:
    """Attach FastGRPOTrainer / FastRolloutScoringMixin perf flags onto TRL's GRPOConfig."""
    for key, default in _GRPO_PERF_ARG_DEFAULTS.items():
        setattr(training_args, key, raw_kwargs.get(key, default))
    return training_args


def filter_config_kwargs(
    config_cls: type,
    raw_kwargs: dict[str, Any],
    *,
    ignore_dropped: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Filter kwargs to fields supported by `config_cls` (warns on unexpected dropped keys)."""
    valid_fields = {f.name for f in dataclasses.fields(config_cls)}
    dropped = sorted(k for k in raw_kwargs if k not in valid_fields and k not in ignore_dropped)
    if dropped:
        print(f"[dual-lora-ppo] WARNING: Ignoring unsupported {config_cls.__name__} keys: {dropped}")
    return {k: v for k, v in raw_kwargs.items() if k in valid_fields}


def check_gpu_power(min_power_watts: float | None = None) -> None:
    """Log visible GPU power limits and warn/fail if a host is power-throttled."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,power.limit,power.default_limit,power.max_limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
    except Exception:
        return
    for idx, line in enumerate(out.splitlines()):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        name, mem_mib, pwr_cur, pwr_def, pwr_max = parts[:5]
        print(
            f"[gpu:{idx}] {name} | VRAM={mem_mib} MiB | "
            f"power_limit={pwr_cur}W (default={pwr_def}W, max={pwr_max}W)"
        )
        try:
            cur_w = float(pwr_cur)
        except ValueError:
            continue
        try:
            def_w = float(pwr_def)
            if def_w > 0 and cur_w < 0.85 * def_w:
                print(
                    f"[gpu:{idx}] WARNING: GPU power limit ({cur_w:.0f}W) is <85% of default TDP ({def_w:.0f}W); "
                    "host is power-throttled and SM clocks will be reduced."
                )
        except ValueError:
            pass
        if min_power_watts is not None and cur_w < float(min_power_watts):
            raise RuntimeError(
                f"GPU {idx} ({name}) power limit {cur_w:.1f}W is below --min-gpu-power-watts {min_power_watts:.1f}W."
            )


def main() -> None:
    cli = parse_args()
    check_gpu_power(min_power_watts=cli.min_gpu_power_watts)
    cfg = load_yaml_config(cli.config)

    algo = (cli.algo or cfg.get("algo", "ppo")).lower()
    env_name = cli.env or cfg["env"]
    model_name = cli.model or cfg["model_name_or_path"]
    output_dir = cli.output_dir or cfg["output_dir"]
    if cli.run_name:
        run_name = cli.run_name
    elif cli.output_dir:
        run_name = Path(output_dir).name
    else:
        run_name = cfg.get("run_name") or Path(output_dir).name

    env_kwargs = dict(cfg.get("env_kwargs", {}))
    env_kwargs["load_train"] = True
    env_kwargs["load_eval"] = False
    task = get_env(env_name, **env_kwargs)

    lora_defaults: dict[str, Any] = {
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.0,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    lora_defaults.update(cfg.get("lora", {}))
    peft_config = LoraConfig(**lora_defaults)

    train_kwargs = dict(cfg.get("training", {}))
    train_kwargs["output_dir"] = output_dir
    train_kwargs["run_name"] = run_name
    if task.reward_weights is not None:
        train_kwargs.setdefault("reward_weights", task.reward_weights)
    if "reward_weights" in train_kwargs and len(train_kwargs["reward_weights"]) != len(task.reward_funcs):
        raise ValueError(
            f"reward_weights length ({len(train_kwargs['reward_weights'])}) != "
            f"reward_funcs length ({len(task.reward_funcs)})."
        )

    if cli.max_steps is not None:
        train_kwargs["max_steps"] = cli.max_steps
    if cli.vllm_mode is not None:
        train_kwargs["vllm_mode"] = cli.vllm_mode
    if cli.vllm_server_host is not None:
        train_kwargs["vllm_server_host"] = cli.vllm_server_host
    if cli.vllm_server_port is not None:
        train_kwargs["vllm_server_port"] = cli.vllm_server_port
    if cli.no_vllm:
        train_kwargs["use_vllm"] = False
    if cli.no_wandb:
        train_kwargs["report_to"] = "none"
    if cli.attn_implementation is not None:
        train_kwargs["attn_implementation"] = cli.attn_implementation
    if cli.gradient_checkpointing is not None:
        train_kwargs["gradient_checkpointing"] = cli.gradient_checkpointing
    if cli.scoring_batch_size is not None:
        train_kwargs["scoring_batch_size"] = cli.scoring_batch_size
    if cli.gae_method is not None:
        train_kwargs["gae_method"] = cli.gae_method

    # Ensure both GRPO and PPO load frozen base weights in bf16/fp16 (TRL defaults to float32).
    resolved_init_kwargs = resolve_model_init_kwargs(
        train_kwargs.get("model_init_kwargs"),
        attn_implementation=train_kwargs.get("attn_implementation"),
        bf16=bool(train_kwargs.get("bf16", False)),
        fp16=bool(train_kwargs.get("fp16", False)),
        override_attn=cli.attn_implementation is not None,
    )
    if resolved_init_kwargs is not None:
        train_kwargs["model_init_kwargs"] = resolved_init_kwargs

    trust_remote_code = bool(cfg.get("trust_remote_code", False))
    if trust_remote_code:
        init_kw = dict(train_kwargs.get("model_init_kwargs") or {})
        init_kw.setdefault("trust_remote_code", True)
        train_kwargs["model_init_kwargs"] = init_kw

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    eos_override = cfg.get("eos_token")
    if eos_override:
        tokenizer.eos_token = str(eos_override)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if algo == "ppo":
        training_args = DualLoRAPPOConfig(**filter_config_kwargs(DualLoRAPPOConfig, train_kwargs))
        trainer = DualLoRAPPOTrainer(
            model=model_name,
            reward_funcs=task.reward_funcs,
            args=training_args,
            train_dataset=task.train_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
    elif algo == "grpo":
        optimizer_type = str(train_kwargs.get("optimizer_type", "adamw")).lower()
        if optimizer_type not in ("adamw", "muon"):
            raise ValueError(f"Unsupported optimizer_type {optimizer_type!r}; expected 'adamw' or 'muon'.")
        muon_momentum = float(train_kwargs.get("muon_momentum", 0.95))
        muon_ns_steps = int(train_kwargs.get("muon_ns_steps", 5))

        grpo_reward_funcs = list(task.reward_funcs)
        overlong_pen = float(train_kwargs.get("overlong_penalty", 0.0) or 0.0)
        if overlong_pen > 0.0:
            overlong_buf = int(train_kwargs.get("overlong_buffer_len", 0) or 0)
            max_comp_len = int(train_kwargs.get("max_completion_length", 1024))
            grpo_reward_funcs.append(
                make_overlong_penalty_reward(
                    max_completion_length=max_comp_len,
                    buffer_len=overlong_buf,
                    max_penalty=overlong_pen,
                    tokenizer=tokenizer,
                )
            )
            if "reward_weights" in train_kwargs and train_kwargs["reward_weights"] is not None:
                train_kwargs["reward_weights"] = list(train_kwargs["reward_weights"]) + [1.0]

        training_args = attach_grpo_perf_args(
            GRPOConfig(**filter_config_kwargs(GRPOConfig, train_kwargs, ignore_dropped=_SIDE_HANDLED_GRPO_KEYS)),
            train_kwargs,
        )
        if optimizer_type == "muon":
            trainer = MuonGRPOTrainer(
                model=model_name,
                reward_funcs=grpo_reward_funcs,
                args=training_args,
                train_dataset=task.train_dataset,
                processing_class=tokenizer,
                peft_config=peft_config,
                muon_momentum=muon_momentum,
                muon_ns_steps=muon_ns_steps,
            )
        else:
            trainer = FastGRPOTrainer(
                model=model_name,
                reward_funcs=grpo_reward_funcs,
                args=training_args,
                train_dataset=task.train_dataset,
                processing_class=tokenizer,
                peft_config=peft_config,
            )
    else:
        raise ValueError(f"Unsupported algo: {algo!r}")

    # Inject LoRA effective/stable rank diagnostics BEFORE WandbCallback so W&B logs them in-step.
    adapter_aliases = (
        {training_args.actor_adapter_name: "actor", training_args.critic_adapter_name: "critic"}
        if algo == "ppo"
        else {"default": "actor"}
    )
    trainer.callback_handler.callbacks.insert(0, LoRARankCallback(adapter_aliases=adapter_aliases))

    upload_uri = (
        ""
        if cli.no_upload
        else (cli.upload_uri or cfg.get("upload_uri") or os.environ.get("ADAPTER_STORAGE_URI", "")).strip()
    )
    if upload_uri:
        trainer.add_callback(ObjectStorageUploadCallback(storage_uri=upload_uri, run_name=run_name))

    resume_ckpt: str | None = None
    if cli.resume_from_checkpoint:
        resume_cache = Path("/tmp/dual_lora_ppo_resume") / run_name
        resume_ckpt = resolve_checkpoint_path(cli.resume_from_checkpoint, resume_cache)

    critic_info = f" critic={training_args.critic_type}" if algo == "ppo" else ""
    print(
        f"[dual-lora-ppo] Starting algo={algo}{critic_info} env={task.name} model={model_name} "
        f"train_rows={len(task.train_dataset)} output={output_dir}"
        + (f" resume={resume_ckpt}" if resume_ckpt else "")
        + (f" upload={upload_uri}" if upload_uri else "")
    )
    trainer.train(resume_from_checkpoint=resume_ckpt)
    trainer.save_model(output_dir)
    print(f"[dual-lora-ppo] Saved final checkpoint to {output_dir}")

    if upload_uri and trainer.is_world_process_zero():
        try:
            uploaded = upload_adapter_dir(output_dir, upload_uri, run_subpath=f"{run_name}/final")
            print(
                f"[dual-lora-ppo] Uploaded {len(uploaded)} final adapter files -> "
                f"{upload_uri.rstrip('/')}/{run_name}/final"
            )
        except Exception as exc:
            print(f"[dual-lora-ppo] WARNING: Failed to upload final adapter to {upload_uri}: {exc}")


if __name__ == "__main__":
    main()
