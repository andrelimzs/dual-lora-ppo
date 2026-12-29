"""Dual-LoRA PPO trainer extending TRL's GRPOTrainer (compatible with TRL 0.16 – 1.20+).

Architecture:
  - 1 frozen bf16 base model (e.g. Qwen2.5-7B-Instruct)
  - Adapter 1 ('default'): Actor / Policy LoRA (synced to vLLM for rollouts)
  - Adapter 2 ('critic'):  Critic / Value LoRA + external fp32 ValueHead (skips lm_head)
  - Reference policy:      Frozen base via `disable_adapter()`
  - Two-phase backward:    Actor fwd+bwd, free activations, then Critic fwd+bwd
                           (gradient-checkpointing safe & halves peak activation VRAM)
"""

from __future__ import annotations

import copy
import functools
import inspect
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, load_peft_weights, set_peft_model_state_dict
from trl import GRPOTrainer

from dual_lora_ppo.config import DualLoRAPPOConfig, resolve_model_init_kwargs
from dual_lora_ppo.gae import (
    build_token_rewards,
    compute_gae,
    compute_overlong_penalty,
    compute_ppo_policy_loss,
    compute_ppo_value_loss,
    compute_two_hot_value_loss,
    masked_whiten,
)
from dual_lora_ppo.optim import MuonWithAuxAdam, build_muon_param_groups
from dual_lora_ppo.value_head import DistributionalValueHead, ValueHead, load_value_head


_LIGER_APPLIED_TYPES: set[str] = set()


def _configure_fast_cuda(model: Any) -> None:
    """Enable cuDNN SDPA on CUDA and disable KV cache during training."""
    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(True)
    for cfg in (
        getattr(model, "config", None),
        getattr(model.get_base_model(), "config", None) if hasattr(model, "get_base_model") else None,
    ):
        if cfg is None:
            continue
        if hasattr(cfg, "use_cache"):
            cfg.use_cache = False


def _install_vllm_sleep_cache_guards(trainer: Any) -> None:
    """Flush PyTorch CUDA allocator around vLLM sleep/wake so high vllm_gpu_memory_utilization never OOMs."""
    vllm_gen = getattr(trainer, "vllm_generation", None)
    if vllm_gen is None or not bool(getattr(vllm_gen, "enable_sleep_mode", False)):
        return
    if getattr(vllm_gen, "_dual_lora_ppo_sleep_cache_guarded", False):
        return
    if hasattr(vllm_gen, "generate"):
        orig_gen = vllm_gen.generate

        @functools.wraps(orig_gen)
        def _cache_guarded_generate(*g_args: Any, **g_kwargs: Any) -> Any:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            try:
                return orig_gen(*g_args, **g_kwargs)
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        vllm_gen.generate = _cache_guarded_generate
    vllm_gen._dual_lora_ppo_sleep_cache_guarded = True


def apply_liger_block_kernels_to_model(model: Any) -> int:
    """Patch RMSNorm, SwiGLU, and RoPE via liger-kernel AFTER model & vLLM initialization.

    Must run after `super().__init__()` so colocated vLLM's TorchDynamo CUDA-graph capture
    never sees liger_rotary_pos_emb's `@torch.compiler.disable` wrapper. Patches RMSNorm and
    SwiGLU directly on the training model instance (preserving PEFT LoRA wrappers and sharing
    existing weight tensors with zero extra VRAM), and leaves `lm_head` untouched so TRL 1.20's
    native `fused_lm_head=True` stays intact. Returns the number of patched submodules/ops.
    """
    base_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    model_type = str(getattr(getattr(base_lm, "config", None), "model_type", "") or "").lower()
    if model_type not in ("qwen2", "qwen3", "llama", "mistral"):
        return 0

    try:
        from liger_kernel.ops.swiglu import LigerSiLUMulFunction
        from liger_kernel.transformers.rms_norm import LigerRMSNorm
        from liger_kernel.transformers.rope import liger_rotary_pos_emb
    except ImportError:
        return 0

    trunk = getattr(base_lm, "model", None)
    if trunk is None or not hasattr(trunk, "layers"):
        return 0

    patched = 0

    def _wrap_rms_norm(norm_mod: Any) -> Any:
        if norm_mod is None or isinstance(norm_mod, LigerRMSNorm):
            return norm_mod
        if not hasattr(norm_mod, "weight"):
            return norm_mod
        eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
        liger_norm = LigerRMSNorm(hidden_size=norm_mod.weight.numel(), eps=eps)
        liger_norm.weight = norm_mod.weight
        return liger_norm

    def _patch_swiglu_mlp(mlp: Any) -> bool:
        if mlp is None or getattr(mlp, "_dual_lora_ppo_liger_swiglu", False):
            return False
        if not (hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj")):
            return False

        def _liger_mlp_forward(x: torch.Tensor, _mlp: Any = mlp) -> torch.Tensor:
            return _mlp.down_proj(LigerSiLUMulFunction.apply(_mlp.gate_proj(x), _mlp.up_proj(x)))

        mlp.forward = _liger_mlp_forward
        mlp._dual_lora_ppo_liger_swiglu = True
        return True

    if hasattr(trunk, "norm"):
        new_norm = _wrap_rms_norm(trunk.norm)
        if new_norm is not trunk.norm:
            trunk.norm = new_norm
            patched += 1

    for layer in trunk.layers:
        for attr in ("input_layernorm", "post_attention_layernorm"):
            if hasattr(layer, attr):
                old_mod = getattr(layer, attr)
                new_mod = _wrap_rms_norm(old_mod)
                if new_mod is not old_mod:
                    setattr(layer, attr, new_mod)
                    patched += 1
        if _patch_swiglu_mlp(getattr(layer, "mlp", None)):
            patched += 1

    # Patch model-family RoPE function after vLLM has finished compiling its CUDA graphs.
    if model_type not in _LIGER_APPLIED_TYPES:
        try:
            import importlib

            mod = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
            if hasattr(mod, "apply_rotary_pos_emb"):
                mod.apply_rotary_pos_emb = liger_rotary_pos_emb
                _LIGER_APPLIED_TYPES.add(model_type)
                patched += 1
        except Exception:
            pass

    return patched


# Backwards-compatible alias for unit tests.
apply_liger_block_kernels_for_model = apply_liger_block_kernels_to_model


def enable_autocast_bf16_lora(model: Any) -> int:
    """Bypass PEFT's redundant bf16->fp32 input upcast inside bf16 autocast.

    PEFT's `LoraLayer.forward` calls `self._cast_input_dtype(x, lora_A.weight.dtype)`, which
    copies every `(B, T, H)` and `(B, T, FFN)` activation tensor from bf16 to fp32 even when
    PyTorch autocast immediately casts it back to bf16 inside `F.linear`. Skipping that copy
    inside bf16 autocast keeps LoRA weights and gradients strictly float32, gives bit-exact
    forward parity, and speeds up every forward, backward, and scoring pass.
    """
    patched = 0
    for module in model.modules():
        if not (hasattr(module, "lora_A") and hasattr(module, "_cast_input_dtype")):
            continue
        if getattr(module, "_dual_lora_ppo_fast_cast_patched", False):
            continue
        orig_cast = module._cast_input_dtype

        def _fast_cast(x: torch.Tensor, dtype: torch.dtype, _orig: Callable[..., Any] = orig_cast) -> torch.Tensor:
            if torch.is_autocast_enabled(x.device.type) and x.dtype == torch.bfloat16 and dtype == torch.float32:
                return x
            return _orig(x, dtype)

        module._cast_input_dtype = _fast_cast
        module._dual_lora_ppo_fast_cast_patched = True
        patched += 1
    return patched


class FastRolloutScoringMixin:
    """Shared P0.1 + P0.2 rollout scoring speedups for both DualLoRAPPOTrainer and GRPOTrainer.

    - P0.1 (`defer_old_logps`): When `kl_in_reward=False`, `lora_dropout=0`, and
      `steps_per_generation <= gradient_accumulation_steps`, actor weights during iteration 0
      are identical to rollout time. Skips TRL's redundant `old_per_token_logps` no_grad pass
      and caches `per_token_logps.detach()` from iteration 0 into each micro-batch dict for
      exact ratio clipping on iteration >= 1.
    - P0.2 (`sort_scoring_by_length`): Overrides `_get_per_token_logps_and_entropies` during
      no_grad rollout scoring (`ref_per_token_logps` and fallback `old_per_token_logps`) to
      sort sequences by length and trim both prompt left-padding and completion right-padding
      per chunk, eliminating 40%-68% padding waste.
    """

    _in_rollout_scoring: bool = False
    _old_logps_cache_target: Optional[dict[str, Any]] = None

    def _has_active_lora_dropout(self) -> bool:
        cached = getattr(self, "_has_lora_dropout", None)
        if cached is not None:
            return bool(cached)
        model = getattr(self, "model", None)
        if model is None:
            return False
        unwrapped = self.accelerator.unwrap_model(model) if hasattr(self, "accelerator") else model
        peft_cfg = getattr(unwrapped, "peft_config", None)
        if isinstance(peft_cfg, dict):
            return any(float(getattr(cfg, "lora_dropout", 0.0) or 0.0) > 0.0 for cfg in peft_cfg.values())
        return False

    def _can_defer_old_logps(self) -> bool:
        if not bool(getattr(self.args, "defer_old_logps", True)):
            return False
        if bool(getattr(self.args, "kl_in_reward", False)):
            return False
        if self._has_active_lora_dropout():
            return False
        grad_accum = int(getattr(self.args, "gradient_accumulation_steps", 1) or 1)
        steps_per_gen = int(getattr(self.args, "steps_per_generation", grad_accum) or grad_accum)
        # Exact iff all micro-batches in iter 0 run before any optimizer step mutates actor weights.
        return steps_per_gen <= grad_accum

    @contextmanager
    def _rollout_scoring_context(self):
        """Enable length-sorted scoring and (when exact) skip TRL's redundant old_logps pass."""
        prev_in_scoring = getattr(self, "_in_rollout_scoring", False)
        self._in_rollout_scoring = True
        defer = (
            getattr(self, "model", None) is not None
            and self.model.training
            and self._can_defer_old_logps()
            and getattr(self, "num_iterations", 1) > 1
        )
        orig_num_iters = getattr(self, "num_iterations", 1)
        if defer:
            self.num_iterations = 1
        try:
            yield defer
        finally:
            if defer:
                self.num_iterations = orig_num_iters
            self._in_rollout_scoring = prev_in_scoring

    @staticmethod
    def _build_scoring_chunks(
        attention_mask: torch.Tensor,
        logits_to_keep: int,
        batch_size: int,
        sort_by_length: bool,
    ) -> list[tuple[torch.Tensor, int, int]]:
        """Build (indices, prompt_start, comp_len) chunks trimmed to each chunk's active span.

        Trims leading prompt left-padding and trailing completion right-padding so shorter
        completions never waste attention/MLP FLOPs on the batch's longest sequence.
        """
        n_rows, total_len = attention_mask.shape
        prompt_len = total_len - logits_to_keep
        if not sort_by_length or n_rows <= 1 or prompt_len <= 0 or logits_to_keep <= 0:
            return [
                (torch.arange(start, min(start + batch_size, n_rows), device=attention_mask.device), 0, logits_to_keep)
                for start in range(0, n_rows, batch_size)
            ]

        prompt_mask = attention_mask[:, :prompt_len] > 0
        comp_mask = attention_mask[:, prompt_len:] > 0
        seq_lens = attention_mask.sum(dim=1)
        order = torch.argsort(seq_lens)

        p_pos = torch.arange(prompt_len, device=attention_mask.device).unsqueeze(0)
        c_pos = torch.arange(logits_to_keep, device=attention_mask.device).unsqueeze(0)
        # First valid token index per prompt (default prompt_len-1 if all padding).
        p_first = torch.where(prompt_mask, p_pos, prompt_len - 1).min(dim=1).values
        # Rightmost valid token length per completion (min 1 so slicing is always valid).
        c_last_plus_1 = torch.where(comp_mask, c_pos + 1, 0).max(dim=1).values.clamp_min(1)

        chunks: list[tuple[torch.Tensor, int, int]] = []
        for start in range(0, n_rows, batch_size):
            idx = order[start : start + batch_size]
            p_start = int(p_first[idx].min().item())
            c_max = int(c_last_plus_1[idx].max().item())
            chunks.append((idx, p_start, c_max))
        return chunks

    def _get_per_token_logps_and_entropies(
        self,
        model: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
        batch_size: Optional[int] = None,
        compute_entropy: bool = False,
        **kwargs: Any,
    ):
        sort_scoring = bool(getattr(self.args, "sort_scoring_by_length", True))
        has_extra_inputs = any(v is not None and v is not False for v in kwargs.values())

        if (
            getattr(self, "_in_rollout_scoring", False)
            and sort_scoring
            and not has_extra_inputs
            and input_ids.size(0) > 1
        ):
            n_rows, total_len = input_ids.shape
            prompt_len = total_len - logits_to_keep
            scoring_bs = getattr(self.args, "scoring_batch_size", None)
            if scoring_bs is not None:
                chunk_bs = int(scoring_bs)
            else:
                chunk_bs = int(batch_size or n_rows)
            chunk_bs = max(chunk_bs, 1)

            out_logps: Optional[torch.Tensor] = None
            out_entropies: Optional[torch.Tensor] = None
            aux_losses: list[torch.Tensor] = []
            arity = 2

            for idx, p_start, c_max in self._build_scoring_chunks(
                attention_mask, logits_to_keep, chunk_bs, sort_by_length=True
            ):
                ids_c = input_ids[idx, p_start : prompt_len + c_max]
                mask_c = attention_mask[idx, p_start : prompt_len + c_max]
                res_c = super()._get_per_token_logps_and_entropies(
                    model,
                    ids_c,
                    mask_c,
                    c_max,
                    batch_size=None,
                    compute_entropy=compute_entropy,
                    **kwargs,
                )
                if isinstance(res_c, tuple):
                    arity = len(res_c)
                    lp_c = res_c[0]
                    ent_c = res_c[1] if arity > 1 else None
                    aux_c = res_c[2] if arity > 2 else None
                else:
                    arity = 1
                    lp_c, ent_c, aux_c = res_c, None, None

                if out_logps is None:
                    out_logps = torch.zeros((n_rows, logits_to_keep), dtype=lp_c.dtype, device=lp_c.device)
                out_logps[idx, :c_max] = lp_c

                if compute_entropy and ent_c is not None:
                    if out_entropies is None:
                        out_entropies = torch.zeros((n_rows, logits_to_keep), dtype=ent_c.dtype, device=ent_c.device)
                    out_entropies[idx, :c_max] = ent_c
                if aux_c is not None:
                    aux_losses.append(aux_c)

            assert out_logps is not None
            mean_aux = torch.stack(aux_losses).mean() if aux_losses else None
            if arity == 1:
                return out_logps
            if arity == 2:
                return out_logps, out_entropies
            return out_logps, out_entropies, mean_aux

        res = super()._get_per_token_logps_and_entropies(
            model,
            input_ids,
            attention_mask,
            logits_to_keep,
            batch_size=batch_size,
            compute_entropy=compute_entropy,
            **kwargs,
        )
        cache_target = getattr(self, "_old_logps_cache_target", None)
        if cache_target is not None:
            lp = res[0] if isinstance(res, tuple) else res
            cache_target["old_per_token_logps"] = lp.detach()
            self._old_logps_cache_target = None
        if getattr(self, "_capture_last_logps", False):
            lp = res[0] if isinstance(res, tuple) else res
            self._last_captured_logps = lp.detach()
            self._capture_last_logps = False
        return res


class FastGRPOTrainer(FastRolloutScoringMixin, GRPOTrainer):
    """TRL GRPOTrainer with P0.1/P0.2 scoring speedups + P2 Liger block kernels & bf16 LoRA autocast."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        unwrapped = self.accelerator.unwrap_model(self.model)
        _configure_fast_cuda(unwrapped)
        _install_vllm_sleep_cache_guards(self)
        if bool(getattr(self.args, "use_liger_block_kernels", True)):
            apply_liger_block_kernels_to_model(unwrapped)
        if bool(getattr(self.args, "bf16", False)) and bool(getattr(self.args, "fast_lora_autocast", True)):
            enable_autocast_bf16_lora(unwrapped)

    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        with self._rollout_scoring_context():
            return super()._generate_and_score_completions(inputs)

    def _compute_loss(self, model: Any, inputs: dict[str, Any]) -> torch.Tensor:
        cache_target = (
            inputs
            if (
                model.training
                and inputs.get("old_per_token_logps") is None
                and self._can_defer_old_logps()
                and getattr(self, "num_iterations", 1) > 1
            )
            else None
        )
        prev_target = getattr(self, "_old_logps_cache_target", None)
        self._old_logps_cache_target = cache_target
        beta_val = float(getattr(self.args, "beta", getattr(self, "beta", 0.0)) or 0.0)
        self._capture_last_logps = bool(beta_val > 0.0 and inputs.get("ref_per_token_logps") is not None)
        self._last_captured_logps = None
        try:
            loss = super()._compute_loss(model, inputs)
            lp = self._last_captured_logps
            if lp is not None and inputs.get("ref_per_token_logps") is not None:
                with torch.no_grad():
                    seq_len = lp.shape[1]
                    ref_logps = inputs["ref_per_token_logps"][:, :seq_len].detach().float()
                    mask_f = inputs["completion_mask"][:, :seq_len].float()
                    ref_diff = torch.where(mask_f > 0, ref_logps - lp.float(), 0.0).clamp(-20.0, 20.0)
                    per_token_kl = torch.exp(ref_diff) - ref_diff - 1.0
                    seq_kl = (per_token_kl * mask_f).sum(dim=-1).mean()
                    mode = "train" if model.training else "eval"
                    if hasattr(self, "_metrics") and mode in self._metrics:
                        val = self.accelerator.gather(seq_kl).nanmean().item() if hasattr(self, "accelerator") else seq_kl.item()
                        self._metrics[mode]["seq_kl"].append(float(val))
            return loss
        finally:
            self._old_logps_cache_target = prev_target
            self._capture_last_logps = False
            self._last_captured_logps = None


class DualLoRAPPOTrainer(FastRolloutScoringMixin, GRPOTrainer):
    """Extends TRL GRPOTrainer to PPO using dual LoRA adapters on a shared frozen backbone."""

    def __init__(
        self,
        model: Any,
        reward_funcs: Any,
        args: DualLoRAPPOConfig,
        train_dataset: Any = None,
        eval_dataset: Any = None,
        processing_class: Any = None,
        peft_config: Optional[LoraConfig] = None,
        critic_peft_config: Optional[LoraConfig] = None,
        **kwargs: Any,
    ) -> None:
        if peft_config is None and not isinstance(model, PeftModel):
            raise ValueError("DualLoRAPPOTrainer requires `peft_config` or a pre-wrapped PeftModel.")

        self.actor_adapter_name = args.actor_adapter_name
        self.critic_adapter_name = args.critic_adapter_name

        # Capture unnormalized per-function rewards keyed by index during TRL's rollout scoring.
        self._captured_rewards: dict[int, list[float | None]] = {}
        self._pending_ppo_metrics: dict[str, dict[str, list[torch.Tensor]]] = {"train": {}, "eval": {}}
        self._actor_params: list[torch.nn.Parameter] = []
        self._critic_params: list[torch.nn.Parameter] = []
        self._last_critic_ev: float = float("-inf")
        self._critic_warmup_done: bool = False
        self._step_ran_actor: bool = False
        self._step_ran_critic: bool = False
        self._critic_updated_since_gae: bool = False
        self._needs_vhead_zero_grad: bool = False
        self._micro_in_step: int = 0
        self._step_normalizer_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        self._stratified_buffer_id: Optional[int] = None
        self._critic_param_group_indices: Optional[tuple[int, list[int]]] = None
        self._critic_ev_moments: Optional[list[torch.Tensor]] = None
        self._cached_trl_logps_spec: Optional[tuple[Optional[Callable[..., Any]], bool, bool]] = None
        wrapped_rewards = self._wrap_reward_funcs(reward_funcs)

        # Forward attn_implementation and bf16/fp16 load dtype into TRL's model_init_kwargs.
        # TRL's create_model_from_path defaults to float32 unless dtype is set explicitly.
        if isinstance(model, str):
            resolved_init_kwargs = self._resolve_model_init_kwargs(args)
            if resolved_init_kwargs is not None:
                args.model_init_kwargs = resolved_init_kwargs

        super().__init__(
            model=model,
            reward_funcs=wrapped_rewards,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            peft_config=peft_config,
            **kwargs,
        )

        if self.accelerator.num_processes > 1:
            raise NotImplementedError(
                "DualLoRAPPOTrainer is designed for single-process training "
                "(1 GPU colocate, or 2 GPUs via `scripts/launch_2gpu.sh` with vLLM server on GPU 0)."
            )
        if int(getattr(args, "critic_num_minibatches", 1) or 1) > 1 and (
            getattr(self, "is_deepspeed_enabled", False)
            or getattr(self, "is_fsdp_enabled", False)
            or getattr(self.accelerator, "scaler", None) is not None
        ):
            raise NotImplementedError(
                "critic_num_minibatches > 1 requires single-GPU bf16/fp32 without DeepSpeed, FSDP, or GradScaler."
            )

        unwrapped = self.accelerator.unwrap_model(self.model)
        if not isinstance(unwrapped, PeftModel):
            raise RuntimeError("Expected self.model to be a PeftModel after GRPOTrainer init.")
        _configure_fast_cuda(unwrapped)
        _install_vllm_sleep_cache_guards(self)

        if self.critic_adapter_name not in unwrapped.peft_config:
            c_cfg = self._build_critic_peft_config(peft_config, critic_peft_config, unwrapped)
            unwrapped.add_adapter(self.critic_adapter_name, c_cfg)

        unwrapped.set_adapter(self.actor_adapter_name)
        actor_token = f".{self.actor_adapter_name}."
        critic_token = f".{self.critic_adapter_name}."
        self._actor_params = [p for n, p in unwrapped.named_parameters() if actor_token in n]
        self._critic_params = [p for n, p in unwrapped.named_parameters() if critic_token in n]
        self._tuner_layers = [
            m for m in unwrapped.modules() if hasattr(m, "lora_A") and hasattr(m, "_active_adapter")
        ]
        self._adapter_name_lists = {
            self.actor_adapter_name: [self.actor_adapter_name],
            self.critic_adapter_name: [self.critic_adapter_name],
        }
        self._ensure_adapter_grads_enabled()
        if bool(getattr(args, "use_liger_block_kernels", True)):
            apply_liger_block_kernels_to_model(unwrapped)
        if bool(getattr(args, "bf16", False)) and bool(getattr(args, "fast_lora_autocast", True)):
            enable_autocast_bf16_lora(unwrapped)
        self._has_lora_dropout = any(
            float(getattr(cfg, "lora_dropout", 0.0) or 0.0) > 0.0
            for cfg in unwrapped.peft_config.values()
        )

        # Keep ValueHead in fp32 outside self.model so AdamW updates never underflow in bf16
        # and TRL's vLLM sync never encounters value-head keys.
        hidden_size = int(unwrapped.get_base_model().config.hidden_size)
        critic_type = str(getattr(args, "critic_type", "scalar")).lower()
        if critic_type == "two_hot":
            init_std = 0.0 if args.value_head_init_std is None else float(args.value_head_init_std)
            head: ValueHead | DistributionalValueHead = DistributionalValueHead(
                hidden_size=hidden_size,
                num_bins=int(args.critic_num_bins),
                v_min=float(args.critic_v_min),
                v_max=float(args.critic_v_max),
                use_symlog=bool(args.critic_use_symlog),
                init_std=init_std,
            )
        elif critic_type == "scalar":
            init_std = 0.01 if args.value_head_init_std is None else float(args.value_head_init_std)
            head = ValueHead(hidden_size=hidden_size, init_std=init_std)
        else:
            raise ValueError(f"Unsupported critic_type {critic_type!r}; expected 'scalar' or 'two_hot'.")
        self.value_head = head.to(device=self.accelerator.device, dtype=torch.float32)

        # Guard modern TRL (0.25+/1.x) VLLMGeneration.sync_weights so ONLY actor LoRA merges.
        vllm_gen = getattr(self, "vllm_generation", None)
        if vllm_gen is not None and hasattr(vllm_gen, "sync_weights"):
            orig_sync = vllm_gen.sync_weights

            @functools.wraps(orig_sync)
            def _actor_guarded_sync(*s_args: Any, **s_kwargs: Any) -> Any:
                self.accelerator.unwrap_model(self.model).set_adapter(self.actor_adapter_name)
                return orig_sync(*s_args, **s_kwargs)

            vllm_gen.sync_weights = _actor_guarded_sync

    # ------------------------------------------------------------------
    # Setup & reward-capture helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_model_init_kwargs(args: Any) -> Optional[dict[str, Any]]:
        """Build model_init_kwargs with attn_implementation and matching bf16/fp16 load dtype."""
        return resolve_model_init_kwargs(
            getattr(args, "model_init_kwargs", None),
            attn_implementation=getattr(args, "attn_implementation", None),
            bf16=bool(getattr(args, "bf16", False)),
            fp16=bool(getattr(args, "fp16", False)),
        )

    def _build_critic_peft_config(
        self,
        actor_peft_config: Optional[LoraConfig],
        critic_peft_config: Optional[LoraConfig],
        unwrapped_model: PeftModel,
    ) -> LoraConfig:
        if critic_peft_config is not None:
            return copy.deepcopy(critic_peft_config)
        base_cfg = actor_peft_config or unwrapped_model.peft_config[self.actor_adapter_name]
        cfg = copy.deepcopy(base_cfg)
        if self.args.critic_lora_r is not None:
            cfg.r = self.args.critic_lora_r
        if self.args.critic_lora_alpha is not None:
            cfg.lora_alpha = self.args.critic_lora_alpha
        if self.args.critic_lora_dropout is not None:
            cfg.lora_dropout = self.args.critic_lora_dropout
        return cfg

    def _wrap_reward_funcs(self, reward_funcs: Any) -> list[Callable[..., Any]]:
        funcs = reward_funcs if isinstance(reward_funcs, list) else [reward_funcs]
        wrapped: list[Callable[..., Any]] = []
        for idx, fn in enumerate(funcs):
            if not callable(fn) or isinstance(fn, nn.Module):
                raise TypeError(
                    f"DualLoRAPPOTrainer expects Python callable verifier reward functions, got {type(fn)}."
                )

            @functools.wraps(fn)
            def _recorded_fn(*f_args: Any, _idx: int = idx, _orig: Callable[..., Any] = fn, **f_kwargs: Any) -> Any:
                scores = _orig(*f_args, **f_kwargs)
                self._captured_rewards[_idx] = list(scores)
                return scores

            wrapped.append(_recorded_fn)
        return wrapped

    def _collect_outcome_rewards(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if len(self._captured_rewards) != len(self.reward_funcs):
            raise RuntimeError(
                f"Expected {len(self.reward_funcs)} captured reward functions, got {len(self._captured_rewards)}."
            )

        weights = getattr(self, "reward_weights", None)
        weights_list = [1.0] * len(self.reward_funcs) if weights is None else [float(w) for w in weights]

        total = torch.zeros(batch_size, dtype=torch.float32, device=device)
        for idx, weight in enumerate(weights_list):
            scores = self._captured_rewards[idx]
            vals = torch.tensor(
                [0.0 if s is None else float(s) for s in scores],
                dtype=torch.float32,
                device=device,
            )
            if vals.shape[0] != batch_size:
                raise RuntimeError(f"Reward length {vals.shape[0]} != local batch size {batch_size}.")
            total = total + weight * vals
        self._captured_rewards.clear()
        return total

    def _ensure_adapter_grads_enabled(self) -> None:
        """Keep requires_grad=True on both adapters so _fast_set_adapter never drops critic grads."""
        for p in self._actor_params:
            if not p.requires_grad:
                p.requires_grad_(True)
        for p in self._critic_params:
            if not p.requires_grad:
                p.requires_grad_(True)

    def _fast_set_adapter(self, unwrapped: Any, adapter_name: str) -> None:
        """Switch active LoRA adapter in ~0.1 ms without PEFT's full-model module walk.

        PEFT's `set_adapter()` walks all modules and toggles `requires_grad` on every call
        (~6.5 ms/call -> 4-8 s/cycle at mbs=4). Updating `_active_adapter` directly on the
        cached tuner layers is bit-exact because inactive adapters are never executed in forward.
        """
        tuner_layers = getattr(self, "_tuner_layers", None)
        name_lists = getattr(self, "_adapter_name_lists", None)
        if tuner_layers and name_lists and adapter_name in name_lists:
            target = name_lists[adapter_name]
            for layer in tuner_layers:
                layer._active_adapter = target
            base_model = getattr(unwrapped, "base_model", None)
            if base_model is not None and hasattr(base_model, "_active_adapter"):
                base_model._active_adapter = adapter_name
            return
        unwrapped.set_adapter(adapter_name)

    @contextmanager
    def _use_critic_adapter(self, model: Any):
        """Activate critic adapter (or stacked `actor + critic` with stop-grad on actor LoRA)."""
        unwrapped = self.accelerator.unwrap_model(model)
        actor_dropout_states: list[tuple[nn.Module, bool]] = []
        residual_mode = bool(getattr(self.args, "critic_residual_on_actor", False))
        try:
            if residual_mode:
                tuner_layers = getattr(self, "_tuner_layers", None)
                if tuner_layers:
                    stacked = [self.actor_adapter_name, self.critic_adapter_name]
                    for layer in tuner_layers:
                        layer._active_adapter = stacked
                    base_model = getattr(unwrapped, "base_model", None)
                    if base_model is not None and hasattr(base_model, "_active_adapter"):
                        base_model._active_adapter = stacked
                else:
                    # PeftModel.set_adapter only accepts a single str; BaseTuner.set_adapter activates
                    # multiple LoRA adapters simultaneously so forward computes W_0 + dW_actor + dW_critic.
                    tuner = getattr(unwrapped, "base_model", unwrapped)
                    tuner.set_adapter([self.actor_adapter_name, self.critic_adapter_name])
                # Freeze actor LoRA params so Phase 2 critic backward never leaks into actor grads.
                for p in self._actor_params:
                    p.requires_grad_(False)
                # Keep frozen actor LoRA deterministic during Phase 2 if actor has lora_dropout > 0.
                if getattr(self, "_has_lora_dropout", False):
                    for mod in unwrapped.modules():
                        drop_dict = getattr(mod, "lora_dropout", None)
                        if isinstance(drop_dict, nn.ModuleDict) and self.actor_adapter_name in drop_dict:
                            drop_mod = drop_dict[self.actor_adapter_name]
                            if drop_mod.training:
                                actor_dropout_states.append((drop_mod, True))
                                drop_mod.eval()
            else:
                self._fast_set_adapter(unwrapped, self.critic_adapter_name)
            yield unwrapped
        finally:
            for drop_mod, was_training in actor_dropout_states:
                drop_mod.train(was_training)
            if residual_mode:
                for p in self._actor_params:
                    p.requires_grad_(True)
            self._fast_set_adapter(unwrapped, self.actor_adapter_name)

    @staticmethod
    def _concat_prompt_completion(
        inputs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        return input_ids, attention_mask, completion_mask, completion_ids.size(1)

    def _record_ppo_metric(self, mode: str, key: str, value: float | torch.Tensor) -> None:
        if not (hasattr(self, "_metrics") and mode in self._metrics):
            return
        if isinstance(value, torch.Tensor):
            if getattr(self.args, "defer_metric_syncs", True):
                self._pending_ppo_metrics.setdefault(mode, {}).setdefault(key, []).append(value.detach())
                return
            value = float(value.detach().item())
        self._metrics[mode][key].append(value)

    @contextmanager
    def _eval_if_dropout(self):
        """Temporarily switch model & ValueHead to eval() only when LoRA dropout is active."""
        was_model_training = self.model.training
        was_vhead_training = self.value_head.training
        toggled = bool(getattr(self, "_has_lora_dropout", False))
        if toggled:
            self.model.eval()
            self.value_head.eval()
        try:
            yield
        finally:
            if toggled:
                self.model.train(was_model_training)
                self.value_head.train(was_vhead_training)

    def _flush_pending_ppo_metrics(self, mode: Optional[str] = None) -> None:
        """Flush buffered GPU scalar metrics with a single batched D2H transfer per mode."""
        modes = [mode] if mode is not None else list(self._pending_ppo_metrics.keys())
        for m in modes:
            bucket = self._pending_ppo_metrics.get(m)
            if not bucket:
                continue
            entries = [(k, ts) for k, ts in bucket.items() if ts]
            if not entries:
                continue
            # Single stacked transfer across all keys on the same device.
            flat_tensors = [t.detach().float().reshape(()) for _, ts in entries for t in ts]
            if len({t.device for t in flat_tensors}) == 1:
                flat_vals = torch.stack(flat_tensors).tolist()
            else:
                flat_vals = [float(t.item()) for t in flat_tensors]
            offset = 0
            for key, ts in entries:
                n = len(ts)
                self._metrics[m][key].extend(float(v) for v in flat_vals[offset : offset + n])
                offset += n
                ts.clear()

    # ------------------------------------------------------------------
    # Optimizer: separate Actor / Critic / ValueHead param groups
    # ------------------------------------------------------------------

    def create_optimizer(self):
        """Select adapter parameters by name so PEFT's inactive-adapter toggle never drops critic."""
        if self.optimizer is not None:
            return self.optimizer
        self._critic_param_group_indices = None

        unwrapped = self.accelerator.unwrap_model(self.model)
        actor_token = f".{self.actor_adapter_name}."
        critic_token = f".{self.critic_adapter_name}."

        actor_params = self._actor_params or [p for n, p in unwrapped.named_parameters() if actor_token in n]
        critic_params = self._critic_params or [p for n, p in unwrapped.named_parameters() if critic_token in n]
        vhead_params = list(self.value_head.parameters())
        self._actor_params = actor_params
        self._critic_params = critic_params

        for p in actor_params + critic_params + vhead_params:
            p.requires_grad = True

        if not actor_params or not critic_params:
            raise RuntimeError(
                f"Expected both actor ({len(actor_params)}) and critic ({len(critic_params)}) LoRA params."
            )

        actor_opt_type = getattr(self.args, "optimizer_type", "adamw").lower()
        critic_opt_type = (getattr(self.args, "critic_optimizer_type", None) or actor_opt_type).lower()
        if actor_opt_type == "muon" or critic_opt_type == "muon":
            # Supports Muon+Muon, Muon actor + AdamW critic, or AdamW actor + Muon critic.
            param_groups = build_muon_param_groups(
                [
                    (actor_params, self.args.learning_rate, self.args.weight_decay, actor_opt_type == "muon"),
                    (critic_params, self.args.critic_learning_rate, self.args.weight_decay, critic_opt_type == "muon"),
                    (vhead_params, self.args.value_head_learning_rate, 0.0, False),
                ],
                muon_momentum=self.args.muon_momentum,
                muon_ns_steps=self.args.muon_ns_steps,
            )
            self.optimizer = MuonWithAuxAdam(
                param_groups,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
            )
            return self.optimizer

        param_groups = [
            {"params": actor_params, "lr": self.args.learning_rate, "weight_decay": self.args.weight_decay},
            {"params": critic_params, "lr": self.args.critic_learning_rate, "weight_decay": self.args.weight_decay},
            {"params": vhead_params, "lr": self.args.value_head_learning_rate, "weight_decay": 0.0},
        ]
        optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, self.model)
        optimizer_kwargs.pop("lr", None)
        self.optimizer = optimizer_cls(param_groups, **optimizer_kwargs)
        return self.optimizer

    # Legacy TRL (0.16-0.24) vLLM sync guard
    def _move_model_to_vllm(self) -> None:
        self.accelerator.unwrap_model(self.model).set_adapter(self.actor_adapter_name)
        if hasattr(super(), "_move_model_to_vllm"):
            super()._move_model_to_vllm()

    # ------------------------------------------------------------------
    # Forward helpers: Critic values (trunk-only, chunked) & Actor logps
    # ------------------------------------------------------------------

    def _run_chunked_scoring(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
        batch_size: Optional[int],
        sort_by_length: bool,
        chunk_fn: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
    ) -> torch.Tensor:
        """Run `chunk_fn(ids_c, mask_c, keep_c)` with optional chunking and length-sorted padding trimming."""
        n_rows, total_len = input_ids.shape
        bs = batch_size or n_rows
        if not sort_by_length or n_rows <= 1:
            if bs >= n_rows:
                return chunk_fn(input_ids, attention_mask, logits_to_keep)
            return torch.cat(
                [chunk_fn(input_ids[s : s + bs], attention_mask[s : s + bs], logits_to_keep) for s in range(0, n_rows, bs)],
                dim=0,
            )

        prompt_len = total_len - logits_to_keep
        out: Optional[torch.Tensor] = None
        for idx, p_start, c_max in self._build_scoring_chunks(
            attention_mask, logits_to_keep, bs, sort_by_length=True
        ):
            ids_c = input_ids[idx, p_start : prompt_len + c_max]
            mask_c = attention_mask[idx, p_start : prompt_len + c_max]
            res_c = chunk_fn(ids_c, mask_c, c_max)
            if out is None:
                out = torch.zeros(
                    (n_rows, logits_to_keep, *res_c.shape[2:]),
                    dtype=res_c.dtype,
                    device=res_c.device,
                )
            out[idx, :c_max] = res_c
        assert out is not None
        return out

    def _get_per_token_values(
        self,
        model: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
        batch_size: Optional[int] = None,
        sort_by_length: bool = False,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """Compute V(s_t) (or distributional bin logits when `return_logits=True`) via trunk."""
        unwrapped = self.accelerator.unwrap_model(model)
        base_lm = unwrapped.get_base_model()
        trunk = getattr(base_lm, "model", None) or getattr(base_lm, "transformer", None)

        def _run_chunk(ids_c: torch.Tensor, mask_c: torch.Tensor, keep_c: int) -> torch.Tensor:
            # Explicit autocast is required here because calling the unwrapped `trunk` directly
            # bypasses accelerate's wrapped `model.forward` autocast hook, and Transformers v5's
            # `compute_loss_context_manager()` is a nullcontext no-op.
            with self.accelerator.autocast():
                if trunk is not None:
                    hidden = trunk(input_ids=ids_c, attention_mask=mask_c, use_cache=False).last_hidden_state
                else:
                    hidden = model(
                        input_ids=ids_c, attention_mask=mask_c, output_hidden_states=True, use_cache=False
                    ).hidden_states[-1]
            # State s_t (position P - 1 + t) aligns with completion token c_t (position P + t).
            sliced = hidden[:, -(keep_c + 1) : -1, :]
            if return_logits:
                if not isinstance(self.value_head, DistributionalValueHead):
                    raise TypeError("return_logits=True requires DistributionalValueHead.")
                return self.value_head.forward_logits(sliced)
            return self.value_head(sliced)

        return self._run_chunked_scoring(
            input_ids, attention_mask, logits_to_keep, batch_size, sort_by_length, _run_chunk
        )

    def _resolve_trl_logps_fn(self) -> tuple[Optional[Callable[..., Any]], bool, bool]:
        cached = getattr(self, "_cached_trl_logps_spec", None)
        if cached is not None:
            return cached
        for attr in ("_get_per_token_logps_and_entropies", "_get_per_token_logps"):
            fn = getattr(self, attr, None)
            if fn is not None:
                params = inspect.signature(fn).parameters
                spec = (fn, "batch_size" in params, "compute_entropy" in params)
                self._cached_trl_logps_spec = spec
                return spec
        spec = (None, False, False)
        self._cached_trl_logps_spec = spec
        return spec

    def _compute_logps_compat(
        self,
        model: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
        batch_size: Optional[int] = None,
        sort_by_length: bool = False,
    ) -> torch.Tensor:
        """Compute temperature-scaled per-token logprobs across TRL 0.16 – 1.20+."""
        trl_fn, has_bs, has_ent = self._resolve_trl_logps_fn()
        temperature = float(getattr(self, "temperature", getattr(self.args, "temperature", 1.0)) or 1.0)

        def _call_chunk(ids_c: torch.Tensor, mask_c: torch.Tensor, keep_c: int, bs_c: Optional[int]) -> torch.Tensor:
            if trl_fn is not None:
                kwargs: dict[str, Any] = {}
                if has_bs:
                    kwargs["batch_size"] = bs_c
                if has_ent:
                    kwargs["compute_entropy"] = False
                out = trl_fn(model, ids_c, mask_c, keep_c, **kwargs)
                return out[0] if isinstance(out, tuple) else out

            with self.accelerator.autocast():
                logits = model(
                    input_ids=ids_c,
                    attention_mask=mask_c,
                    logits_to_keep=keep_c + 1,
                    use_cache=False,
                ).logits[:, :-1, :]
            logits = logits / temperature
            targets = ids_c[:, -keep_c:]
            return -F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                reduction="none",
            ).view_as(targets)

        if not sort_by_length and trl_fn is not None:
            return _call_chunk(input_ids, attention_mask, logits_to_keep, batch_size)
        return self._run_chunked_scoring(
            input_ids,
            attention_mask,
            logits_to_keep,
            batch_size,
            sort_by_length,
            lambda ids_c, mask_c, keep_c: _call_chunk(ids_c, mask_c, keep_c, None),
        )

    # ------------------------------------------------------------------
    # Rollout scoring + masked GAE (replaces GRPO group advantages)
    # ------------------------------------------------------------------

    def _generate_and_score_completions(self, inputs: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        unwrapped = self.accelerator.unwrap_model(self.model)
        unwrapped.set_adapter(self.actor_adapter_name)
        self._captured_rewards.clear()
        if self.model.training:
            self._step_normalizer_cache = {}
            self._stratified_buffer_id = None
            self._critic_updated_since_gae = False

        with self._rollout_scoring_context() as deferred_old_logps:
            outputs = super()._generate_and_score_completions(inputs)

        input_ids, attention_mask, completion_mask, comp_len = self._concat_prompt_completion(outputs)
        batch_size = completion_mask.size(0)
        device = completion_mask.device
        mode = "train" if self.model.training else "eval"
        default_bs = (
            self.args.per_device_train_batch_size
            if mode == "train"
            else self.args.per_device_eval_batch_size
        )
        chunk_bs = getattr(self.args, "scoring_batch_size", None) or default_bs
        sort_scoring = bool(getattr(self.args, "sort_scoring_by_length", True))

        outcome_rewards = self._collect_outcome_rewards(batch_size=batch_size, device=device)
        overlong_pen_coef = float(getattr(self.args, "overlong_penalty", 0.0) or 0.0)
        if overlong_pen_coef > 0.0:
            max_comp_len = int(getattr(self.args, "max_completion_length", comp_len) or comp_len)
            buf_len = int(getattr(self.args, "overlong_buffer_len", 0) or 0)
            overlong_pen = compute_overlong_penalty(
                completion_mask,
                max_completion_length=max_comp_len,
                buffer_len=buf_len,
                max_penalty=overlong_pen_coef,
            )
            outcome_rewards = outcome_rewards + overlong_pen
            self._record_ppo_metric(mode, "ppo/overlong_penalty_mean", overlong_pen.mean())
            if hasattr(self, "_metrics") and mode in self._metrics:
                rew_list = self._metrics[mode].get("reward")
                if rew_list:
                    rew_list[-1] = float(outcome_rewards.mean().item())
                std_list = self._metrics[mode].get("reward_std")
                if std_list:
                    num_gen = int(getattr(self, "num_generations", getattr(self.args, "num_generations", 1)) or 1)
                    if num_gen > 1 and outcome_rewards.numel() % num_gen == 0:
                        pen_std = outcome_rewards.view(-1, num_gen).std(dim=1).mean()
                    else:
                        pen_std = outcome_rewards.std(unbiased=False)
                    std_list[-1] = float(pen_std.item())
                self._metrics[mode]["rewards/overlong_penalty_reward/mean"].append(
                    float(overlong_pen.mean().item())
                )
                self._metrics[mode]["rewards/overlong_penalty_reward/std"].append(
                    float(overlong_pen.std(unbiased=False).item())
                )

        # Evaluate rollout targets in eval() mode when LoRA dropout is active so it does not corrupt V_old / GAE.
        with self._eval_if_dropout(), torch.no_grad():
            old_logps = outputs.get("old_per_token_logps")
            need_old_logps = (
                old_logps is None
                and mode == "train"
                and not deferred_old_logps
                and (
                    self.args.kl_in_reward
                    or self.num_iterations > 1
                    or self.args.steps_per_generation > self.args.gradient_accumulation_steps
                )
            )
            if need_old_logps:
                unwrapped.set_adapter(self.actor_adapter_name)
                old_logps = self._compute_logps_compat(
                    self.model,
                    input_ids,
                    attention_mask,
                    comp_len,
                    batch_size=chunk_bs,
                    sort_by_length=sort_scoring,
                )
                outputs["old_per_token_logps"] = old_logps

            ref_logps = outputs.get("ref_per_token_logps")

            with self._use_critic_adapter(self.model):
                old_values = self._get_per_token_values(
                    self.model,
                    input_ids,
                    attention_mask,
                    comp_len,
                    batch_size=chunk_bs,
                    sort_by_length=sort_scoring,
                )

            kl_reward_coef = self.args.beta if self.args.kl_in_reward else 0.0
            token_rewards = build_token_rewards(
                outcome_rewards=outcome_rewards,
                completion_mask=completion_mask,
                old_per_token_logps=old_logps,
                ref_per_token_logps=ref_logps,
                kl_coef=kl_reward_coef,
            )
            advantages, returns = compute_gae(
                token_rewards=token_rewards,
                values=old_values,
                completion_mask=completion_mask,
                gamma=self.args.gamma,
                gae_lambda=self.args.gae_lambda,
                method=getattr(self.args, "gae_method", "scan"),
            )

            raw_adv = advantages
            if self.args.whiten_advantages:
                advantages = masked_whiten(advantages, completion_mask)

            outputs["advantages"] = advantages
            outputs["returns"] = returns
            outputs["old_values"] = old_values
            if getattr(self.args, "critic_updates_before_actor", 0) > 0:
                outputs["token_rewards"] = token_rewards

            # Rollout PPO diagnostics (single deferred flush instead of per-metric CUDA syncs)
            mask_f = completion_mask.float()
            denom = mask_f.sum().clamp_min(1.0)
            self._record_ppo_metric(mode, "ppo/raw_reward_mean", outcome_rewards.mean())
            self._record_ppo_metric(mode, "ppo/value_mean", (old_values * mask_f).sum() / denom)
            self._record_ppo_metric(mode, "ppo/return_mean", (returns * mask_f).sum() / denom)
            self._record_ppo_metric(mode, "ppo/adv_raw_mean", (raw_adv * mask_f).sum() / denom)
            if self.args.kl_in_reward and ref_logps is not None and old_logps is not None:
                kl_tok = (old_logps.float() - ref_logps.float()) * mask_f
                self._record_ppo_metric(mode, "ppo/kl_ref", kl_tok.sum() / denom)
                self._record_ppo_metric(mode, "seq_kl", kl_tok.sum(dim=-1).mean())
            self._flush_pending_ppo_metrics(mode)

            # Clean up NaN reward_std logged by GRPOTrainer when num_generations == 1
            if self.args.num_generations == 1 and hasattr(self, "_metrics") and mode in self._metrics:
                stds = self._metrics[mode].get("reward_std")
                if stds and math.isnan(stds[-1]):
                    stds[-1] = float(outcome_rewards.std(unbiased=False).item())

        # TRL's vLLM sync and disable_adapter() may call PEFT set_adapter(actor) which turns off
        # critic requires_grad; re-enable once here so _fast_set_adapter stays fast during updates.
        self._ensure_adapter_grads_enabled()
        return outputs

    # ------------------------------------------------------------------
    # Actor & Critic loss calculations (padding-trim safe for TRL 1.20+)
    # ------------------------------------------------------------------

    def _get_step_token_normalizer(
        self,
        cur_step: int,
        grad_accum: int,
        slice_offset: int = 0,
        slice_len: Optional[int] = None,
        step_start: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Return mean valid completion tokens per micro-batch for the step (or a critic minibatch slice).

        Dividing each micro-batch's summed token loss by `(total_slice_tokens / slice_len)` makes
        the gradient accumulated across `slice_len` micro-batches equal the exact global token
        average across all completions in that slice (DAPO-style), removing length-sorting bias.
        """
        if not getattr(self.args, "global_token_normalization", True):
            return None
        buffered = getattr(self, "_buffered_inputs", None)
        if not buffered:
            return None

        n_buf = len(buffered)
        if step_start is None:
            accel_ga = max(int(self.accelerator.gradient_accumulation_steps), 1)
            step_start = (cur_step // accel_ga) * accel_ga
        count = grad_accum if slice_len is None else slice_len
        start_idx = (step_start + slice_offset) % n_buf
        cache_key = (id(buffered), start_idx, count)
        cache = getattr(self, "_step_normalizer_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._step_normalizer_cache = cache
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        total_tokens = torch.stack(
            [buffered[(start_idx + k) % n_buf]["completion_mask"].float().sum() for k in range(count)]
        ).sum()
        normalizer = (total_tokens / float(count)).clamp_min(1.0)
        cache[cache_key] = normalizer
        return normalizer

    def _stratify_buffered_inputs(self, num_minibatches: int, accel_ga: int) -> None:
        """Serpentine-interleave each `accel_ga` chunk in `_buffered_inputs` across `num_minibatches`.

        TRL 1.20 sorts buffered micro-batches by completion length. Reordering each chunk via
        serpentine assignment (reversing direction on odd rows) preserves tight within-microbatch
        padding while giving every critic minibatch an identical mean length rank.
        """
        if num_minibatches <= 1:
            return
        buffered = getattr(self, "_buffered_inputs", None)
        if not buffered or id(buffered) == getattr(self, "_stratified_buffer_id", None):
            return
        n_buf = len(buffered)
        chunk_size = max(accel_ga, 1)
        for chunk_start in range(0, n_buf, chunk_size):
            chunk = buffered[chunk_start : chunk_start + chunk_size]
            if len(chunk) >= num_minibatches and len(chunk) % num_minibatches == 0:
                n_rows = len(chunk) // num_minibatches
                buckets: list[list[Any]] = [[] for _ in range(num_minibatches)]
                for r in range(n_rows):
                    row = chunk[r * num_minibatches : (r + 1) * num_minibatches]
                    order = range(num_minibatches) if (r % 2 == 0) else range(num_minibatches - 1, -1, -1)
                    for mb_i, item in zip(order, row):
                        buckets[mb_i].append(item)
                buffered[chunk_start : chunk_start + chunk_size] = [item for b in buckets for item in b]
        self._stratified_buffer_id = id(buffered)
        self._step_normalizer_cache = {}

    def _resolve_critic_param_group_indices(self, raw_opt: Any) -> list[int]:
        """Identify optimizer param_group indices belonging exclusively to critic LoRA + ValueHead."""
        cached = getattr(self, "_critic_param_group_indices", None)
        if cached is not None and cached[0] == id(raw_opt):
            return cached[1]
        critic_ids = {id(p) for p in self._critic_params} | {id(p) for p in self.value_head.parameters()}
        indices: list[int] = []
        for idx, group in enumerate(raw_opt.param_groups):
            group_ids = {id(p) for p in group["params"]}
            if not group_ids:
                continue
            overlap = group_ids & critic_ids
            if overlap:
                if overlap != group_ids:
                    raise RuntimeError(
                        f"Optimizer param group {idx} mixes actor and critic parameters; "
                        "cannot perform critic-only minibatch step."
                    )
                indices.append(idx)
        if not indices:
            raise RuntimeError("No critic param groups found in optimizer for critic minibatch step.")
        self._critic_param_group_indices = (id(raw_opt), indices)
        return indices

    def _step_critic_minibatch(self) -> None:
        """Clip, step, and zero ONLY critic (LoRA + ValueHead) parameters at a minibatch boundary."""
        if getattr(self.accelerator, "scaler", None) is not None or getattr(self.optimizer, "scaler", None) is not None:
            raise RuntimeError("critic_num_minibatches > 1 is incompatible with GradScaler.")

        critic_all = self._critic_params + list(self.value_head.parameters())
        max_norm = self.args.max_grad_norm
        if max_norm is not None and float(max_norm) > 0.0:
            critic_norm = torch.nn.utils.clip_grad_norm_(critic_all, float(max_norm))
            if critic_norm is not None:
                self._record_ppo_metric("train", "ppo/critic_grad_norm", critic_norm)

        raw_opt = getattr(self.optimizer, "optimizer", self.optimizer)
        critic_index_set = set(self._resolve_critic_param_group_indices(raw_opt))
        orig_groups = raw_opt.param_groups
        # Preserve param_groups length and positional indices (safe for bitsandbytes / step hooks).
        masked_groups = [
            g if i in critic_index_set else {**g, "params": []}
            for i, g in enumerate(orig_groups)
        ]
        try:
            raw_opt.param_groups = masked_groups
            raw_opt.step()
        finally:
            raw_opt.param_groups = orig_groups

        for p in critic_all:
            p.grad = None

    def _compute_actor_loss(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor],
        token_normalizer: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input_ids, attention_mask, completion_mask, logits_to_keep = self._concat_prompt_completion(inputs)
        per_token_logps = self._compute_logps_compat(model, input_ids, attention_mask, logits_to_keep)

        old_logps = inputs.get("old_per_token_logps")
        if old_logps is None:
            old_logps = per_token_logps.detach()
            if model.training and self._can_defer_old_logps() and getattr(self, "num_iterations", 1) > 1:
                inputs["old_per_token_logps"] = old_logps
        else:
            old_logps = old_logps[:, :logits_to_keep]

        beta_in_loss = 0.0 if self.args.kl_in_reward else float(self.args.beta)
        ref_logps = inputs.get("ref_per_token_logps")
        if beta_in_loss > 0.0 and ref_logps is not None:
            ref_logps = ref_logps[:, :logits_to_keep]
        else:
            ref_logps = None

        eps_low = float(getattr(self.args, "epsilon", 0.2))
        eps_high = getattr(self.args, "epsilon_high", None)
        eps_high = eps_low if eps_high is None else float(eps_high)

        # Slice advantages to logits_to_keep because TRL 1.20+ trims trailing completion padding
        # per micro-batch only on built-in TRL keys.
        advantages = inputs["advantages"][:, :logits_to_keep]

        sync_metrics = not bool(getattr(self.args, "defer_metric_syncs", True))
        loss, stats = compute_ppo_policy_loss(
            per_token_logps=per_token_logps,
            old_per_token_logps=old_logps,
            advantages=advantages,
            completion_mask=completion_mask,
            epsilon_low=eps_low,
            epsilon_high=eps_high,
            ref_per_token_logps=ref_logps,
            beta=beta_in_loss,
            sync_metrics=sync_metrics,
            normalizer=token_normalizer,
        )

        mode = "train" if model.training else "eval"
        self._record_ppo_metric(mode, "ppo/policy_loss", loss.detach())
        self._record_ppo_metric(mode, "ppo/clip_frac", stats["clip_frac"])
        self._record_ppo_metric(mode, "ppo/approx_kl", stats["approx_kl"])
        if beta_in_loss > 0.0:
            self._record_ppo_metric(mode, "ppo/kl_ref", stats["kl_ref"])
            self._record_ppo_metric(mode, "seq_kl", stats["kl_ref_seq"])
        return loss

    def _compute_critic_loss(
        self,
        model: Any,
        inputs: dict[str, torch.Tensor],
        token_normalizer: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input_ids, attention_mask, completion_mask, logits_to_keep = self._concat_prompt_completion(inputs)
        returns = inputs["returns"][:, :logits_to_keep]
        sync_metrics = not bool(getattr(self.args, "defer_metric_syncs", True))

        if isinstance(self.value_head, DistributionalValueHead):
            logits = self._get_per_token_values(
                model, input_ids, attention_mask, logits_to_keep, return_logits=True
            )
            vf_loss, values, stats = compute_two_hot_value_loss(
                logits=logits,
                support=self.value_head.support,
                returns=returns,
                completion_mask=completion_mask,
                sync_metrics=sync_metrics,
                normalizer=token_normalizer,
            )
        else:
            values = self._get_per_token_values(model, input_ids, attention_mask, logits_to_keep)
            vf_loss, stats = compute_ppo_value_loss(
                values=values,
                old_values=inputs["old_values"][:, :logits_to_keep],
                returns=returns,
                completion_mask=completion_mask,
                cliprange_value=self.args.cliprange_value,
                sync_metrics=sync_metrics,
                normalizer=token_normalizer,
            )

        mode = "train" if model.training else "eval"
        if mode == "train":
            with torch.no_grad():
                m_f = completion_mask.float()
                m_bool = m_f > 0
                r_f = torch.where(m_bool, returns.detach().float(), 0.0)
                e_f = torch.where(m_bool, r_f - values.detach().float(), 0.0)
                batch_moments = [
                    m_f.sum(),
                    r_f.sum(),
                    (r_f * r_f).sum(),
                    e_f.sum(),
                    (e_f * e_f).sum(),
                ]
                prev = getattr(self, "_critic_ev_moments", None)
                self._critic_ev_moments = (
                    batch_moments if prev is None else [p + b for p, b in zip(prev, batch_moments)]
                )
        self._record_ppo_metric(mode, "ppo/value_loss", vf_loss.detach())
        for stat_key, stat_val in stats.items():
            self._record_ppo_metric(mode, f"ppo/{stat_key}", stat_val)
        return self.args.vf_coef * vf_loss

    def _is_in_critic_warmup(self) -> bool:
        """Gate actor updates until critic finishes warmup (and optional EV threshold)."""
        if self._critic_warmup_done:
            return False
        step = int(self.state.global_step)
        if step < self.args.critic_warmup_steps:
            return True
        min_ev = getattr(self.args, "critic_warmup_min_ev", None)
        max_steps = max(int(getattr(self.args, "critic_warmup_max_steps", self.args.critic_warmup_steps)), self.args.critic_warmup_steps)
        if min_ev is not None and step < max_steps and not (self._last_critic_ev >= float(min_ev)):
            return True
        self._critic_warmup_done = True
        return False

    def _clip_grad_norm(self, model: torch.nn.Module):
        """Clip actor LoRA and critic (LoRA + ValueHead) gradients independently.

        Prevents large early critic value-loss gradients from squashing actor policy updates.
        """
        max_norm = float(self.args.max_grad_norm)
        actor_params = self._actor_params or [p for p in model.parameters() if p.grad is not None]
        critic_all = self._critic_params + list(self.value_head.parameters())

        # Clip actor via accelerator first (handles GradScaler unscaling once if fp16=True).
        actor_norm = self.accelerator.clip_grad_norm_(actor_params, max_norm)
        critic_norm = torch.nn.utils.clip_grad_norm_(critic_all, max_norm)

        ran_actor = getattr(self, "_step_ran_actor", not self._is_in_critic_warmup())
        ran_critic = getattr(self, "_step_ran_critic", True)
        if ran_actor and actor_norm is not None:
            self._record_ppo_metric("train", "ppo/actor_grad_norm", actor_norm)
        if ran_critic and critic_norm is not None:
            self._record_ppo_metric("train", "ppo/critic_grad_norm", critic_norm)
        self._flush_pending_ppo_metrics("train")
        return actor_norm if (ran_actor and actor_norm is not None) else critic_norm

    def _recompute_buffered_gae(self) -> None:
        """Re-evaluate values and GAE across all buffered micro-batches using the updated critic.

        Computes global (full rollout batch) advantage whitening and explained variance across all
        buffered micro-batches so TRL's length-sorted micro-batching never biases whitening or EV.
        """
        buffered = getattr(self, "_buffered_inputs", None)
        if not buffered:
            return

        chunk_bs = getattr(self.args, "scoring_batch_size", None) or getattr(
            self.args, "per_device_train_batch_size", None
        )
        sort_scoring = bool(getattr(self.args, "sort_scoring_by_length", True))

        items: list[tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        with self._eval_if_dropout(), torch.no_grad(), self._use_critic_adapter(self.model):
            for mb in buffered:
                input_ids, attention_mask, completion_mask, comp_len = self._concat_prompt_completion(mb)
                new_values = self._get_per_token_values(
                    self.model,
                    input_ids,
                    attention_mask,
                    comp_len,
                    batch_size=chunk_bs,
                    sort_by_length=sort_scoring,
                )
                tok_rewards = mb["token_rewards"][:, :comp_len]
                adv, ret = compute_gae(
                    token_rewards=tok_rewards,
                    values=new_values,
                    completion_mask=completion_mask,
                    gamma=self.args.gamma,
                    gae_lambda=self.args.gae_lambda,
                    method=getattr(self.args, "gae_method", "scan"),
                )
                items.append((mb, adv, ret, new_values, completion_mask.float()))

            total_tokens = torch.stack([m.sum() for _, _, _, _, m in items]).sum().clamp_min(1.0)
            if self.args.whiten_advantages:
                adv_mean = torch.stack([(a * m).sum() for _, a, _, _, m in items]).sum() / total_tokens
                adv_var = torch.stack([(((a - adv_mean) ** 2) * m).sum() for _, a, _, _, m in items]).sum() / total_tokens
                adv_std = (adv_var + 1e-8).sqrt()
                for mb, a, ret, new_vals, m in items:
                    mb["advantages"] = ((a - adv_mean) / adv_std) * m
                    mb["returns"] = ret
                    mb["old_values"] = new_vals
            else:
                for mb, a, ret, new_vals, m in items:
                    mb["advantages"] = a * m
                    mb["returns"] = ret
                    mb["old_values"] = new_vals

            # True full-batch explained variance across all buffered rollouts (unbiased by length-sorting).
            ret_mean = torch.stack([(r * m).sum() for _, _, r, _, m in items]).sum() / total_tokens
            var_ret = torch.stack([(((r - ret_mean) ** 2) * m).sum() for _, _, r, _, m in items]).sum() / total_tokens
            err_mean = torch.stack([((r - v) * m).sum() for _, _, r, v, m in items]).sum() / total_tokens
            var_err = (
                torch.stack([(((r - v - err_mean) ** 2) * m).sum() for _, _, r, v, m in items]).sum() / total_tokens
            )
            global_ev = (1.0 - var_err / (var_ret + 1e-8)).clamp(-1.0, 1.0)
            val_mean = torch.stack([(v * m).sum() for _, _, _, v, m in items]).sum() / total_tokens

            self._last_critic_ev = float(global_ev.item())
            self._critic_updated_since_gae = False
            self._record_ppo_metric("train", "ppo/post_critic_ev", global_ev)
            self._record_ppo_metric("train", "ppo/post_critic_value_mean", val_mean)
            self._flush_pending_ppo_metrics("train")

    # ------------------------------------------------------------------
    # Two-phase training_step (gradient-checkpointing safe & low peak VRAM)
    # ------------------------------------------------------------------

    def training_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        num_items_in_batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run actor and/or critic fwd+bwd (joint two-phase or critic-first sequential schedule)."""
        time_before = time.perf_counter()
        # HF Trainer calls model.zero_grad() after outer steps, which misses external self.value_head.
        if getattr(self, "_needs_vhead_zero_grad", False):
            self.value_head.zero_grad(set_to_none=True)
            self._needs_vhead_zero_grad = False
        model.train()
        self.value_head.train()
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            self.optimizer.train()

        # TRL >= 0.20 restores `self._step = global_step * gradient_accumulation_steps` inside
        # `_prepare_inputs()` on the first microstep after resuming (`_buffered_inputs is None`).
        # Pre-sync `_step` before reading `step_before` so we never mistake that resume restore
        # for a legacy TRL (< 0.20) in-`_prepare_inputs` increment and skip `self._step += 1`.
        if (
            hasattr(self, "_step")
            and getattr(self, "_buffered_inputs", None) is None
            and not bool(getattr(self.args, "ignore_data_skip", False))
            and int(getattr(getattr(self, "state", None), "global_step", 0) or 0) > 0
        ):
            self._step = int(self.state.global_step) * max(
                int(getattr(self.args, "gradient_accumulation_steps", 1) or 1), 1
            )

        step_before = getattr(self, "_step", None)
        inputs = self._prepare_inputs(inputs)
        step_now = getattr(self, "_step", None)
        prepared_incremented_step = step_before is not None and step_now == step_before + 1
        cur_step = (step_before or 0) if prepared_incremented_step else (step_now or 0)
        unwrapped = self.accelerator.unwrap_model(model)

        grad_accum = max(
            int(getattr(self, "current_gradient_accumulation_steps", self.args.gradient_accumulation_steps)),
            1,
        )
        # Accelerate.backward() already divides by accelerator.gradient_accumulation_steps!
        # Only compensate if the final partial accumulation cycle has a smaller grad_accum.
        accel_ga = max(int(self.accelerator.gradient_accumulation_steps), 1)
        loss_scale = accel_ga / grad_accum

        critic_num_mbs = int(getattr(self.args, "critic_num_minibatches", 1) or 1)
        if critic_num_mbs > 1:
            buffered = getattr(self, "_buffered_inputs", None)
            if buffered:
                was_unstratified = id(buffered) != getattr(self, "_stratified_buffer_id", None)
                self._stratify_buffered_inputs(critic_num_mbs, accel_ga)
                if was_unstratified:
                    inputs = buffered[cur_step % len(buffered)]

        critic_first_n = int(getattr(self.args, "critic_updates_before_actor", 0) or 0)
        if critic_first_n > 0:
            steps_per_gen = max(
                int(getattr(self.args, "steps_per_generation", self.args.gradient_accumulation_steps)),
                1,
            )
            num_iters = max(int(getattr(self, "num_iterations", self.args.num_iterations)), 1)
            pos_in_cycle = cur_step % (steps_per_gen * num_iters)
            iter_idx = pos_in_cycle // steps_per_gen
            micro_idx = pos_in_cycle % steps_per_gen

            if (
                micro_idx == 0
                and getattr(self.args, "recompute_gae_after_critic", True)
                and (
                    iter_idx == critic_first_n
                    or (iter_idx > critic_first_n and getattr(self, "_critic_updated_since_gae", False))
                )
            ):
                self._recompute_buffered_gae()
                if getattr(self, "_buffered_inputs", None):
                    inputs = self._buffered_inputs[micro_idx]

            in_critic_warmup = self._is_in_critic_warmup()
            if iter_idx < critic_first_n or in_critic_warmup:
                run_actor, run_critic = False, True
            else:
                run_actor, run_critic = True, False
        else:
            in_critic_warmup = self._is_in_critic_warmup()
            run_actor, run_critic = (not in_critic_warmup), True

        self._step_ran_actor = run_actor
        self._step_ran_critic = run_critic

        micro_in_step = int(getattr(self, "_micro_in_step", 0))
        step_start = cur_step - micro_in_step

        token_normalizer = (
            self._get_step_token_normalizer(cur_step, grad_accum, step_start=step_start)
            if run_actor
            else None
        )

        # Resolve critic minibatch partitioning (falls back to 1 on partial tail steps).
        eff_critic_mbs = (
            critic_num_mbs
            if (run_critic and critic_num_mbs > 1 and grad_accum == accel_ga and grad_accum % critic_num_mbs == 0)
            else 1
        )
        if run_critic and eff_critic_mbs > 1:
            critic_mb_len = grad_accum // eff_critic_mbs
            critic_mb_idx = micro_in_step // critic_mb_len
            critic_mb_offset = critic_mb_idx * critic_mb_len
            critic_token_normalizer = self._get_step_token_normalizer(
                cur_step,
                grad_accum,
                slice_offset=critic_mb_offset,
                slice_len=critic_mb_len,
                step_start=step_start,
            )
            critic_loss_scale = accel_ga / critic_mb_len
            is_intermediate_critic_end = (
                (micro_in_step + 1) % critic_mb_len == 0
                and (micro_in_step + 1) < grad_accum
                and not self.accelerator.sync_gradients
            )
        elif run_critic:
            critic_token_normalizer = (
                token_normalizer
                if token_normalizer is not None
                else self._get_step_token_normalizer(cur_step, grad_accum, step_start=step_start)
            )
            critic_loss_scale = loss_scale
            is_intermediate_critic_end = False
        else:
            critic_token_normalizer = None
            critic_loss_scale = loss_scale
            is_intermediate_critic_end = False

        total_loss_detached = torch.zeros((), device=self.accelerator.device, dtype=torch.float32)
        self._record_ppo_metric("train", "ppo/in_critic_warmup", 1.0 if in_critic_warmup else 0.0)

        # Phase 1: Actor forward + backward (frees actor activations before Phase 2)
        if run_actor:
            self._fast_set_adapter(unwrapped, self.actor_adapter_name)
            with self.compute_loss_context_manager():
                actor_loss = self._compute_actor_loss(model, inputs, token_normalizer=token_normalizer)
            self.accelerator.backward(actor_loss * loss_scale)
            total_loss_detached = total_loss_detached + actor_loss.detach().float()

        # Phase 2: Critic forward + backward (_use_critic_adapter restores actor adapter on exit)
        if run_critic:
            with self._use_critic_adapter(model):
                with self.compute_loss_context_manager():
                    critic_loss = self._compute_critic_loss(
                        model, inputs, token_normalizer=critic_token_normalizer
                    )
                self.accelerator.backward(critic_loss * critic_loss_scale)
                total_loss_detached = total_loss_detached + critic_loss.detach().float()
            if is_intermediate_critic_end:
                self._step_critic_minibatch()

        if self.accelerator.sync_gradients:
            self._micro_in_step = 0
            self._needs_vhead_zero_grad = True
            if run_critic:
                self._critic_updated_since_gae = True
            moments = getattr(self, "_critic_ev_moments", None)
            self._critic_ev_moments = None
            # Compute exact full-step critic explained variance (unbiased by TRL length-sorting).
            if run_critic and moments is not None and not (
                critic_first_n > 0 and getattr(self.args, "recompute_gae_after_critic", True)
            ):
                n_tok, sum_r, sum_r2, sum_e, sum_e2 = moments
                n_safe = n_tok.clamp_min(1.0)
                var_r = (sum_r2 / n_safe - (sum_r / n_safe).pow(2)).clamp_min(0.0)
                var_e = (sum_e2 / n_safe - (sum_e / n_safe).pow(2)).clamp_min(0.0)
                global_ev = (1.0 - var_e / (var_r + 1e-8)).clamp(-1.0, 1.0)
                self._last_critic_ev = float(global_ev.item())
                self._record_ppo_metric("train", "ppo/global_explained_variance", global_ev)
            self._flush_pending_ppo_metrics("train")
        else:
            self._micro_in_step = micro_in_step + 1

        # Match GRPOTrainer.training_step: increment self._step on TRL >= 0.20 (where
        # _prepare_inputs no longer increments it) so rollout buffering & num_iterations work.
        if step_now is not None and not prepared_incremented_step:
            self._step += 1
        if hasattr(self, "_current_train_step_time"):
            self._current_train_step_time += time.perf_counter() - time_before
            if self.accelerator.sync_gradients:
                self._record_ppo_metric("train", "step_time", self._current_train_step_time)
                self._current_train_step_time = 0.0

        return total_loss_detached / grad_accum

    def _compute_loss(self, model: Any, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Eval-safe combined loss path (used by prediction_step)."""
        self.value_head.train(model.training)
        unwrapped = self.accelerator.unwrap_model(model)
        unwrapped.set_adapter(self.actor_adapter_name)
        actor_loss = self._compute_actor_loss(model, inputs)
        with self._use_critic_adapter(model):
            critic_loss = self._compute_critic_loss(model, inputs)
        self._flush_pending_ppo_metrics("train" if model.training else "eval")
        return actor_loss + critic_loss

    # ------------------------------------------------------------------
    # Checkpointing: save & resume both LoRA adapters + ValueHead
    # ------------------------------------------------------------------

    def _save(self, output_dir: Optional[str] = None, state_dict: Any = None) -> None:
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        unwrapped = self.accelerator.unwrap_model(self.model)
        unwrapped.set_adapter(self.actor_adapter_name)
        super()._save(output_dir=output_dir, state_dict=state_dict)
        if output_dir is not None and self.is_world_process_zero():
            self.value_head.save_pretrained(output_dir)

    def _load_from_checkpoint(self, resume_from_checkpoint: str, model: Any = None) -> None:
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        ckpt = Path(resume_from_checkpoint)
        critic_dir = ckpt / self.critic_adapter_name
        if critic_dir.exists():
            unwrapped = self.accelerator.unwrap_model(model or self.model)
            critic_weights = load_peft_weights(str(critic_dir))
            set_peft_model_state_dict(unwrapped, critic_weights, adapter_name=self.critic_adapter_name)
            unwrapped.set_adapter(self.actor_adapter_name)
        vhead_path = ckpt / "value_head.pt"
        if vhead_path.exists():
            loaded_head = load_value_head(ckpt, map_location=self.accelerator.device)
            if type(loaded_head) is not type(self.value_head):
                raise RuntimeError(
                    f"Checkpoint value_head type ({type(loaded_head).__name__}) does not match "
                    f"configured trainer value_head ({type(self.value_head).__name__})."
                )
            if loaded_head._checkpoint_config() != self.value_head._checkpoint_config():
                raise RuntimeError(
                    f"Checkpoint value_head config ({loaded_head._checkpoint_config()}) does not match "
                    f"configured trainer value_head ({self.value_head._checkpoint_config()})."
                )
            self.value_head.load_state_dict(loaded_head.state_dict())
        elif critic_dir.exists():
            raise FileNotFoundError(
                f"Checkpoint {ckpt} contains critic adapter {critic_dir} but is missing {vhead_path}."
            )
