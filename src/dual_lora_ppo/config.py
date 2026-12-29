"""Configuration dataclass extending TRL's GRPOConfig for Dual-LoRA PPO."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Optional

from trl import GRPOConfig


def resolve_model_init_kwargs(
    model_init_kwargs: Optional[dict[str, Any]] = None,
    *,
    attn_implementation: Optional[str] = None,
    bf16: bool = False,
    fp16: bool = False,
    override_attn: bool = False,
) -> Optional[dict[str, Any]]:
    """Build `model_init_kwargs` with attention backend and bf16/fp16 load dtype.

    TRL's `create_model_from_path` defaults to float32 unless `dtype` (or legacy `torch_dtype`)
    is set explicitly. Preserves explicit user dtype overrides.
    """
    init_kwargs = dict(model_init_kwargs or {})
    if attn_implementation is not None:
        if override_attn:
            init_kwargs["attn_implementation"] = attn_implementation
        else:
            init_kwargs.setdefault("attn_implementation", attn_implementation)
    if "dtype" not in init_kwargs and "torch_dtype" not in init_kwargs:
        if bf16:
            init_kwargs["dtype"] = "bfloat16"
        elif fp16:
            init_kwargs["dtype"] = "float16"
    return init_kwargs or None


@dataclass
class DualLoRAPPOConfig(GRPOConfig):
    """Training arguments for Dual-LoRA PPO extending TRL's GRPOConfig."""

    # --- GAE & PPO Value Loss ---
    gamma: float = field(default=1.0, metadata={"help": "GAE discount factor."})
    gae_lambda: float = field(
        default=1.0,
        metadata={"help": "GAE lambda (1.0 preserves full-horizon terminal reward across long <think> chains)."},
    )
    vf_coef: float = field(default=0.5, metadata={"help": "Critic value loss weight."})
    cliprange_value: float = field(default=0.2, metadata={"help": "PPO clipped value range epsilon_v."})
    whiten_advantages: bool = field(
        default=True,
        metadata={"help": "Normalize token-level advantages across valid tokens in each rollout batch."},
    )
    global_token_normalization: bool = field(
        default=True,
        metadata={
            "help": (
                "Normalize actor and critic losses by the mean valid completion tokens per micro-batch "
                "across the full optimizer step (DAPO-style global token mean) instead of local micro-batch "
                "token count. Eliminates length-sorting bias where long micro-batches receive weaker gradients."
            )
        },
    )
    kl_in_reward: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, subtract beta * (logpi_old - logpi_ref) inside GAE rewards. "
                "If False (default), apply Schulman k3 KL directly in actor loss (matching GRPOTrainer)."
            )
        },
    )
    overlong_buffer_len: int = field(
        default=0,
        metadata={
            "help": (
                "DAPO soft overlong penalty tail buffer in tokens before max_completion_length "
                "(e.g. 256 ramps penalty linearly over [max_len - 256, max_len]). 0 = hard cap only."
            )
        },
    )
    overlong_penalty: float = field(
        default=0.0,
        metadata={
            "help": (
                "Maximum negative reward penalty applied at max_completion_length for DAPO soft overlong "
                "length control (e.g. 0.5 subtracts up to 0.5 from outcome_rewards). 0.0 disables."
            )
        },
    )

    # --- Dual-LoRA Critic Optimization ---
    optimizer_type: str = field(
        default="adamw",
        metadata={"help": "Actor optimizer backend: 'adamw' (HF default) or 'muon' (MuonWithAuxAdam)."},
    )
    critic_optimizer_type: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Optional critic LoRA optimizer override ('adamw' or 'muon'; defaults to optimizer_type). "
                "Setting optimizer_type='muon' + critic_optimizer_type='adamw' uses Muon for actor and AdamW for critic."
            )
        },
    )
    muon_momentum: float = field(default=0.95, metadata={"help": "Nesterov momentum for Muon."})
    muon_ns_steps: int = field(default=5, metadata={"help": "Newton-Schulz steps for Muon."})
    critic_learning_rate: float = field(
        default=5e-5,
        metadata={"help": "Learning rate for the critic LoRA adapter (typically 3x-5x actor LR)."},
    )
    value_head_learning_rate: Optional[float] = field(
        default=None,
        metadata={"help": "Learning rate for ValueHead (defaults to critic_learning_rate)."},
    )
    critic_warmup_steps: int = field(
        default=25,
        metadata={"help": "Minimum initial optimizer steps updating ONLY critic LoRA + ValueHead."},
    )
    critic_warmup_min_ev: Optional[float] = field(
        default=0.2,
        metadata={
            "help": (
                "If set, keep actor frozen past critic_warmup_steps until critic explained_variance "
                "reaches this threshold (capped at critic_warmup_max_steps)."
            )
        },
    )
    critic_warmup_max_steps: int = field(
        default=45,
        metadata={"help": "Hard cap on adaptive critic warmup steps when critic_warmup_min_ev is set."},
    )
    critic_updates_before_actor: int = field(
        default=0,
        metadata={
            "help": (
                "If > 0, run this many critic-only optimizer iterations at the start of each rollout cycle "
                "before running actor-only updates for the remaining (num_iterations - critic_updates_before_actor) "
                "iterations. Requires 0 < critic_updates_before_actor < num_iterations."
            )
        },
    )
    critic_num_minibatches: int = field(
        default=1,
        metadata={
            "help": (
                "Split each rollout optimizer step's gradient_accumulation micro-batches into this many "
                "length-stratified critic minibatches (stepping ONLY critic params at intermediate boundaries "
                "while actor accumulates over the full batch). Gives K critic updates per 1 actor update at 0% extra FLOPs."
            )
        },
    )
    recompute_gae_after_critic: bool = field(
        default=True,
        metadata={
            "help": (
                "When critic_updates_before_actor > 0, recompute values and GAE (with global advantage whitening) "
                "using the updated critic right before the actor iterations begin."
            )
        },
    )
    critic_lora_r: Optional[int] = field(default=None)
    critic_lora_alpha: Optional[int] = field(default=None)
    critic_lora_dropout: Optional[float] = field(default=None)
    value_head_init_std: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Init std for ValueHead weights (defaults to 0.01 for 'scalar' and 0.0 "
                "DreamerV3-style uniform zero-init for 'two_hot')."
            )
        },
    )

    # --- Distributional Critic (Two-Hot Categorical) ---
    critic_type: str = field(
        default="scalar",
        metadata={
            "help": (
                "Critic head & loss type: 'scalar' (clipped MSE) or 'two_hot' "
                "(categorical two-hot distributional critic with cross-entropy loss)."
            )
        },
    )
    critic_num_bins: int = field(
        default=51,
        metadata={"help": "Number of discrete support atoms K (>= 2) for critic_type='two_hot'."},
    )
    critic_v_min: float = field(
        default=-1.0,
        metadata={"help": "Lower bound v_min of the value distribution support for critic_type='two_hot'."},
    )
    critic_v_max: float = field(
        default=2.0,
        metadata={"help": "Upper bound v_max of the value distribution support for critic_type='two_hot'."},
    )
    critic_use_symlog: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, space two-hot support atoms uniformly in symlog space (DreamerV3-style) "
                "while keeping exact linear interpolation in value space."
            )
        },
    )

    # --- Adapter Naming & Composition ---
    actor_adapter_name: str = field(default="default")
    critic_adapter_name: str = field(default="critic")
    critic_residual_on_actor: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, compute critic forward with both actor and critic LoRA adapters active "
                "(W_0 + sg(dW_actor) + dW_critic), freezing actor LoRA weights during critic backward "
                "so critic learns a residual over the improving policy without leaking gradients into actor."
            )
        },
    )

    # --- Performance / Profiling Options ---
    attn_implementation: Optional[str] = field(
        default=None,
        metadata={"help": "Attention backend forwarded to model_init_kwargs (e.g. 'flash_attention_2', 'sdpa')."},
    )
    scoring_batch_size: Optional[int] = field(
        default=None,
        metadata={"help": "Chunk size for no_grad rollout scoring (defaults to per_device_train_batch_size)."},
    )
    sort_scoring_by_length: bool = field(
        default=True,
        metadata={"help": "Sort rollout sequences by length and trim per-chunk padding during no_grad scoring."},
    )
    gae_method: str = field(
        default="scan",
        metadata={"help": "GAE implementation: 'scan' (parallel prefix scan), 'cpu', or 'loop'."},
    )
    defer_metric_syncs: bool = field(
        default=True,
        metadata={"help": "Accumulate PPO diagnostic tensors on device and sync .item() once per optimizer step."},
    )
    defer_old_logps: bool = field(
        default=True,
        metadata={
            "help": (
                "Skip the separate rollout old_per_token_logps no_grad pass when mathematically exact "
                "(kl_in_reward=False, lora_dropout=0, steps_per_generation<=gradient_accumulation_steps) "
                "by caching iter-0 actor per_token_logps.detach() for reuse on iter>=1."
            )
        },
    )
    use_liger_block_kernels: bool = field(
        default=True,
        metadata={
            "help": (
                "Patch transformer block kernels (RMSNorm, RoPE, SwiGLU) via liger-kernel before model load "
                "while leaving lm_head untouched so TRL's fused_lm_head=True stays intact."
            )
        },
    )
    fast_lora_autocast: bool = field(
        default=True,
        metadata={
            "help": (
                "Prevent PEFT LoraLayer from redundantly upcasting bf16 activations to fp32 inside autocast, "
                "keeping LoRA weights/grads in fp32 while eliminating 196 wasted bf16->fp32 copies per pass."
            )
        },
    )

    def __post_init__(self) -> None:
        if self.num_generations is not None and self.num_generations < 1:
            raise ValueError(f"num_generations must be >= 1, got {self.num_generations}")

        # GRPOConfig requires num_generations >= 2 and generation_batch_size % num_generations == 0.
        # Temporarily satisfy both when PPO uses num_generations == 1, then restore.
        restore_single_gen = False
        orig_gen_bs = self.generation_batch_size
        orig_steps_per_gen = self.steps_per_generation
        if self.num_generations == 1:
            restore_single_gen = True
            self.num_generations = 2
            eff_steps = orig_steps_per_gen or self.gradient_accumulation_steps
            eff_bs = orig_gen_bs or (self.per_device_train_batch_size * eff_steps)
            if eff_bs % 2 != 0:
                self.generation_batch_size = eff_bs * 2
                self.steps_per_generation = None

        super().__post_init__()

        if restore_single_gen:
            self.num_generations = 1
            if orig_gen_bs is not None:
                if orig_gen_bs % self.per_device_train_batch_size != 0:
                    raise ValueError(
                        f"generation_batch_size ({orig_gen_bs}) must be divisible by "
                        f"per_device_train_batch_size ({self.per_device_train_batch_size})."
                    )
                self.generation_batch_size = orig_gen_bs
                self.steps_per_generation = orig_steps_per_gen or (
                    orig_gen_bs // self.per_device_train_batch_size
                )
            else:
                self.steps_per_generation = orig_steps_per_gen or self.gradient_accumulation_steps
                self.generation_batch_size = self.per_device_train_batch_size * self.steps_per_generation

        if self.value_head_learning_rate is None:
            self.value_head_learning_rate = self.critic_learning_rate
        if self.critic_adapter_name == self.actor_adapter_name:
            raise ValueError("critic_adapter_name must differ from actor_adapter_name.")
        if self.optimizer_type.lower() not in ("adamw", "muon"):
            raise ValueError(f"Unsupported optimizer_type {self.optimizer_type!r}; expected 'adamw' or 'muon'.")
        if self.critic_optimizer_type is not None and self.critic_optimizer_type.lower() not in ("adamw", "muon"):
            raise ValueError(
                f"Unsupported critic_optimizer_type {self.critic_optimizer_type!r}; expected 'adamw', 'muon', or None."
            )
        if self.gae_method not in ("scan", "cpu", "loop"):
            raise ValueError(f"Unsupported gae_method {self.gae_method!r}; expected 'scan', 'cpu', or 'loop'.")
        if self.scoring_batch_size is not None and self.scoring_batch_size < 1:
            raise ValueError(f"scoring_batch_size must be >= 1, got {self.scoring_batch_size}")
        if self.overlong_buffer_len < 0:
            raise ValueError(f"overlong_buffer_len must be >= 0, got {self.overlong_buffer_len}")
        if self.overlong_penalty < 0.0:
            raise ValueError(f"overlong_penalty must be >= 0.0, got {self.overlong_penalty}")
        if self.critic_updates_before_actor < 0:
            raise ValueError(
                f"critic_updates_before_actor must be >= 0, got {self.critic_updates_before_actor}"
            )
        if self.critic_updates_before_actor >= self.num_iterations:
            raise ValueError(
                f"critic_updates_before_actor ({self.critic_updates_before_actor}) must be < "
                f"num_iterations ({self.num_iterations}) so at least 1 actor update runs per rollout."
            )
        if self.critic_num_minibatches < 1:
            raise ValueError(
                f"critic_num_minibatches must be >= 1, got {self.critic_num_minibatches}"
            )
        if self.critic_num_minibatches > 1:
            if self.gradient_accumulation_steps % self.critic_num_minibatches != 0:
                raise ValueError(
                    f"gradient_accumulation_steps ({self.gradient_accumulation_steps}) must be divisible by "
                    f"critic_num_minibatches ({self.critic_num_minibatches})."
                )
            if (
                self.steps_per_generation is not None
                and self.steps_per_generation % self.gradient_accumulation_steps != 0
            ):
                raise ValueError(
                    f"steps_per_generation ({self.steps_per_generation}) must be a multiple of "
                    f"gradient_accumulation_steps ({self.gradient_accumulation_steps}) when "
                    f"critic_num_minibatches ({self.critic_num_minibatches}) > 1."
                )
            if self.fp16:
                raise ValueError(
                    "critic_num_minibatches > 1 is not supported with fp16 GradScaler; use bf16."
                )
            if getattr(self, "deepspeed", None) or getattr(self, "fsdp", None):
                raise ValueError(
                    "critic_num_minibatches > 1 is not supported with DeepSpeed or FSDP."
                )
        self.critic_type = str(self.critic_type).lower()
        if self.critic_type not in ("scalar", "two_hot"):
            raise ValueError(
                f"Unsupported critic_type {self.critic_type!r}; expected 'scalar' or 'two_hot'."
            )
        if self.value_head_init_std is None:
            self.value_head_init_std = 0.0 if self.critic_type == "two_hot" else 0.01
        if self.value_head_init_std < 0.0:
            raise ValueError(f"value_head_init_std must be >= 0.0, got {self.value_head_init_std}")
        if self.critic_num_bins < 2:
            raise ValueError(f"critic_num_bins must be >= 2, got {self.critic_num_bins}")
        if not (math.isfinite(self.critic_v_min) and math.isfinite(self.critic_v_max)):
            raise ValueError(
                f"critic_v_min and critic_v_max must be finite, got {self.critic_v_min}, {self.critic_v_max}"
            )
        if self.critic_v_min >= self.critic_v_max:
            raise ValueError(
                f"critic_v_min ({self.critic_v_min}) must be < critic_v_max ({self.critic_v_max})."
            )
