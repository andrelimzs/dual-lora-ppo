# dual-lora-ppo: PPO for LLM RLVR on a Single Frozen Backbone

A small, hackable repository for **PPO on Reinforcement Learning with Verifiable Rewards (RLVR)** that extends HuggingFace TRL's `GRPOTrainer` with **dual LoRA adapters** and an **external fp32 Two-Hot distributional value head** on a single shared frozen backbone.

Targets **`Qwen/Qwen2.5-7B-Instruct`** on two deterministic RLVR benchmarks well within a **$100/run** cloud GPU budget on a single **RTX PRO 6000 Blackwell (96 GB)** (significantly cheaper per hour than H100 while fitting `gradient_checkpointing: false` comfortably; also runs on 1× H100 80 GB with `--gradient-checkpointing`):

1. **Countdown** (`Jiayi-Pan/Countdown-Tasks-3to4`) — 20,000 train / 2,048 leakage-free held-out eval split.
2. **Logic-RL: Knights & Knaves** (`K-and-K/knights-and-knaves`) — train on 3–5 people, evaluate generalization across 2–8 people (700 puzzles, including 6–8 ppl OOD).

---

## Key Results (500 Steps, On-Policy `num_iterations=1`)

Three-way comparison under a matched rollout budget (256 rollouts/step on Countdown, 128 on Knights & Knaves), matched Muon actor optimizer (`lr=5e-5`), matched DAPO soft overlong penalty, and KL-matched GRPO (`beta=0.0035` Countdown / `0.005` Knights & Knaves vs. PPO `beta=0.01`). Compares KL-Matched GRPO against **Dual-LoRA PPO (Two-Hot)** and **Residual Dual-LoRA PPO (Two-Hot)**, where the critic rides on top of the stop-grad actor LoRA (`W_0 + sg(dW_actor) + dW_critic`). Single-seed greedy (`temp=0.0`) held-out evaluations:

| Benchmark | Model / Method | Held-Out Pass@1 | OOD Pass@1 (6–8 ppl) | Mean CoT Length | KL (per-tok / total nats) | Config |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Countdown (N=2,048) | Base `Qwen2.5-7B-Instruct` | 35.6% | — | 509 tok | — | — |
| Countdown (N=2,048) | KL-Matched GRPO (`G=8`, `beta=0.0035`) | 68.8% | — | 360 tok | 0.164 / 59 nats | `configs/countdown_grpo_muon_lenctrl_1iter_beta0035_bs256.yaml` |
| Countdown (N=2,048) | Dual-LoRA PPO Two-Hot (`G=2`) | 71.2% | — | 323 tok | 0.160 / 52 nats | `configs/countdown_ppo_muon_adamw_twohot_lenctrl_1iter_bs256.yaml` |
| Countdown (N=2,048) | **Residual Dual-LoRA PPO Two-Hot (`G=2`)** | **72.2%** | — | **320 tok** | **0.162 / 52 nats** | `configs/countdown_ppo_muon_adamw_twohot_resid_1iter_bs256.yaml` |
| Knights & Knaves (N=700) | Base `Qwen2.5-7B-Instruct` | 19.0% | 6.0% | 646 tok | — | — |
| Knights & Knaves (N=700) | KL-Matched GRPO (`G=8`, `beta=0.005`) | 57.0% | 37.7% | 690 tok | 0.148 / 102 nats | `configs/logic_rl_grpo_muon_1iter_beta005_bs128.yaml` |
| Knights & Knaves (N=700) | Dual-LoRA PPO Two-Hot (`G=2`) | 60.6% | 42.0% | 448 tok | 0.184 / 82 nats | `configs/logic_rl_ppo_muon_adamw_twohot_1iter_bs128.yaml` |
| Knights & Knaves (N=700) | **Residual Dual-LoRA PPO Two-Hot (`G=2`)** | **65.1%** | **44.3%** | **352 tok** | **0.226 / 80 nats** | `configs/logic_rl_ppo_muon_adamw_twohot_resid_1iter_bs128.yaml` |

*Notes & caveats:* Both PPO and GRPO use the same DAPO soft overlong penalty (`-0.5` linear ramp over the final 256/384 tokens); the PPO configs also use `gamma=0.999` discounting in GAE. On Knights & Knaves, Residual PPO has higher per-token KL (`0.226` vs. `0.148`) because CoT is 49% shorter, while its total sequence KL per rollout (`80 nats`) is 22% lower than KL-matched GRPO (`102 nats`). These are single-seed sweeps; scalar critic, `G=1`, and `gamma=1.0` ablation configs live in `configs/ablations/`.

![Held-Out Pass@1 vs Training Step](assets/hero_eval_vs_step.png)

![Knights & Knaves OOD Generalization and CoT Length](assets/kk_ood_and_length.png)

![Training Stability: Rolling Median and 25-75% IQR](assets/training_stability_iqr.png)

---

## Why Dual-LoRA PPO on `GRPOTrainer`?

Standard LLM PPO holds three full model copies in VRAM (Actor, Critic, Reference = ~45 GB for a 7B model in bf16 before activations or vLLM). Extending TRL's `GRPOTrainer` with dual LoRA collapses all three onto **one frozen bf16 backbone (~15 GB)**:

```text
                    ┌────────────────────────────────────────┐
                    │   Frozen Base Model (~15 GB bf16)      │
                    │        Qwen2.5-7B-Instruct             │
                    └──────┬────────────┬────────────┬───────┘
                           │            │            │
                active="default"   active="critic"  disable_adapter()
                           │            │            │
                           ▼            ▼            ▼
                    ┌────────────┐ ┌──────────┐ ┌──────────┐
                    │ Actor LoRA │ │CriticLoRA│ │Reference │
                    │  (Policy)  │ │+ValueHead│ │ Logprobs │
                    └─────┬──────┘ └────┬─────┘ └──────────┘
                          │             │
             synced to vLLM      skips lm_head
             (only actor!)       (saves ~1.2GB)
```

Key implementation details in `src/dual_lora_ppo/trainer.py`:
- **Two-phase backward (`training_step`)**: Runs actor forward+backward with the `"default"` adapter active, frees actor activations, then runs critic forward+backward with `"critic"` active. Safe under gradient checkpointing and halves peak activation VRAM.
- **Residual critic adapter (`critic_residual_on_actor`)**: Optionally stacks the critic LoRA on top of the stop-grad actor LoRA (`W_0 + sg(dW_actor) + dW_critic`) during critic forward/backward so the critic tracks the evolving policy representation directly with zero gradient leakage into actor weights.
- **External fp32 Value Heads (`ValueHead` & `DistributionalValueHead`)**: Stored on the trainer (outside `self.model`) so AdamW updates never underflow and TRL's vLLM sync never encounters value-head keys. Supports both scalar clipped MSE and 51-bin **Two-Hot categorical cross-entropy** (DreamerV3 zero-init, unbiased over bimodal binary RLVR returns).
- **Actor-only vLLM sync**: Guards both `vllm_generation.sync_weights` (TRL 0.25+/1.x) and `_move_model_to_vllm()` (legacy TRL) so only the actor adapter merges.
- **Single-GPU speedups (P0 / P1 / P2)**: Deferred `old_per_token_logps` reuse (`FastRolloutScoringMixin`), length-sorted trimmed rollout scoring for both PPO and GRPO (`FastGRPOTrainer`), vLLM sleep mode with `gradient_checkpointing: false` on 96 GB GPUs, 58× faster cached LoRA adapter switching (`_fast_set_adapter`), post-init Liger block kernels (RMSNorm/RoPE/SwiGLU without breaking vLLM CUDA graphs or TRL's fused `lm_head`), and autocast-bf16 LoRA keeping weights/grads in fp32.
- **Optimization & stability**: Supports AdamW, Muon (`MuonWithAuxAdam`), and hybrid Muon-actor + AdamW-critic (`critic_optimizer_type`), adaptive EV-gated critic warmup, length-stratified critic minibatches (`critic_num_minibatches`), residual critic adapters (`critic_residual_on_actor`), DAPO-style `global_token_normalization`, QR-based LoRA effective/stable rank W&B logging, and optional R2/S3 checkpoint uploads.

---

## Installation

Tested on PyTorch 2.14 / CUDA 13.0, Transformers 5.25, TRL 1.20, PEFT 0.22, and vLLM 0.35 (supports TRL 0.18+):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[vllm,dev]"
```

*(For CPU/dev machines without vLLM to run unit tests: `pip install -e ".[dev]"`.)*

---

## Quickstart

### 1. Run Unit Tests (No GPU Required)

```bash
pytest -v tests
# or without pytest:
python3 -m unittest discover -s tests -v
```

### 2. Reproduce Flagship 1-Iter Runs (1× RTX PRO 6000 96 GB)

These configs use `gradient_checkpointing: false` and `vllm_enable_sleep_mode: true` tuned for 96 GB GPUs (RTX PRO 6000 Blackwell). **On an 80 GB H100/A100, append `--gradient-checkpointing`** (peak VRAM drops to ~55–59 GB).

**Countdown (bs=256, 500 steps):**
```bash
# Residual Dual-LoRA PPO Two-Hot (G=2, 128 prompts x 2 — best)
python3 scripts/train.py --config configs/countdown_ppo_muon_adamw_twohot_resid_1iter_bs256.yaml

# Standard Dual-LoRA PPO Two-Hot (G=2, 128 prompts x 2)
python3 scripts/train.py --config configs/countdown_ppo_muon_adamw_twohot_lenctrl_1iter_bs256.yaml

# KL-Matched Muon GRPO baseline (G=8, 32 prompts x 8, beta=0.0035)
python3 scripts/train.py --config configs/countdown_grpo_muon_lenctrl_1iter_beta0035_bs256.yaml
```

**Logic-RL Knights & Knaves (bs=128, 500 steps):**
```bash
# Residual Dual-LoRA PPO Two-Hot (G=2, 64 puzzles x 2 — best)
python3 scripts/train.py --config configs/logic_rl_ppo_muon_adamw_twohot_resid_1iter_bs128.yaml

# Standard Dual-LoRA PPO Two-Hot (G=2, 64 puzzles x 2)
python3 scripts/train.py --config configs/logic_rl_ppo_muon_adamw_twohot_1iter_bs128.yaml

# KL-Matched Muon GRPO baseline (G=8, 16 puzzles x 8, beta=0.005)
python3 scripts/train.py --config configs/logic_rl_grpo_muon_1iter_beta005_bs128.yaml
```

### 3. Fast Smoke Test / Smaller Budget (AdamW, bs=32)

```bash
# Countdown (~$5–$10 on 1× RTX PRO 6000 / H100)
python3 scripts/train.py --config configs/countdown_ppo.yaml
python3 scripts/train.py --config configs/countdown_grpo.yaml

# Knights & Knaves (1 GPU colocate, or 2 GPUs via scripts/launch_2gpu.sh)
python3 scripts/train.py --config configs/logic_rl_ppo.yaml
python3 scripts/train.py --config configs/logic_rl_grpo.yaml
```

### 4. Evaluate Base vs. PPO vs. GRPO

Pass `--config` so `evaluate.py` matches the training dataset split and `max_completion_length`:

```bash
# Base Qwen2.5-7B-Instruct (2-8 PPL breakdown)
python3 scripts/evaluate.py \
  --config configs/logic_rl_ppo_muon_adamw_twohot_1iter_bs128.yaml \
  --save-json outputs/eval_kk_base.json

# Dual-LoRA PPO checkpoint (actor adapter loads automatically)
python3 scripts/evaluate.py \
  --config configs/logic_rl_ppo_muon_adamw_twohot_1iter_bs128.yaml \
  --adapter outputs/logic-rl-qwen2.5-7b-ppo-muon-adamw-twohot-1iter-bs128 \
  --save-json outputs/eval_kk_ppo.json

# GRPO baseline checkpoint
python3 scripts/evaluate.py \
  --config configs/logic_rl_grpo_muon_1iter_beta005_bs128.yaml \
  --adapter outputs/logic-rl-qwen2.5-7b-grpo-muon-1iter-beta005-bs128 \
  --save-json outputs/eval_kk_grpo.json
```

---

## Repository Structure

```text
dual-lora-ppo/
├── assets/                     # Result plots embedded above
├── configs/
│   ├── countdown_ppo_muon_adamw_twohot_resid_1iter_bs256.yaml     # Flagship Countdown Residual PPO
│   ├── countdown_ppo_muon_adamw_twohot_lenctrl_1iter_bs256.yaml   # Flagship Countdown Two-Hot PPO
│   ├── countdown_grpo_muon_lenctrl_1iter_beta0035_bs256.yaml      # Flagship Countdown KL-GRPO
│   ├── logic_rl_ppo_muon_adamw_twohot_resid_1iter_bs128.yaml      # Flagship K&K Residual PPO
│   ├── logic_rl_ppo_muon_adamw_twohot_1iter_bs128.yaml            # Flagship K&K Two-Hot PPO
│   ├── logic_rl_grpo_muon_1iter_beta005_bs128.yaml                # Flagship K&K KL-GRPO
│   ├── countdown_{ppo,grpo}.yaml & logic_rl_{ppo,grpo}.yaml       # Lightweight bs=32 AdamW quickstarts
│   └── ablations/              # Scalar critic, G=1, gamma=1.0, and beta=0.01 GRPO ablations
├── sky/
│   ├── train.yaml              # SkyPilot 1× RTX PRO 6000 (96 GB) training spec
│   └── eval_sweep.yaml         # Multi-checkpoint vLLM LoRA hot-swap eval sweep
├── scripts/
│   ├── train.py                # Unified CLI for Dual-LoRA PPO and FastGRPO (AdamW / Muon)
│   ├── evaluate.py             # Pass@1 evaluator (vLLM or HF) with --config support
│   ├── eval_checkpoint_sweep.py# Fast single-engine vLLM LoRA hot-swap sweep across checkpoints
│   ├── setup_wandb_workspace.py# Programmatically orders W&B dashboard (Rewards first)
│   ├── launch_2gpu.sh          # 2-GPU helper (vLLM server on GPU 0 + trainer on GPU 1)
│   └── vast_setup.sh / vast_run.sh # Direct SSH bootstrap & tmux launcher
├── src/dual_lora_ppo/
│   ├── config.py               # DualLoRAPPOConfig(GRPOConfig) & model_init_kwargs helper
│   ├── gae.py                  # Parallel-scan GAE, advantage whitening, GTN clipped & two-hot losses
│   ├── optim.py                # MuonWithAuxAdam (Moonlight RMS-matched Newton-Schulz + AdamW)
│   ├── value_head.py           # External fp32 ValueHead & DistributionalValueHead (two-hot)
│   ├── metrics.py              # Exact QR-based LoRA effective/stable rank & Frobenius norm callback
│   ├── storage.py              # Optional Cloudflare R2 / AWS S3 checkpoint uploader & downloader
│   ├── trainer.py              # DualLoRAPPOTrainer, FastGRPOTrainer, & P0/P1/P2 speedups
│   └── envs/
│       ├── countdown.py        # Jiayi-Pan/Countdown-Tasks-3to4 + safe AST verifier
│       └── knights_and_knaves.py # K-and-K/knights-and-knaves + strict <think>/<answer> verifier
└── tests/                      # Verifier, config, GAE, two-hot, residual critic, Muon, & storage tests
```

## License

MIT — see [LICENSE](LICENSE).
