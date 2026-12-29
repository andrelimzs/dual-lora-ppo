#!/usr/bin/env python3
"""Create/update a clean Weights & Biases workspace layout for dual-lora-ppo (Rewards first)."""

from __future__ import annotations

import argparse

import wandb
import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.workspaces as ws


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Arrange W&B workspace with Rewards & PPO health first.")
    parser.add_argument("--project", type=str, default="dual-lora-ppo", help="W&B project name.")
    parser.add_argument("--entity", type=str, default=None, help="W&B entity (defaults to logged-in user).")
    parser.add_argument("--name", type=str, default="RLVR Overview (Rewards First)", help="Workspace view name.")
    parser.add_argument(
        "--view-url",
        type=str,
        default=None,
        help="Optional existing W&B saved view URL (?nw=...) to update in place.",
    )
    return parser.parse_args()


def build_sections(x_axis: str = "train/global_step") -> list[ws.Section]:
    return [
        ws.Section(
            name="1. Rewards & Accuracy",
            is_open=True,
            pinned=True,
            layout_settings=ws.SectionLayoutSettings(columns=3, rows=2),
            panels=[
                wr.LinePlot(
                    title="Total Reward",
                    x=x_axis,
                    y=["train/reward"],
                    smoothing_type="exponential",
                    smoothing_factor=0.6,
                    smoothing_show_original=True,
                ),
                wr.LinePlot(
                    title="Math Accuracy",
                    x=x_axis,
                    y=["train/rewards/math_accuracy_reward/mean"],
                    smoothing_type="exponential",
                    smoothing_factor=0.6,
                    smoothing_show_original=True,
                ),
                wr.LinePlot(
                    title="Countdown Accuracy",
                    x=x_axis,
                    y=["train/rewards/countdown_accuracy_reward/mean"],
                    smoothing_type="exponential",
                    smoothing_factor=0.6,
                    smoothing_show_original=True,
                ),
                wr.LinePlot(
                    title="Format Reward (<think>/<answer>)",
                    x=x_axis,
                    y=["train/rewards/think_answer_format_reward/mean"],
                    smoothing_type="exponential",
                    smoothing_factor=0.6,
                    smoothing_show_original=True,
                ),
                wr.LinePlot(
                    title="Knights & Knaves Accuracy",
                    x=x_axis,
                    y=["train/rewards/kk_accuracy_reward/mean"],
                    smoothing_type="exponential",
                    smoothing_factor=0.6,
                    smoothing_show_original=True,
                ),
                wr.LinePlot(
                    title="Reward Std",
                    x=x_axis,
                    y=["train/reward_std"],
                ),
                wr.LinePlot(
                    title="Zero-Std Prompt Fraction",
                    x=x_axis,
                    y=["train/frac_reward_zero_std"],
                ),
            ],
        ),
        ws.Section(
            name="2. PPO Critic & Policy Health",
            is_open=True,
            layout_settings=ws.SectionLayoutSettings(columns=3, rows=2),
            panels=[
                wr.LinePlot(
                    title="Critic Explained Variance",
                    x=x_axis,
                    y=["train/ppo/explained_variance"],
                    smoothing_type="exponential",
                    smoothing_factor=0.5,
                    smoothing_show_original=True,
                ),
                wr.LinePlot(
                    title="Critic Value Loss",
                    x=x_axis,
                    y=["train/ppo/value_loss"],
                ),
                wr.LinePlot(
                    title="Value vs Return Calibration",
                    x=x_axis,
                    y=["train/ppo/value_mean", "train/ppo/return_mean"],
                ),
                wr.LinePlot(
                    title="KL vs Reference (PPO & GRPO)",
                    x=x_axis,
                    y=["train/ppo/kl_ref", "train/kl"],
                ),
                wr.LinePlot(
                    title="PPO Policy Loss",
                    x=x_axis,
                    y=["train/ppo/policy_loss"],
                ),
                wr.LinePlot(
                    title="PPO Actor Clip Fraction",
                    x=x_axis,
                    y=["train/ppo/clip_frac"],
                ),
            ],
        ),
        ws.Section(
            name="3. Completions & Throughput",
            is_open=True,
            layout_settings=ws.SectionLayoutSettings(columns=3, rows=2),
            panels=[
                wr.LinePlot(
                    title="Mean Completion Length",
                    x=x_axis,
                    y=["train/completions/mean_length"],
                ),
                wr.LinePlot(
                    title="Mean Terminated Length",
                    x=x_axis,
                    y=["train/completions/mean_terminated_length"],
                ),
                wr.LinePlot(
                    title="Truncated Completion Ratio",
                    x=x_axis,
                    y=["train/completions/clipped_ratio"],
                ),
                wr.LinePlot(
                    title="Step Time (s)",
                    x=x_axis,
                    y=["train/step_time"],
                ),
                wr.LinePlot(
                    title="Total Tokens Seen",
                    x=x_axis,
                    y=["train/num_tokens"],
                ),
                wr.LinePlot(
                    title="Policy Entropy (GRPO)",
                    x=x_axis,
                    y=["train/entropy"],
                ),
            ],
        ),
        ws.Section(
            name="4. Optimization & Diagnostics",
            is_open=False,
            layout_settings=ws.SectionLayoutSettings(columns=3, rows=2),
            panels=[
                wr.LinePlot(title="Total Loss", x=x_axis, y=["train/loss"]),
                wr.LinePlot(title="Grad Norm", x=x_axis, y=["train/grad_norm"]),
                wr.LinePlot(title="Learning Rate", x=x_axis, y=["train/learning_rate"]),
                wr.LinePlot(title="PPO Approx KL (Old -> New)", x=x_axis, y=["train/ppo/approx_kl"]),
                wr.LinePlot(title="PPO Value Clip Fraction", x=x_axis, y=["train/ppo/value_clip_frac"]),
                wr.LinePlot(title="PPO Raw Advantage Mean", x=x_axis, y=["train/ppo/adv_raw_mean"]),
            ],
        ),
    ]


def main() -> None:
    args = parse_args()
    api = wandb.Api()
    entity = args.entity or api.default_entity
    x_axis = "train/global_step"
    sections = build_sections(x_axis=x_axis)
    settings = ws.WorkspaceSettings(
        x_axis=x_axis,
        sort_panels_alphabetically=False,
    )

    if args.view_url:
        workspace = ws.Workspace.from_url(args.view_url)
        workspace.sections = sections
        workspace.settings = settings
        workspace.save()
        print(f"Updated workspace view: {workspace.url}")
    else:
        workspace = ws.Workspace(
            entity=entity,
            project=args.project,
            name=args.name,
            sections=sections,
            settings=settings,
        )
        workspace.save()
        print(f"Saved workspace view '{args.name}': {workspace.url}")


if __name__ == "__main__":
    main()
