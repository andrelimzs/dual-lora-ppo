"""Unit tests for PPO GAE, losses, trainer schedules, Muon, ValueHead, storage, and LoRA rank metrics."""

from __future__ import annotations

import py_compile
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import yaml

    HAS_YAML = True
except ImportError:
    HAS_YAML = False


class TestRepoSyntaxAndConfigs(unittest.TestCase):
    def test_all_python_files_compile_cleanly(self) -> None:
        py_files = (
            list((ROOT / "src").rglob("*.py"))
            + list((ROOT / "scripts").rglob("*.py"))
            + list((ROOT / "tests").rglob("*.py"))
        )
        self.assertGreaterEqual(len(py_files), 8)
        for path in py_files:
            py_compile.compile(str(path), doraise=True)

    @unittest.skipUnless(HAS_YAML, "PyYAML not installed")
    def test_yaml_configs_valid_and_divisible(self) -> None:
        configs = sorted((ROOT / "configs").rglob("*.yaml"))
        self.assertGreaterEqual(len(configs), 4)
        for path in configs:
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            algo = cfg.get("algo", "ppo")
            self.assertIn(algo, ("ppo", "grpo"), f"Invalid algo in {path.name}")
            t = cfg["training"]
            self.assertNotIn("max_prompt_length", t, f"Deprecated key in {path.name}")
            self.assertNotIn("warmup_ratio", t, f"Removed key in {path.name}")
            total_bs = t["per_device_train_batch_size"] * t["gradient_accumulation_steps"]
            self.assertEqual(total_bs % t["num_generations"], 0, f"Batch divisibility error in {path.name}")
            if algo == "grpo":
                self.assertGreaterEqual(t["num_generations"], 2, f"GRPO requires G>=2 in {path.name}")
            else:
                c_first = int(t.get("critic_updates_before_actor", 0))
                n_iters = int(t.get("num_iterations", 1))
                self.assertGreaterEqual(c_first, 0, f"Negative critic_updates_before_actor in {path.name}")
                self.assertLess(c_first, n_iters, f"critic_updates_before_actor >= num_iterations in {path.name}")
                c_type = str(t.get("critic_type", "scalar")).lower()
                self.assertIn(c_type, ("scalar", "two_hot"), f"Invalid critic_type in {path.name}")
                if c_type == "two_hot":
                    self.assertGreaterEqual(int(t.get("critic_num_bins", 51)), 2, f"Invalid critic_num_bins in {path.name}")
                    self.assertLess(
                        float(t.get("critic_v_min", -1.0)),
                        float(t.get("critic_v_max", 2.0)),
                        f"critic_v_min >= critic_v_max in {path.name}",
                    )


    def test_storage_uri_parsing_and_adapter_file_filtering(self) -> None:
        import tempfile
        from dual_lora_ppo.storage import collect_adapter_files, parse_storage_uri

        self.assertEqual(parse_storage_uri("r2://dual-lora-ppo-adapters"), ("r2", "dual-lora-ppo-adapters", ""))
        self.assertEqual(parse_storage_uri("s3://my-bucket/runs/ppo/"), ("s3", "my-bucket", "runs/ppo"))
        with self.assertRaises(ValueError):
            parse_storage_uri("gs://unsupported-bucket")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "adapter_model.safetensors").write_bytes(b"actor")
            (root / "adapter_config.json").write_text("{}", encoding="utf-8")
            (root / "value_head.pt").write_bytes(b"vh")
            (root / "optimizer.pt").write_bytes(b"huge-opt")
            (root / "rng_state_0.pth").write_bytes(b"rng")
            (root / "critic").mkdir()
            (root / "critic" / "adapter_model.safetensors").write_bytes(b"critic")
            (root / "checkpoint-50").mkdir()
            (root / "checkpoint-50" / "adapter_model.safetensors").write_bytes(b"ckpt")

            rels = {p.relative_to(root).as_posix() for p in collect_adapter_files(root)}
            self.assertEqual(
                rels,
                {
                    "adapter_model.safetensors",
                    "adapter_config.json",
                    "value_head.pt",
                    "critic/adapter_model.safetensors",
                },
            )

            from unittest.mock import patch
            from dual_lora_ppo.storage import download_dir, resolve_checkpoint_path

            self.assertEqual(resolve_checkpoint_path(root, root / "unused"), str(root))

            fake_objects = {
                "myrun/checkpoints/checkpoint-250/adapter_config.json": b"{}",
                "myrun/checkpoints/checkpoint-250/critic/adapter_config.json": b"{}",
            }

            class _FakePaginator:
                def paginate(self, Bucket, Prefix):
                    return [{"Contents": [{"Key": k} for k in fake_objects if k.startswith(Prefix)]}]

            class _FakeClient:
                def get_paginator(self, name):
                    return _FakePaginator()

                def download_file(self, bucket, key, filename):
                    Path(filename).write_bytes(fake_objects[key])

            dl_dir = root / "downloaded_ckpt"
            with patch("dual_lora_ppo.storage.create_s3_client", return_value=_FakeClient()):
                files = download_dir("r2://dual-lora-ppo-adapters/myrun/checkpoints/checkpoint-250", dl_dir)
                self.assertEqual(len(files), 2)
                self.assertTrue((dl_dir / "adapter_config.json").is_file())
                self.assertTrue((dl_dir / "critic" / "adapter_config.json").is_file())
                resolved = resolve_checkpoint_path(
                    "r2://dual-lora-ppo-adapters/myrun/checkpoints/checkpoint-250", root / "resolved_ckpt"
                )
                self.assertEqual(resolved, str(root / "resolved_ckpt"))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestPPOMath(unittest.TestCase):
    def test_build_token_rewards_places_outcome_on_last_valid_token(self) -> None:
        from dual_lora_ppo.gae import build_token_rewards

        outcome = torch.tensor([1.0, -0.5])
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]])
        r = build_token_rewards(outcome, mask)
        expected = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0], [0.0, -0.5, 0.0, 0.0, 0.0]])
        self.assertTrue(torch.allclose(r, expected))

    def test_gae_matches_exact_manual_recursion(self) -> None:
        from dual_lora_ppo.gae import compute_gae

        rewards = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])
        values = torch.tensor([[0.2, 0.4, 0.5, 99.0, 99.0]])
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
        expected_adv = torch.tensor([[0.375, 0.35, 0.5, 0.0, 0.0]])
        expected_ret = torch.tensor([[0.575, 0.75, 1.0, 0.0, 0.0]])

        for method in ("loop", "cpu", "scan"):
            adv, ret = compute_gae(rewards, values, mask, gamma=1.0, gae_lambda=0.5, method=method)
            self.assertTrue(torch.allclose(adv, expected_adv, atol=1e-6), f"adv mismatch for {method}")
            self.assertTrue(torch.allclose(ret, expected_ret, atol=1e-6), f"ret mismatch for {method}")

    def test_gae_scan_matches_loop_random_variable_lengths(self) -> None:
        from dual_lora_ppo.gae import compute_gae

        torch.manual_seed(0)
        bs, seq_len = 8, 129
        rewards = torch.randn(bs, seq_len)
        values = torch.randn(bs, seq_len)
        lengths = torch.randint(1, seq_len + 1, (bs,))
        mask = (torch.arange(seq_len).unsqueeze(0) < lengths.unsqueeze(1)).float()

        adv_loop, ret_loop = compute_gae(rewards, values, mask, gamma=0.99, gae_lambda=0.95, method="loop")
        for method in ("scan", "cpu"):
            adv, ret = compute_gae(rewards, values, mask, gamma=0.99, gae_lambda=0.95, method=method)
            self.assertTrue(torch.allclose(adv, adv_loop, atol=1e-4, rtol=1e-4), f"adv mismatch for {method}")
            self.assertTrue(torch.allclose(ret, ret_loop, atol=1e-4, rtol=1e-4), f"ret mismatch for {method}")

    def test_gae_lambda_one_preserves_full_terminal_return(self) -> None:
        from dual_lora_ppo.gae import build_token_rewards, compute_gae

        outcome = torch.tensor([1.1, 0.1])
        mask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0]])
        values = torch.tensor([[0.3, 0.4, 0.6, 0.8, 99.0], [0.5, 0.2, 99.0, 99.0, 99.0]])
        tok_r = build_token_rewards(outcome, mask)

        for method in ("loop", "scan", "cpu"):
            adv, ret = compute_gae(tok_r, values, mask, gamma=1.0, gae_lambda=1.0, method=method)
            # With gamma=1, lambda=1 and terminal-only reward R, every valid token gets return == R and adv == R - V(s_t)
            expected_ret = outcome.unsqueeze(1) * mask
            expected_adv = (expected_ret - values) * mask
            self.assertTrue(torch.allclose(ret, expected_ret, atol=1e-5), f"ret mismatch for {method}")
            self.assertTrue(torch.allclose(adv, expected_adv, atol=1e-5), f"adv mismatch for {method}")

    def test_masked_whiten_ignores_padding(self) -> None:
        from dual_lora_ppo.gae import masked_whiten

        x = torch.tensor([[1.0, 3.0, 5.0, 1000.0]])
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
        w = masked_whiten(x, mask)
        self.assertAlmostEqual(float(w[0, 3].item()), 0.0, places=6)
        self.assertAlmostEqual(float(w[0, :3].mean().item()), 0.0, places=5)
        self.assertAlmostEqual(float(w[0, :3].std(unbiased=False).item()), 1.0, places=4)

    def test_policy_loss_nan_safe_on_extreme_masked_logits(self) -> None:
        from dual_lora_ppo.gae import compute_ppo_policy_loss

        logps = torch.tensor([[-1.0, -1.2, 1000.0]], requires_grad=True)
        old_logps = torch.tensor([[-1.0, -1.0, -1000.0]])
        ref_logps = torch.tensor([[-1.1, -1.1, -1000.0]])
        adv = torch.tensor([[1.0, -1.0, 0.5]])
        mask = torch.tensor([[1.0, 1.0, 0.0]])

        p_loss, p_stats = compute_ppo_policy_loss(
            logps, old_logps, adv, mask, epsilon_low=0.2, ref_per_token_logps=ref_logps, beta=0.02
        )
        self.assertTrue(torch.isfinite(p_loss))
        p_loss.backward()
        self.assertTrue(torch.isfinite(logps.grad).all())
        self.assertEqual(float(logps.grad[0, 2].item()), 0.0)
        self.assertIn("clip_frac", p_stats)

    def test_value_loss_differentiable_and_clipped(self) -> None:
        from dual_lora_ppo.gae import compute_ppo_value_loss

        vals = torch.tensor([[0.1, 0.6, 0.0]], requires_grad=True)
        old_vals = torch.tensor([[0.1, 0.1, 0.0]])
        rets = torch.tensor([[1.0, 1.0, 99.0]])
        mask = torch.tensor([[1.0, 1.0, 0.0]])

        v_loss, v_stats = compute_ppo_value_loss(vals, old_vals, rets, mask, cliprange_value=0.2)
        v_loss.backward()
        self.assertIsNotNone(vals.grad)
        self.assertEqual(float(vals.grad[0, 2].item()), 0.0)
        self.assertGreater(v_stats["value_clip_frac"], 0.0)

    def test_deferred_metric_syncs_returns_tensors(self) -> None:
        from dual_lora_ppo.gae import compute_ppo_policy_loss, compute_ppo_value_loss

        logps = torch.tensor([[-1.0, -1.2, 0.0]], requires_grad=True)
        old_logps = torch.tensor([[-1.0, -1.0, 0.0]])
        adv = torch.tensor([[1.0, -1.0, 0.0]])
        mask = torch.tensor([[1.0, 1.0, 0.0]])

        _, p_stats = compute_ppo_policy_loss(logps, old_logps, adv, mask, sync_metrics=False)
        for v in p_stats.values():
            self.assertIsInstance(v, torch.Tensor)
            self.assertFalse(v.requires_grad)

        vals = torch.tensor([[0.1, 0.6, 0.0]], requires_grad=True)
        _, v_stats = compute_ppo_value_loss(vals, torch.zeros_like(vals), torch.ones_like(vals), mask, sync_metrics=False)
        for v in v_stats.values():
            self.assertIsInstance(v, torch.Tensor)
            self.assertFalse(v.requires_grad)

    def test_value_head_fp32_and_roundtrip(self) -> None:
        import tempfile
        from dual_lora_ppo.value_head import ValueHead

        head = ValueHead(hidden_size=16, init_std=0.01)
        h = torch.randn(2, 5, 16, dtype=torch.bfloat16)
        out = head(h)
        self.assertEqual(tuple(out.shape), (2, 5))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(head.summary.weight.dtype, torch.float32)
        out_ref = head(h, fast_cast=False)
        self.assertTrue(torch.allclose(out, out_ref, atol=1e-3, rtol=1e-3))

        with tempfile.TemporaryDirectory() as tmp:
            head.save_pretrained(tmp)
            loaded = ValueHead.from_pretrained(tmp)
            self.assertTrue(torch.allclose(head(h), loaded(h)))

    def test_muon_with_aux_adam_steps_lora_and_vhead(self) -> None:
        from dual_lora_ppo.optim import MuonWithAuxAdam, build_muon_param_groups, is_muon_eligible

        lora_a = torch.nn.Parameter(torch.randn(8, 32))
        lora_b = torch.nn.Parameter(torch.randn(32, 8))
        v_weight = torch.nn.Parameter(torch.randn(1, 32))
        v_bias = torch.nn.Parameter(torch.zeros(1))

        self.assertTrue(is_muon_eligible(lora_a))
        self.assertTrue(is_muon_eligible(lora_b))
        self.assertFalse(is_muon_eligible(v_weight))
        self.assertFalse(is_muon_eligible(v_bias))

        groups = build_muon_param_groups(
            [([lora_a, lora_b], 1e-3, 0.01, True), ([v_weight, v_bias], 1e-3, 0.0, False)]
        )
        self.assertTrue(groups[0]["use_muon"])
        self.assertFalse(groups[1]["use_muon"])
        opt = MuonWithAuxAdam(groups)
        for _ in range(3):
            loss = (lora_b @ lora_a).pow(2).sum() + (v_weight.sum() + v_bias.sum()).pow(2)
            opt.zero_grad()
            loss.backward()
            opt.step()

        for p in (lora_a, lora_b, v_weight, v_bias):
            self.assertTrue(torch.isfinite(p).all())

    def test_resolve_model_init_kwargs_sets_bf16_dtype_and_preserves_override(self) -> None:
        from types import SimpleNamespace
        from dual_lora_ppo.trainer import DualLoRAPPOTrainer

        args_bf16 = SimpleNamespace(bf16=True, fp16=False, attn_implementation="sdpa", model_init_kwargs=None)
        resolved = DualLoRAPPOTrainer._resolve_model_init_kwargs(args_bf16)
        self.assertEqual(resolved, {"attn_implementation": "sdpa", "dtype": "bfloat16"})

        args_override = SimpleNamespace(
            bf16=True, fp16=False, attn_implementation="sdpa", model_init_kwargs={"dtype": "float32"}
        )
        resolved_override = DualLoRAPPOTrainer._resolve_model_init_kwargs(args_override)
        self.assertEqual(resolved_override, {"attn_implementation": "sdpa", "dtype": "float32"})

    def test_get_per_token_values_runs_trunk_inside_accelerator_autocast(self) -> None:
        from contextlib import contextmanager
        from types import SimpleNamespace
        from dual_lora_ppo.trainer import DualLoRAPPOTrainer
        from dual_lora_ppo.value_head import ValueHead

        autocast_state = {"active": False, "calls": 0}

        class _FakeAccelerator:
            def unwrap_model(self, m):
                return m

            @contextmanager
            def autocast(self):
                autocast_state["active"] = True
                autocast_state["calls"] += 1
                try:
                    yield
                finally:
                    autocast_state["active"] = False

        class _FakeTrunk(torch.nn.Module):
            def forward(self, input_ids, attention_mask, use_cache=False):
                assert autocast_state["active"], "trunk must run inside self.accelerator.autocast()"
                b, t = input_ids.shape
                return SimpleNamespace(last_hidden_state=torch.randn(b, t, 16, dtype=torch.bfloat16))

        class _FakeModel:
            def __init__(self):
                self._base = SimpleNamespace(model=_FakeTrunk())

            def get_base_model(self):
                return self._base

        trainer = object.__new__(DualLoRAPPOTrainer)
        trainer.accelerator = _FakeAccelerator()
        trainer.value_head = ValueHead(hidden_size=16, init_std=0.01)

        input_ids = torch.randint(0, 100, (4, 10))
        attention_mask = torch.tensor(
            [
                [0, 1, 1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            ]
        )

        for sort_by_length in (False, True):
            autocast_state["calls"] = 0
            vals = trainer._get_per_token_values(
                _FakeModel(), input_ids, attention_mask, logits_to_keep=6, batch_size=2, sort_by_length=sort_by_length
            )
            self.assertEqual(tuple(vals.shape), (4, 6))
            self.assertEqual(vals.dtype, torch.float32)
            self.assertEqual(autocast_state["calls"], 2)

    def test_recompute_buffered_gae_whitens_globally_across_microbatches(self) -> None:
        from collections import defaultdict
        from contextlib import contextmanager
        from types import SimpleNamespace
        from dual_lora_ppo.trainer import DualLoRAPPOTrainer

        class _FakeAccelerator:
            def unwrap_model(self, m):
                return m

            @contextmanager
            def autocast(self):
                yield

        class _FakeModel:
            training = True

            def set_adapter(self, name):
                self.active = name

            def eval(self):
                pass

            def train(self, mode=True):
                pass

        trainer = object.__new__(DualLoRAPPOTrainer)
        trainer.accelerator = _FakeAccelerator()
        trainer.model = _FakeModel()
        trainer.value_head = SimpleNamespace(training=True, eval=lambda: None, train=lambda m=True: None)
        trainer.actor_adapter_name = "default"
        trainer.critic_adapter_name = "critic"
        trainer._has_lora_dropout = False
        trainer._pending_ppo_metrics = {"train": {}, "eval": {}}
        trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        trainer.args = SimpleNamespace(
            gamma=1.0,
            gae_lambda=1.0,
            gae_method="scan",
            whiten_advantages=True,
            defer_metric_syncs=True,
        )

        # Two length-sorted micro-batches with totally different rewards:
        # mb0 = short correct (R=1.1), mb1 = long wrong (R=0.0).
        # Global whitening MUST keep mb0 positive and mb1 negative (per-mb whitening would destroy this!).
        mb0 = {
            "prompt_ids": torch.ones(2, 2, dtype=torch.long),
            "prompt_mask": torch.ones(2, 2, dtype=torch.long),
            "completion_ids": torch.ones(2, 3, dtype=torch.long),
            "completion_mask": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.long),
            "token_rewards": torch.tensor([[0.0, 0.0, 1.1, 0.0, 0.0], [0.0, 1.1, 0.0, 0.0, 0.0]]),
        }
        mb1 = {
            "prompt_ids": torch.ones(2, 2, dtype=torch.long),
            "prompt_mask": torch.ones(2, 2, dtype=torch.long),
            "completion_ids": torch.ones(2, 5, dtype=torch.long),
            "completion_mask": torch.ones(2, 5, dtype=torch.long),
            "token_rewards": torch.zeros(2, 5),
        }
        trainer._buffered_inputs = [mb0, mb1]

        # Updated critic predicts 0.9 for mb0 (comp_len=3) and 0.1 for mb1 (comp_len=5)
        def _fake_values(model, input_ids, attention_mask, logits_to_keep, **kwargs):
            val = 0.9 if logits_to_keep == 3 else 0.1
            return torch.full((input_ids.size(0), logits_to_keep), val, dtype=torch.float32)

        trainer._get_per_token_values = _fake_values
        trainer._recompute_buffered_gae()

        # Verify global whitening: mb0 advantages > 0, mb1 advantages < 0, global mean ~= 0, std ~= 1
        valid_0 = mb0["advantages"][mb0["completion_mask"].bool()]
        valid_1 = mb1["advantages"][mb1["completion_mask"].bool()]
        self.assertTrue((valid_0 > 0).all())
        self.assertTrue((valid_1 < 0).all())
        self.assertEqual(float(mb0["advantages"][1, 2].item()), 0.0)
        all_valid = torch.cat([valid_0, valid_1])
        self.assertAlmostEqual(float(all_valid.mean().item()), 0.0, places=5)
        self.assertAlmostEqual(float(all_valid.std(unbiased=False).item()), 1.0, places=4)
        # True full-batch EV should be very high (~0.92), NOT negative!
        self.assertGreater(trainer._last_critic_ev, 0.85)
        self.assertGreater(trainer._metrics["train"]["ppo/post_critic_ev"][-1], 0.85)

    def test_critic_first_sequential_schedule_runs_two_critic_then_recompute_then_actor(self) -> None:
        from collections import defaultdict
        from contextlib import nullcontext
        from types import SimpleNamespace
        from dual_lora_ppo.trainer import DualLoRAPPOTrainer

        events: list[str] = []

        class _FakeAccelerator:
            device = torch.device("cpu")
            gradient_accumulation_steps = 2
            sync_gradients = False

            def unwrap_model(self, m):
                return m

            def backward(self, loss):
                loss.backward()

        class _FakeModel:
            def train(self, mode=True):
                pass

            def set_adapter(self, name):
                pass

        trainer = object.__new__(DualLoRAPPOTrainer)
        trainer.accelerator = _FakeAccelerator()
        trainer.model = _FakeModel()
        trainer.value_head = SimpleNamespace(train=lambda m=True: None)
        trainer.optimizer = None
        trainer.actor_adapter_name = "default"
        trainer.critic_adapter_name = "critic"
        trainer._step = 0
        trainer._critic_warmup_done = True
        trainer._last_critic_ev = 0.5
        trainer._pending_ppo_metrics = {"train": {}, "eval": {}}
        trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        trainer.num_iterations = 3
        trainer.args = SimpleNamespace(
            gradient_accumulation_steps=2,
            steps_per_generation=2,
            num_iterations=3,
            critic_updates_before_actor=2,
            recompute_gae_after_critic=True,
            critic_warmup_steps=0,
            critic_warmup_min_ev=None,
            critic_warmup_max_steps=0,
            defer_metric_syncs=True,
        )
        trainer._buffered_inputs = [
            {"mb": 0, "completion_mask": torch.ones(2, 3, dtype=torch.long)},
            {"mb": 1, "completion_mask": torch.ones(2, 7, dtype=torch.long)},
        ]
        trainer._prepare_inputs = lambda x: trainer._buffered_inputs[trainer._step % 2]
        trainer.compute_loss_context_manager = lambda: nullcontext()
        trainer._step_normalizer_cache = None

        seen_normalizers: list[float] = []

        def _fake_recompute():
            events.append(f"recompute@{trainer._step}")

        def _fake_actor(model, inputs, token_normalizer=None):
            events.append(f"actor@{trainer._step}")
            if token_normalizer is not None:
                seen_normalizers.append(float(token_normalizer.item()))
            return torch.tensor(1.0, requires_grad=True)

        def _fake_critic(model, inputs, token_normalizer=None):
            events.append(f"critic@{trainer._step}")
            if token_normalizer is not None:
                seen_normalizers.append(float(token_normalizer.item()))
            return torch.tensor(1.0, requires_grad=True)

        trainer._recompute_buffered_gae = _fake_recompute
        trainer._compute_actor_loss = _fake_actor
        trainer._compute_critic_loss = _fake_critic

        # 3 iterations x 2 micro-batches = 6 micro-steps for 1 rollout cycle
        for _ in range(6):
            trainer.training_step(trainer.model, {})

        self.assertEqual(
            events,
            [
                "critic@0",
                "critic@1",
                "critic@2",
                "critic@3",
                "recompute@4",
                "actor@4",
                "actor@5",
            ],
        )
        # Mean valid tokens across mb0 (6) and mb1 (14) is (6 + 14) / 2 = 10.0
        self.assertEqual(seen_normalizers, [10.0] * 6)

    def test_global_token_normalization_matches_full_batch_loss_and_grads(self) -> None:
        from dual_lora_ppo.gae import compute_ppo_policy_loss, compute_ppo_value_loss

        torch.manual_seed(7)
        # Two very unequal length-sorted micro-batches: 2x3 (6 valid tok) vs 2x10 (20 valid tok).
        logps_full = torch.randn(4, 10, requires_grad=True)
        old_logps_full = logps_full.detach() + 0.05 * torch.randn(4, 10)
        ref_logps_full = logps_full.detach() - 0.05 * torch.randn(4, 10)
        adv_full = torch.randn(4, 10)
        mask_full = torch.zeros(4, 10)
        mask_full[0:2, :3] = 1.0  # short micro-batch: 6 tokens
        mask_full[2:4, :10] = 1.0  # long micro-batch: 20 tokens

        # Exact full-batch policy loss & grad
        full_loss, _ = compute_ppo_policy_loss(
            logps_full, old_logps_full, adv_full, mask_full, ref_per_token_logps=ref_logps_full, beta=0.01
        )
        full_loss.backward()
        full_grad = logps_full.grad.clone()

        # Accumulated 2-microbatch policy loss with global token normalizer = (6 + 20) / 2 = 13.0
        logps_mb = logps_full.detach().clone().requires_grad_(True)
        normalizer = mask_full.sum() / 2.0
        l0, s0 = compute_ppo_policy_loss(
            logps_mb[0:2, :3], old_logps_full[0:2, :3], adv_full[0:2, :3], mask_full[0:2, :3],
            ref_per_token_logps=ref_logps_full[0:2, :3], beta=0.01, normalizer=normalizer,
        )
        l1, s1 = compute_ppo_policy_loss(
            logps_mb[2:4, :10], old_logps_full[2:4, :10], adv_full[2:4, :10], mask_full[2:4, :10],
            ref_per_token_logps=ref_logps_full[2:4, :10], beta=0.01, normalizer=normalizer,
        )
        ((l0 + l1) / 2.0).backward()
        self.assertAlmostEqual(float(((l0 + l1) / 2.0).item()), float(full_loss.item()), places=5)
        self.assertTrue(torch.allclose(logps_mb.grad, full_grad, atol=1e-5, rtol=1e-5))
        self.assertTrue(0.0 <= s0["clip_frac"] <= 1.0 and 0.0 <= s1["clip_frac"] <= 1.0)

        # Same exact equivalence for value loss
        vals_full = torch.randn(4, 10, requires_grad=True)
        old_vals_full = vals_full.detach() + 0.1 * torch.randn(4, 10)
        rets_full = torch.randn(4, 10)
        v_full, _ = compute_ppo_value_loss(vals_full, old_vals_full, rets_full, mask_full, cliprange_value=0.2)
        v_full.backward()
        v_full_grad = vals_full.grad.clone()

        vals_mb = vals_full.detach().clone().requires_grad_(True)
        vl0, vs0 = compute_ppo_value_loss(
            vals_mb[0:2, :3], old_vals_full[0:2, :3], rets_full[0:2, :3], mask_full[0:2, :3],
            cliprange_value=0.2, normalizer=normalizer,
        )
        vl1, vs1 = compute_ppo_value_loss(
            vals_mb[2:4, :10], old_vals_full[2:4, :10], rets_full[2:4, :10], mask_full[2:4, :10],
            cliprange_value=0.2, normalizer=normalizer,
        )
        ((vl0 + vl1) / 2.0).backward()
        self.assertAlmostEqual(float(((vl0 + vl1) / 2.0).item()), float(v_full.item()), places=5)
        self.assertTrue(torch.allclose(vals_mb.grad, v_full_grad, atol=1e-5, rtol=1e-5))
        self.assertTrue(0.0 <= vs0["value_clip_frac"] <= 1.0 and 0.0 <= vs1["value_clip_frac"] <= 1.0)

    def test_lora_effective_and_stable_rank_exact_qr_and_callback(self) -> None:
        from types import SimpleNamespace
        from dual_lora_ppo.metrics import (
            LoRARankCallback,
            compute_effective_and_stable_rank,
            compute_peft_lora_rank_metrics,
            lora_singular_values,
        )

        torch.manual_seed(0)
        # Verify QR shortcut matches full dense SVD(B @ A) to 1e-4
        a = torch.randn(8, 64)
        b = torch.randn(48, 8)
        s_qr = lora_singular_values(a, b)
        s_dense = torch.linalg.svdvals(b @ a)[:8]
        self.assertTrue(torch.allclose(s_qr, s_dense, atol=1e-4, rtol=1e-4))

        # Zero update -> (0, 0); NaN singular values -> (nan, nan)
        self.assertEqual(compute_effective_and_stable_rank(torch.zeros(8)), (0.0, 0.0))
        er_nan, sr_nan = compute_effective_and_stable_rank(torch.tensor([float("nan"), 1.0]))
        self.assertTrue(er_nan != er_nan and sr_nan != sr_nan)
        # Rank-1 update -> (1.0, 1.0)
        er1, sr1 = compute_effective_and_stable_rank(torch.tensor([5.0, 0.0, 0.0, 0.0]))
        self.assertAlmostEqual(er1, 1.0, places=5)
        self.assertAlmostEqual(sr1, 1.0, places=5)
        # Flat rank-4 spectrum -> (4.0, 4.0)
        er4, sr4 = compute_effective_and_stable_rank(torch.tensor([2.0, 2.0, 2.0, 2.0, 0.0, 0.0]))
        self.assertAlmostEqual(er4, 4.0, places=4)
        self.assertAlmostEqual(sr4, 4.0, places=4)
        # Decaying spectrum -> 1 < stable_rank <= effective_rank < 4
        erd, srd = compute_effective_and_stable_rank(torch.tensor([4.0, 2.0, 1.0, 0.5]))
        self.assertTrue(1.0 < srd <= erd < 4.0)

        # Mock dual-LoRA module + callback
        class _MockDualLoraLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scaling = {"default": 2.0, "critic": 0.5}
                self.lora_A = torch.nn.ModuleDict(
                    {"default": torch.nn.Linear(32, 4, bias=False), "critic": torch.nn.Linear(32, 4, bias=False)}
                )
                self.lora_B = torch.nn.ModuleDict(
                    {"default": torch.nn.Linear(4, 24, bias=False), "critic": torch.nn.Linear(4, 24, bias=False)}
                )

        model = _MockDualLoraLayer()
        metrics = compute_peft_lora_rank_metrics(model, adapter_aliases={"default": "actor", "critic": "critic"})
        for key in (
            "rank/actor_effective_rank",
            "rank/actor_stable_rank",
            "rank/actor_effective_rank_ratio",
            "rank/actor_stable_rank_ratio",
            "rank/actor_fro_norm",
            "rank/actor_fro_norm_total",
            "rank/critic_effective_rank",
            "rank/critic_stable_rank",
            "rank/critic_fro_norm",
            "rank/critic_fro_norm_total",
        ):
            self.assertIn(key, metrics)
            self.assertGreater(metrics[key], 0.0)

        expected_actor_fro = float(
            (2.0 * (model.lora_B["default"].weight @ model.lora_A["default"].weight)).norm("fro").item()
        )
        self.assertAlmostEqual(metrics["rank/actor_fro_norm"], expected_actor_fro, places=4)
        self.assertAlmostEqual(metrics["rank/actor_fro_norm_total"], expected_actor_fro, places=4)

        cb = LoRARankCallback(adapter_aliases={"default": "actor", "critic": "critic"})
        logs: dict[str, float] = {"loss": 0.5}
        cb.on_log(None, SimpleNamespace(is_world_process_zero=True), None, model=model, logs=logs)
        self.assertIn("rank/actor_effective_rank", logs)
        self.assertIn("rank/critic_stable_rank", logs)

        summary_logs: dict[str, float] = {"train_runtime": 123.0}
        cb.on_log(None, SimpleNamespace(is_world_process_zero=True), None, model=model, logs=summary_logs)
        self.assertNotIn("rank/actor_effective_rank", summary_logs)

    def test_dapo_overlong_penalty_soft_ramp_and_hard_cap(self) -> None:
        from dual_lora_ppo.gae import compute_overlong_penalty

        # Lengths: 4 (under buffer), 8 (at soft_start=8), 10 (midpoint), 12 (max_len=12)
        mask = torch.zeros(4, 12)
        mask[0, :4] = 1.0
        mask[1, :8] = 1.0
        mask[2, :10] = 1.0
        mask[3, :12] = 1.0

        soft = compute_overlong_penalty(mask, max_completion_length=12, buffer_len=4, max_penalty=0.5)
        self.assertTrue(torch.allclose(soft, torch.tensor([0.0, 0.0, -0.25, -0.5]), atol=1e-6))

        hard = compute_overlong_penalty(mask, max_completion_length=12, buffer_len=0, max_penalty=0.5)
        self.assertTrue(torch.allclose(hard, torch.tensor([0.0, 0.0, 0.0, -0.5]), atol=1e-6))

        off = compute_overlong_penalty(mask, max_completion_length=12, buffer_len=4, max_penalty=0.0)
        self.assertTrue(torch.allclose(off, torch.zeros(4)))

    def test_two_hot_encode_exact_expectation_uniform_and_symlog(self) -> None:
        from dual_lora_ppo.value_head import build_value_support, symexp, symlog, two_hot_encode

        xs = torch.tensor([-10.0, -1.5, 0.0, 0.25, 3.7, 20.0])
        self.assertTrue(torch.allclose(symexp(symlog(xs)), xs, atol=1e-5, rtol=1e-5))

        for use_symlog in (False, True):
            support = build_value_support(num_bins=21, v_min=-1.0, v_max=2.0, use_symlog=use_symlog)
            self.assertEqual(tuple(support.shape), (21,))
            self.assertAlmostEqual(float(support[0].item()), -1.0, places=6)
            self.assertAlmostEqual(float(support[-1].item()), 2.0, places=6)
            self.assertTrue((support[1:] > support[:-1]).all())

            # Test OOB low, left endpoint, exact interior atom, interior fractions, right endpoint, OOB high
            targets = torch.tensor([[-5.0, -1.0, float(support[7].item()), 0.1, 1.1, 2.0, 9.0]])
            probs = two_hot_encode(targets, support)
            self.assertEqual(tuple(probs.shape), (1, 7, 21))
            self.assertTrue((probs >= 0.0).all())
            self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(1, 7), atol=1e-6))
            self.assertTrue(((probs > 0.0).sum(dim=-1) <= 2).all())

            expected = (probs * support).sum(dim=-1)
            self.assertTrue(torch.allclose(expected, targets.clamp(-1.0, 2.0), atol=1e-5))

            # Bimodal RLVR mixture (50% 0.1, 50% 1.1) must remain strictly unbiased (E = 0.6)
            mixture = 0.5 * two_hot_encode(torch.tensor(0.1), support) + 0.5 * two_hot_encode(
                torch.tensor(1.1), support
            )
            self.assertAlmostEqual(float((mixture * support).sum().item()), 0.6, places=5)

    def test_distributional_value_head_fp32_zero_init_and_roundtrip(self) -> None:
        import tempfile
        from dual_lora_ppo.value_head import DistributionalValueHead, ValueHead, load_value_head

        head_zero = DistributionalValueHead(
            hidden_size=16, num_bins=11, v_min=-1.0, v_max=2.0, use_symlog=False, init_std=0.0
        )
        h = torch.randn(2, 5, 16, dtype=torch.bfloat16)
        logits = head_zero.forward_logits(h)
        vals = head_zero(h)
        self.assertEqual(tuple(logits.shape), (2, 5, 11))
        self.assertEqual(tuple(vals.shape), (2, 5))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertEqual(vals.dtype, torch.float32)
        self.assertTrue(torch.allclose(vals, torch.full((2, 5), 0.5), atol=1e-5))

        head = DistributionalValueHead(
            hidden_size=16, num_bins=21, v_min=-1.0, v_max=2.0, use_symlog=True, init_std=0.02
        )
        self.assertTrue(torch.allclose(head.forward_logits(h), head.forward_logits(h, fast_cast=False), atol=1e-2))
        self.assertTrue(torch.allclose(head(h), head(h, fast_cast=False), atol=1e-2))

        with tempfile.TemporaryDirectory() as tmp:
            head.save_pretrained(tmp)
            loaded_direct = DistributionalValueHead.from_pretrained(tmp)
            loaded_auto = load_value_head(tmp)
            self.assertIsInstance(loaded_auto, DistributionalValueHead)
            self.assertTrue(torch.allclose(head.support, loaded_direct.support))
            self.assertTrue(torch.allclose(head(h), loaded_direct(h)))
            self.assertTrue(torch.allclose(head(h), loaded_auto(h)))
            with self.assertRaises(ValueError):
                ValueHead.from_pretrained(tmp)

        # Legacy scalar checkpoint without head_type key still loads via load_value_head()
        with tempfile.TemporaryDirectory() as tmp:
            scalar = ValueHead(hidden_size=16, init_std=0.01)
            torch.save(
                {"hidden_size": 16, "state_dict": scalar.state_dict()},
                Path(tmp) / "value_head.pt",
            )
            loaded_legacy = load_value_head(tmp)
            self.assertIsInstance(loaded_legacy, ValueHead)
            self.assertTrue(torch.allclose(scalar(h), loaded_legacy(h)))

    def test_two_hot_value_loss_matches_dense_ce_gtn_and_masks_padding(self) -> None:
        from dual_lora_ppo.gae import compute_two_hot_value_loss
        from dual_lora_ppo.value_head import build_value_support, two_hot_encode

        torch.manual_seed(11)
        support = build_value_support(num_bins=15, v_min=-1.0, v_max=2.0, use_symlog=False)

        # Verify exact equivalence with dense two-hot cross-entropy + padding NaN/Inf/extreme spread safety
        logits = torch.randn(2, 4, 15, requires_grad=True)
        with torch.no_grad():
            logits[0, 3, 0] = 2e38
            logits[0, 3, 1] = -2e38
            logits[1, 2, 0] = float("nan")
            logits[1, 3, 0] = float("inf")
        returns = torch.tensor([[0.1, 1.1, 2.5, float("nan")], [-0.5, 0.6, float("inf"), 1e20]])
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])

        loss, vals, stats = compute_two_hot_value_loss(logits, support, returns, mask)
        clean_logits = torch.where(mask.bool().unsqueeze(-1), logits.float(), 0.0)
        clean_returns = torch.where(mask.bool(), returns.float(), 0.0)
        dense_targets = two_hot_encode(clean_returns, support)
        dense_ce = -(dense_targets * torch.log_softmax(clean_logits, dim=-1)).sum(dim=-1)
        expected_loss = (dense_ce * mask).sum() / mask.sum()
        self.assertTrue(torch.allclose(loss, expected_loss, atol=1e-6))
        self.assertEqual(tuple(vals.shape), (2, 4))
        self.assertFalse(vals.requires_grad)
        self.assertEqual(float(vals[0, 3].item()), 0.0)
        self.assertEqual(float(vals[1, 2].item()), 0.0)

        # Only 1 of 5 valid tokens (2.5) is OOB; masked NaN/Inf/1e20 must NOT count as OOB or NaN stats
        self.assertAlmostEqual(stats["value_oob_frac"], 0.2, places=6)
        self.assertGreater(stats["value_entropy"], 0.0)
        self.assertGreaterEqual(stats["value_std"], 0.0)
        for v in stats.values():
            self.assertTrue(torch.isfinite(torch.tensor(v)))

        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.all(logits.grad[0, 3] == 0.0))
        self.assertTrue(torch.all(logits.grad[1, 2:] == 0.0))

        # Cancellation-free value_std on sharp distribution over large shifted support [100, 102]
        shifted_support = build_value_support(num_bins=11, v_min=100.0, v_max=102.0)
        sharp_logits = torch.full((1, 2, 11), -100.0)
        sharp_logits[:, :, 5] = 0.0  # concentrated on atom 101.0
        _, sharp_vals, sharp_stats = compute_two_hot_value_loss(
            sharp_logits, shifted_support, torch.full((1, 2), 101.0), torch.ones(1, 2)
        )
        self.assertTrue(torch.allclose(sharp_vals, torch.full((1, 2), 101.0), atol=1e-5))
        self.assertLess(sharp_stats["value_std"], 1e-6)

        # Edge cases: K=2, non-contiguous support/returns, all-zero mask, and shape mismatch validation
        support_k2 = build_value_support(num_bins=2, v_min=0.0, v_max=1.0)
        l_k2 = torch.zeros(2, 3, 2, requires_grad=True)
        r_noncontig = torch.tensor([[0.0, 0.5, 1.0], [0.25, 0.75, 1.0]]).t().t()
        loss_k2, vals_k2, _ = compute_two_hot_value_loss(l_k2, support_k2[::1], r_noncontig, torch.ones(2, 3))
        self.assertTrue(torch.isfinite(loss_k2))
        self.assertTrue(torch.allclose(vals_k2, torch.full((2, 3), 0.5), atol=1e-6))

        l_empty = torch.randn(2, 3, 2, requires_grad=True)
        loss_empty, _, stats_empty = compute_two_hot_value_loss(
            l_empty, support_k2, torch.zeros(2, 3), torch.zeros(2, 3)
        )
        self.assertEqual(float(loss_empty.item()), 0.0)
        self.assertEqual(stats_empty["explained_variance"], 0.0)
        loss_empty.backward()
        self.assertTrue(torch.all(l_empty.grad == 0.0))

        with self.assertRaises(ValueError):
            compute_two_hot_value_loss(torch.zeros(2, 4, 15), support, torch.zeros(2, 1), torch.ones(2, 4))
        with self.assertRaises(ValueError):
            compute_two_hot_value_loss(torch.zeros(2, 4, 10), support, torch.zeros(2, 4), torch.ones(2, 4))

        # Deferred metric syncs return detached scalar tensors
        _, _, stats_deferred = compute_two_hot_value_loss(
            logits.detach().requires_grad_(True), support, returns, mask, sync_metrics=False
        )
        for v in stats_deferred.values():
            self.assertIsInstance(v, torch.Tensor)
            self.assertFalse(v.requires_grad)

        # Global token normalization matches full-batch loss and gradients across unequal micro-batches
        logits_full = torch.randn(4, 10, 15, requires_grad=True)
        rets_full = torch.empty(4, 10).uniform_(-0.5, 1.5)
        mask_full = torch.zeros(4, 10)
        mask_full[0:2, :3] = 1.0  # 6 valid tokens
        mask_full[2:4, :10] = 1.0  # 20 valid tokens

        full_loss, _, _ = compute_two_hot_value_loss(logits_full, support, rets_full, mask_full)
        full_loss.backward()
        full_grad = logits_full.grad.clone()

        logits_mb = logits_full.detach().clone().requires_grad_(True)
        normalizer = mask_full.sum() / 2.0
        l0, _, _ = compute_two_hot_value_loss(
            logits_mb[0:2, :3], support, rets_full[0:2, :3], mask_full[0:2, :3], normalizer=normalizer
        )
        l1, _, _ = compute_two_hot_value_loss(
            logits_mb[2:4, :10], support, rets_full[2:4, :10], mask_full[2:4, :10], normalizer=normalizer
        )
        ((l0 + l1) / 2.0).backward()
        self.assertAlmostEqual(float(((l0 + l1) / 2.0).item()), float(full_loss.item()), places=5)
        self.assertTrue(torch.allclose(logits_mb.grad, full_grad, atol=1e-5, rtol=1e-5))

    def test_trainer_distributional_critic_forward_loss_and_metrics(self) -> None:
        from collections import defaultdict
        from contextlib import contextmanager
        from types import SimpleNamespace
        from dual_lora_ppo.trainer import DualLoRAPPOTrainer
        from dual_lora_ppo.value_head import DistributionalValueHead

        class _FakeAccelerator:
            def unwrap_model(self, m):
                return m

            @contextmanager
            def autocast(self):
                yield

        class _FakeTrunk(torch.nn.Module):
            def forward(self, input_ids, attention_mask, use_cache=False):
                b, t = input_ids.shape
                return SimpleNamespace(last_hidden_state=torch.randn(b, t, 16, dtype=torch.bfloat16))

        class _FakeModel:
            training = True

            def __init__(self):
                self._base = SimpleNamespace(model=_FakeTrunk())

            def get_base_model(self):
                return self._base

        trainer = object.__new__(DualLoRAPPOTrainer)
        trainer.accelerator = _FakeAccelerator()
        trainer.value_head = DistributionalValueHead(
            hidden_size=16, num_bins=21, v_min=-1.0, v_max=2.0, init_std=0.01
        )
        trainer._pending_ppo_metrics = {"train": {}, "eval": {}}
        trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        trainer._critic_ev_moments = None
        trainer.args = SimpleNamespace(vf_coef=0.5, defer_metric_syncs=False)

        model = _FakeModel()
        input_ids = torch.randint(0, 100, (4, 10))
        attention_mask = torch.tensor(
            [
                [0, 1, 1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            ]
        )

        # Verify both scalar expected values (2D) and logits (3D) work with length-sorted chunking
        for sort_by_length in (False, True):
            vals = trainer._get_per_token_values(
                model, input_ids, attention_mask, logits_to_keep=6, batch_size=2, sort_by_length=sort_by_length
            )
            logits = trainer._get_per_token_values(
                model,
                input_ids,
                attention_mask,
                logits_to_keep=6,
                batch_size=2,
                sort_by_length=sort_by_length,
                return_logits=True,
            )
            self.assertEqual(tuple(vals.shape), (4, 6))
            self.assertEqual(tuple(logits.shape), (4, 6, 21))

        # Verify _compute_critic_loss computes two-hot CE, logs distributional metrics, updates EV moments & grads
        inputs = {
            "prompt_ids": input_ids[:, :4],
            "prompt_mask": attention_mask[:, :4],
            "completion_ids": input_ids[:, 4:],
            "completion_mask": attention_mask[:, 4:],
            "returns": torch.tensor(
                [
                    [1.1, 1.1, 1.1, 0.0, 0.0, 0.0],
                    [0.1, 0.1, 0.1, 0.1, 0.1, 0.0],
                    [1.1, 1.1, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ]
            ),
            "old_values": torch.zeros(4, 6),
        }
        loss = trainer._compute_critic_loss(model, inputs)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(trainer.value_head.summary.weight.grad)
        self.assertGreater(float(trainer.value_head.summary.weight.grad.norm().item()), 0.0)
        self.assertIsNotNone(trainer._critic_ev_moments)
        for key in (
            "ppo/value_loss",
            "ppo/explained_variance",
            "ppo/value_mse",
            "ppo/value_entropy",
            "ppo/value_std",
            "ppo/value_oob_frac",
        ):
            self.assertIn(key, trainer._metrics["train"])

        # NaN _last_critic_ev must NOT exit critic warmup early
        trainer._critic_warmup_done = False
        trainer._last_critic_ev = float("nan")
        trainer.state = SimpleNamespace(global_step=20)
        trainer.args = SimpleNamespace(
            critic_warmup_steps=15, critic_warmup_min_ev=0.25, critic_warmup_max_steps=35
        )
        self.assertTrue(trainer._is_in_critic_warmup())
        self.assertFalse(trainer._critic_warmup_done)

        # Checkpoint resume must reject mismatched distributional support metadata (same num_bins, diff v_max)
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_head = DistributionalValueHead(hidden_size=16, num_bins=21, v_min=-1.0, v_max=1.5)
            ckpt_head.save_pretrained(tmp)
            self.assertNotEqual(ckpt_head._checkpoint_config(), trainer.value_head._checkpoint_config())

    def test_p0_deferred_old_logps_and_length_sorted_ref_scoring(self) -> None:
        from types import SimpleNamespace
        from dual_lora_ppo.trainer import DualLoRAPPOTrainer, FastGRPOTrainer, FastRolloutScoringMixin

        # 1. Verify P0.2 length-sorted chunking in FastRolloutScoringMixin matches padded scoring exactly
        seen_shapes: list[tuple[int, int, int]] = []

        class _FakeBaseGRPO:
            def _get_per_token_logps_and_entropies(
                self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, compute_entropy=False, **kwargs
            ):
                seen_shapes.append((int(input_ids.size(0)), int(input_ids.size(1)), int(logits_to_keep)))
                # Causal-position-invariant per-token logp function (depends only on token id & mask)
                comp_ids = input_ids[:, -logits_to_keep:].float()
                comp_mask = attention_mask[:, -logits_to_keep:].float()
                logps = -(comp_ids * 0.01 + 0.5) * comp_mask
                ent = (comp_ids * 0.005 + 0.1) * comp_mask if compute_entropy else None
                return logps, ent, None

        class _TestScorer(FastRolloutScoringMixin, _FakeBaseGRPO):
            pass

        scorer = _TestScorer()
        scorer.args = SimpleNamespace(
            sort_scoring_by_length=True,
            scoring_batch_size=2,
            defer_old_logps=True,
            kl_in_reward=False,
            steps_per_generation=4,
            gradient_accumulation_steps=4,
        )
        scorer.model = SimpleNamespace(training=True)
        scorer._has_lora_dropout = False
        scorer.num_iterations = 2

        input_ids = torch.randint(1, 50, (4, 12))
        # Left-padded prompts (len 4) + variable-length right-padded completions (len 8: active 2, 7, 3, 8)
        attention_mask = torch.tensor(
            [
                [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],  # p=2, c=2
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],  # p=4, c=7
                [0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],  # p=3, c=3
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],  # p=4, c=8
            ]
        )
        ref_logps, _, _ = _FakeBaseGRPO._get_per_token_logps_and_entropies(
            scorer, scorer.model, input_ids, attention_mask, logits_to_keep=8, batch_size=4
        )
        seen_shapes.clear()

        with scorer._rollout_scoring_context() as deferred:
            self.assertTrue(deferred)
            self.assertEqual(scorer.num_iterations, 1)  # temporarily 1 so TRL skips old_logps pass
            sorted_logps, sorted_ent, aux = scorer._get_per_token_logps_and_entropies(
                scorer.model, input_ids, attention_mask, logits_to_keep=8, batch_size=4, compute_entropy=False, compute_aux_loss=False
            )
        self.assertEqual(scorer.num_iterations, 2)  # cleanly restored
        self.assertIsNone(sorted_ent)
        self.assertIsNone(aux)
        # First chunk (rows 0,2) trimmed to p_start=1, c_max=3 -> seq_len=6, keep=3!
        self.assertEqual(seen_shapes[0], (2, 6, 3))
        self.assertEqual(seen_shapes[1], (2, 12, 8))
        comp_mask = attention_mask[:, 4:].bool()
        self.assertTrue(torch.allclose(sorted_logps[comp_mask], ref_logps[comp_mask]))

        # 2. Verify P0.1 guards disable defer_old_logps when unsafe
        scorer.args.kl_in_reward = True
        self.assertFalse(scorer._can_defer_old_logps())
        scorer.args.kl_in_reward = False
        scorer._has_lora_dropout = True
        self.assertFalse(scorer._can_defer_old_logps())
        scorer._has_lora_dropout = False
        scorer.args.steps_per_generation = 8
        scorer.args.gradient_accumulation_steps = 4
        self.assertFalse(scorer._can_defer_old_logps())
        scorer.args.steps_per_generation = 4
        self.assertTrue(scorer._can_defer_old_logps())

        # 3. Verify P0.1 caches iter-0 per_token_logps.detach() and reuses on iter 1 (PPO & GRPO)
        ppo = DualLoRAPPOTrainer.__new__(DualLoRAPPOTrainer)
        ppo.args = SimpleNamespace(
            defer_old_logps=True,
            kl_in_reward=False,
            beta=0.0,
            epsilon=0.2,
            epsilon_high=None,
            defer_metric_syncs=False,
            steps_per_generation=4,
            gradient_accumulation_steps=4,
        )
        ppo._has_lora_dropout = False
        ppo.num_iterations = 2
        ppo._metrics = {"train": {"ppo/policy_loss": [], "ppo/clip_frac": [], "ppo/approx_kl": []}}
        ppo._pending_ppo_metrics = {"train": {}, "eval": {}}

        call_num = {"n": 0}

        def _fake_logps_compat(model, ids, mask, keep):
            call_num["n"] += 1
            base = torch.full((ids.size(0), keep), -1.0 if call_num["n"] == 1 else -1.5, requires_grad=True)
            return base

        ppo._compute_logps_compat = _fake_logps_compat
        mb = {
            "prompt_ids": input_ids[:, :4],
            "prompt_mask": attention_mask[:, :4],
            "completion_ids": input_ids[:, 4:],
            "completion_mask": attention_mask[:, 4:],
            "advantages": torch.ones(4, 8),
        }
        fake_model = SimpleNamespace(training=True)
        # Iter 0: old_per_token_logps absent -> cached from iter-0 per_token_logps.detach(), approx_kl == 0
        ppo._compute_actor_loss(fake_model, mb)
        self.assertIn("old_per_token_logps", mb)
        self.assertFalse(mb["old_per_token_logps"].requires_grad)
        self.assertAlmostEqual(ppo._metrics["train"]["ppo/approx_kl"][-1], 0.0, places=6)
        # Iter 1: reuses cached old_per_token_logps -> exact Schulman k3 approx_kl = exp(-0.5) - 1 + 0.5 ~= 0.10653
        import math

        ppo._compute_actor_loss(fake_model, mb)
        self.assertAlmostEqual(ppo._metrics["train"]["ppo/approx_kl"][-1], math.exp(-0.5) - 1.0 + 0.5, places=5)

        # Verify FastGRPOTrainer._compute_loss caches old_per_token_logps into mb via _get_per_token_logps_and_entropies
        class _FakeGRPOLossBase(_FakeBaseGRPO):
            def _compute_loss(self, model, inputs):
                ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
                mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
                lp, _, _ = self._get_per_token_logps_and_entropies(model, ids, mask, inputs["completion_ids"].size(1))
                return -lp.mean()

        class _TestFastGRPO(FastGRPOTrainer, _FakeGRPOLossBase):
            pass

        # Bypass GRPOTrainer._compute_loss in MRO by putting _FakeGRPOLossBase right after FastGRPOTrainer
        _TestFastGRPO = type("_TestFastGRPO", (FastRolloutScoringMixin, _FakeGRPOLossBase), {})
        grpo = _TestFastGRPO()
        grpo.args = scorer.args
        grpo._has_lora_dropout = False
        grpo.num_iterations = 2
        mb_grpo = {
            "prompt_ids": input_ids[:, :4],
            "prompt_mask": attention_mask[:, :4],
            "completion_ids": input_ids[:, 4:],
            "completion_mask": attention_mask[:, 4:],
        }
        grpo._old_logps_cache_target = mb_grpo
        grpo._compute_loss(fake_model, mb_grpo)
        self.assertIn("old_per_token_logps", mb_grpo)
        self.assertEqual(tuple(mb_grpo["old_per_token_logps"].shape), (4, 8))
        self.assertIsNone(grpo._old_logps_cache_target)

    def test_p2_fast_adapter_switch_and_autocast_bf16_lora(self) -> None:
        from types import SimpleNamespace
        from dual_lora_ppo.trainer import (
            DualLoRAPPOTrainer,
            apply_liger_block_kernels_for_model,
            enable_autocast_bf16_lora,
        )

        # 1. Verify _fast_set_adapter updates cached tuner layers & base_model._active_adapter
        class _FakeLoRALayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 2, bias=False), "critic": torch.nn.Linear(4, 2, bias=False)})
                self._active_adapter = ["default"]

            def _cast_input_dtype(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
                return x.to(dtype)

        layer = _FakeLoRALayer()
        fake_unwrapped = SimpleNamespace(base_model=SimpleNamespace(_active_adapter="default"))
        ppo = DualLoRAPPOTrainer.__new__(DualLoRAPPOTrainer)
        ppo.actor_adapter_name = "default"
        ppo.critic_adapter_name = "critic"
        ppo._tuner_layers = [layer]
        ppo._adapter_name_lists = {"default": ["default"], "critic": ["critic"]}
        ppo._actor_params = list(layer.lora_A["default"].parameters())
        ppo._critic_params = list(layer.lora_A["critic"].parameters())

        ppo._fast_set_adapter(fake_unwrapped, "critic")
        self.assertEqual(layer._active_adapter, ["critic"])
        self.assertEqual(fake_unwrapped.base_model._active_adapter, "critic")
        ppo._fast_set_adapter(fake_unwrapped, "default")
        self.assertEqual(layer._active_adapter, ["default"])
        self.assertEqual(fake_unwrapped.base_model._active_adapter, "default")

        # Simulate PEFT turning off critic requires_grad after sync_weights
        for p in ppo._critic_params:
            p.requires_grad_(False)
        ppo._ensure_adapter_grads_enabled()
        self.assertTrue(all(p.requires_grad for p in ppo._actor_params + ppo._critic_params))

        # 2. Verify enable_autocast_bf16_lora skips bf16->fp32 copy ONLY inside autocast
        patched = enable_autocast_bf16_lora(layer)
        self.assertEqual(patched, 1)
        # Idempotent second call
        self.assertEqual(enable_autocast_bf16_lora(layer), 0)

        dev_type = "cuda" if torch.cuda.is_available() else "cpu"
        x_bf16 = torch.randn(2, 4, dtype=torch.bfloat16, device=dev_type)
        # Outside autocast -> falls back to original fp32 cast
        self.assertEqual(layer._cast_input_dtype(x_bf16, torch.float32).dtype, torch.float32)
        # Inside CPU/CUDA bf16 autocast -> keeps bf16 (zero wasted copy)
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
            self.assertEqual(layer._cast_input_dtype(x_bf16, torch.float32).dtype, torch.bfloat16)
            # Non-fp32 target still delegates cleanly
            self.assertEqual(layer._cast_input_dtype(x_bf16, torch.float16).dtype, torch.float16)

        # 3. Verify apply_liger_block_kernels_for_model safely handles unknown model types
        self.assertFalse(apply_liger_block_kernels_for_model(SimpleNamespace(config=SimpleNamespace(model_type="nonexistent_arch"))))

    def test_attach_grpo_perf_args_preserves_overrides_and_defaults(self) -> None:
        from types import SimpleNamespace

        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from scripts.train import attach_grpo_perf_args

        args_default = attach_grpo_perf_args(SimpleNamespace(), {})
        self.assertIsNone(args_default.scoring_batch_size)
        self.assertTrue(args_default.sort_scoring_by_length)
        self.assertTrue(args_default.defer_old_logps)
        self.assertTrue(args_default.use_liger_block_kernels)
        self.assertTrue(args_default.fast_lora_autocast)

        args_custom = attach_grpo_perf_args(
            SimpleNamespace(),
            {
                "scoring_batch_size": 4,
                "sort_scoring_by_length": False,
                "defer_old_logps": False,
                "use_liger_block_kernels": False,
                "fast_lora_autocast": False,
            },
        )
        self.assertEqual(args_custom.scoring_batch_size, 4)
        self.assertFalse(args_custom.sort_scoring_by_length)
        self.assertFalse(args_custom.defer_old_logps)
        self.assertFalse(args_custom.use_liger_block_kernels)
        self.assertFalse(args_custom.fast_lora_autocast)

    def test_training_step_resume_preserves_trl_microstep_increment(self) -> None:
        """TRL >= 0.20 restores self._step inside _prepare_inputs() on resume; training_step must still increment it."""
        from contextlib import nullcontext
        from types import SimpleNamespace
        from dual_lora_ppo.trainer import DualLoRAPPOTrainer

        def _make_stub(global_step: int, ga: int, legacy_prepare_inc: bool = False):
            trainer = DualLoRAPPOTrainer.__new__(DualLoRAPPOTrainer)
            trainer.actor_adapter_name = "default"
            trainer.critic_adapter_name = "critic"
            trainer._step = 0
            trainer._buffered_inputs = None
            trainer._micro_in_step = 0
            trainer._needs_vhead_zero_grad = False
            trainer._pending_ppo_metrics = {"train": [], "eval": []}
            trainer.num_iterations = 1
            trainer.current_gradient_accumulation_steps = ga
            trainer.state = SimpleNamespace(global_step=global_step)
            trainer.args = SimpleNamespace(
                gradient_accumulation_steps=ga,
                steps_per_generation=ga,
                num_iterations=1,
                ignore_data_skip=False,
                critic_num_minibatches=1,
                critic_updates_before_actor=0,
                critic_warmup_steps=0,
                critic_warmup_max_steps=0,
                global_token_normalization=False,
            )
            trainer.value_head = torch.nn.Linear(4, 1)
            trainer.optimizer = SimpleNamespace()
            trainer.accelerator = SimpleNamespace(
                device=torch.device("cpu"),
                gradient_accumulation_steps=ga,
                sync_gradients=False,
                unwrap_model=lambda m: m,
                backward=lambda loss: None,
            )
            trainer.compute_loss_context_manager = lambda: nullcontext()
            trainer._fast_set_adapter = lambda m, name: None
            trainer._use_critic_adapter = lambda m: nullcontext()
            trainer._is_in_critic_warmup = lambda: False
            trainer._record_ppo_metric = lambda *a, **kw: None
            trainer._flush_pending_ppo_metrics = lambda *a, **kw: None
            trainer._compute_actor_loss = lambda m, inp, **kw: torch.zeros((), requires_grad=True)
            trainer._compute_critic_loss = lambda m, inp, **kw: torch.zeros((), requires_grad=True)

            gen_calls: list[int] = []

            def _prepare_inputs(batch):
                # Mirror TRL 1.20 GRPOTrainer._prepare_inputs resume restore + modulo generation trigger.
                if trainer._buffered_inputs is None and not trainer.args.ignore_data_skip:
                    trainer._step = trainer.state.global_step * trainer.args.gradient_accumulation_steps
                if trainer._step % ga == 0 or trainer._buffered_inputs is None:
                    gen_calls.append(trainer._step)
                    trainer._buffered_inputs = [{"micro": i} for i in range(ga)]
                out = trainer._buffered_inputs[trainer._step % ga]
                if legacy_prepare_inc:
                    trainer._step += 1
                return out

            trainer._prepare_inputs = _prepare_inputs
            return trainer, gen_calls

        model = torch.nn.Linear(4, 4)

        # Case 1: TRL 1.20 resume at global_step=150, ga=32 (normal resume)
        t1, gen1 = _make_stub(global_step=150, ga=32, legacy_prepare_inc=False)
        t1.training_step(model, {})
        self.assertEqual(t1._step, 4801)
        t1.training_step(model, {})
        self.assertEqual(t1._step, 4802)
        self.assertEqual(gen1, [4800])  # Must generate ONCE on microstep 0, NOT again on microstep 1!

        # Case 2: TRL 1.20 edge case global_step=1, ga=1 (restored step == 0 + 1)
        t2, gen2 = _make_stub(global_step=1, ga=1, legacy_prepare_inc=False)
        t2.training_step(model, {})
        self.assertEqual(t2._step, 2)
        self.assertEqual(gen2, [1])

        # Case 3: Legacy TRL (< 0.20) where _prepare_inputs itself increments _step (must not double-increment)
        t3, gen3 = _make_stub(global_step=150, ga=32, legacy_prepare_inc=True)
        t3.training_step(model, {})
        self.assertEqual(t3._step, 4801)
        t3.training_step(model, {})
        self.assertEqual(t3._step, 4802)
        self.assertEqual(gen3, [4800])


if __name__ == "__main__":
    unittest.main()
