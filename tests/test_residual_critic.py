"""Unit tests for stacked residual critic (`critic_residual_on_actor`: W_0 + sg(dW_actor) + dW_critic)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestResidualCriticAdapter(unittest.TestCase):
    def test_use_critic_adapter_sums_adapters_and_stops_actor_grad(self) -> None:
        from dual_lora_ppo.trainer import DualLoRAPPOTrainer

        class _FakeTuner(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base_proj = torch.nn.Linear(4, 4, bias=False)
                self.base_proj.weight.requires_grad_(False)
                self.adapters = torch.nn.ModuleDict(
                    {
                        "default": torch.nn.Linear(4, 4, bias=False),
                        "critic": torch.nn.Linear(4, 4, bias=False),
                    }
                )
                self.active_adapters: list[str] = ["default"]
                self.set_adapter_calls: list[object] = []

            def set_adapter(self, adapter_names):
                self.set_adapter_calls.append(adapter_names)
                names = [adapter_names] if isinstance(adapter_names, str) else list(adapter_names)
                self.active_adapters = names
                # Mirror PEFT BaseTuner.set_adapter: enables requires_grad on every active adapter.
                for name, mod in self.adapters.items():
                    for p in mod.parameters():
                        p.requires_grad_(name in names)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = self.base_proj(x)
                for name in self.active_adapters:
                    out = out + self.adapters[name](x)
                return out

        class _FakePeftModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base_model = _FakeTuner()
                self.peft_set_adapter_calls: list[str] = []

            def set_adapter(self, adapter_name: str) -> None:
                # Mirror PeftModel.set_adapter: only accepts a single str adapter name.
                if not isinstance(adapter_name, str):
                    raise TypeError(f"PeftModel.set_adapter expects str, got {type(adapter_name)}")
                self.peft_set_adapter_calls.append(adapter_name)
                self.base_model.set_adapter(adapter_name)

        torch.manual_seed(0)
        model = _FakePeftModel()
        trainer = DualLoRAPPOTrainer.__new__(DualLoRAPPOTrainer)
        trainer.actor_adapter_name = "default"
        trainer.critic_adapter_name = "critic"
        trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
        trainer._actor_params = list(model.base_model.adapters["default"].parameters())
        trainer._critic_params = list(model.base_model.adapters["critic"].parameters())
        trainer.args = SimpleNamespace(critic_residual_on_actor=True)

        x = torch.randn(3, 4)

        # Simulate Phase 1 actor backward populating actor grads.
        model.set_adapter("default")
        actor_loss = model.base_model(x).pow(2).mean()
        actor_loss.backward()
        actor_grad_phase1 = trainer._actor_params[0].grad.clone()
        self.assertGreater(float(actor_grad_phase1.abs().max().item()), 0.0)

        # Phase 2: residual critic forward sums base + default + critic, with zero grad leakage into actor.
        with trainer._use_critic_adapter(model):
            self.assertEqual(model.base_model.active_adapters, ["default", "critic"])
            self.assertFalse(trainer._actor_params[0].requires_grad)
            self.assertTrue(trainer._critic_params[0].requires_grad)

            y = model.base_model(x)
            expected = (
                model.base_model.base_proj(x)
                + model.base_model.adapters["default"](x)
                + model.base_model.adapters["critic"](x)
            )
            self.assertTrue(torch.allclose(y, expected, atol=1e-6))

            critic_loss = (y - 1.0).pow(2).mean()
            critic_loss.backward()

        # Actor grads must be bit-for-bit unchanged; critic grads populated; single actor adapter restored.
        self.assertTrue(torch.equal(trainer._actor_params[0].grad, actor_grad_phase1))
        self.assertIsNotNone(trainer._critic_params[0].grad)
        self.assertGreater(float(trainer._critic_params[0].grad.abs().max().item()), 0.0)
        self.assertEqual(model.base_model.active_adapters, ["default"])
        self.assertTrue(trainer._actor_params[0].requires_grad)
        self.assertEqual(model.peft_set_adapter_calls[-1], "default")

        # Default (critic_residual_on_actor=False) activates only critic adapter via PeftModel.set_adapter.
        trainer.args.critic_residual_on_actor = False
        with trainer._use_critic_adapter(model):
            self.assertEqual(model.base_model.active_adapters, ["critic"])
            self.assertEqual(model.peft_set_adapter_calls[-1], "critic")
        self.assertEqual(model.base_model.active_adapters, ["default"])

    def test_critic_num_minibatches_stratifies_steps_critic_twice_and_preserves_actor_grads(self) -> None:
        from contextlib import nullcontext

        from dual_lora_ppo.optim import MuonWithAuxAdam, build_muon_param_groups
        from dual_lora_ppo.trainer import DualLoRAPPOTrainer

        torch.manual_seed(42)

        class _FakeModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.actor_w = torch.nn.Parameter(torch.randn(4, 4) * 0.1)
                self.critic_w = torch.nn.Parameter(torch.randn(4, 4) * 0.1)
                self.active = "default"

            def set_adapter(self, name: str) -> None:
                self.active = name

        class _FakeVHead(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(1, 4) * 0.1)

        class _FakeAccelerator:
            def __init__(self, ga: int) -> None:
                self.gradient_accumulation_steps = ga
                self.device = torch.device("cpu")
                self.sync_gradients = False

            def unwrap_model(self, m):
                return m

            def backward(self, loss: torch.Tensor) -> None:
                (loss / float(self.gradient_accumulation_steps)).backward()

        model = _FakeModel()
        vhead = _FakeVHead()
        accel = _FakeAccelerator(ga=4)

        trainer = DualLoRAPPOTrainer.__new__(DualLoRAPPOTrainer)
        trainer.model = model
        trainer.value_head = vhead
        trainer.accelerator = accel
        trainer.actor_adapter_name = "default"
        trainer.critic_adapter_name = "critic"
        trainer._actor_params = [model.actor_w]
        trainer._critic_params = [model.critic_w]
        trainer._critic_param_group_indices = None
        trainer._stratified_buffer_id = None
        trainer._step_normalizer_cache = {}
        trainer._critic_ev_moments = None
        trainer._critic_warmup_done = True
        trainer._last_critic_ev = 0.5
        trainer._pending_ppo_metrics = {"train": {}, "eval": {}}
        trainer._metrics = {"train": {"ppo/in_critic_warmup": [], "ppo/critic_grad_norm": []}}
        trainer._step = 0
        trainer.num_iterations = 1
        trainer.state = SimpleNamespace(global_step=20)
        trainer.args = SimpleNamespace(
            gradient_accumulation_steps=4,
            steps_per_generation=4,
            num_iterations=1,
            critic_updates_before_actor=0,
            critic_num_minibatches=2,
            critic_residual_on_actor=False,
            global_token_normalization=True,
            max_grad_norm=10.0,
            defer_metric_syncs=False,
            critic_warmup_steps=0,
            critic_warmup_min_ev=None,
            critic_warmup_max_steps=0,
        )
        trainer.compute_loss_context_manager = nullcontext

        # Build hybrid Muon (actor) + AdamW (critic + vhead) optimizer
        pgs = build_muon_param_groups(
            [
                ([model.actor_w], 1e-2, 0.0, True),
                ([model.critic_w], 1e-2, 0.0, False),
                ([vhead.w], 2e-2, 0.0, False),
            ]
        )
        trainer.optimizer = MuonWithAuxAdam(pgs)

        # Length-sorted buffered micro-batches with lengths [1, 2, 3, 4]
        def _make_mb(n_tok: int, tag: int) -> dict[str, torch.Tensor]:
            mask = torch.zeros(1, 4)
            mask[0, :n_tok] = 1.0
            return {
                "completion_mask": mask,
                "x": torch.full((4, 4), float(tag)),
                "tag": tag,
            }

        buffered = [_make_mb(1, 0), _make_mb(2, 1), _make_mb(3, 2), _make_mb(4, 3)]
        trainer._buffered_inputs = buffered
        trainer._prepare_inputs = lambda inp: trainer._buffered_inputs[trainer._step % len(trainer._buffered_inputs)]

        seen_actor_tags: list[int] = []
        seen_critic_norms: list[float] = []

        def _fake_actor_loss(m, inp, token_normalizer=None):
            seen_actor_tags.append(int(inp["tag"]))
            # Per-token sum divided by normalizer -> full-step gradient should match global token mean
            tok_count = inp["completion_mask"].sum()
            return (m.actor_w * inp["x"]).sum() * (tok_count / token_normalizer)

        def _fake_critic_loss(m, inp, token_normalizer=None):
            seen_critic_norms.append(float(token_normalizer.item()))
            tok_count = inp["completion_mask"].sum()
            return ((m.critic_w * inp["x"]).sum() + (vhead.w.sum() * float(inp["tag"] + 1))) * (
                tok_count / token_normalizer
            )

        trainer._compute_actor_loss = _fake_actor_loss
        trainer._compute_critic_loss = _fake_critic_loss

        actor_w_init = model.actor_w.detach().clone()
        critic_w_init = model.critic_w.detach().clone()
        vhead_w_init = vhead.w.detach().clone()

        # Run micro-batches k=0, 1 (serpentine minibatch 0: tags [0, 3], lengths [1, 4], mean=2.5)
        trainer.training_step(model, {})
        self.assertTrue(torch.equal(model.critic_w, critic_w_init))
        self.assertTrue(torch.equal(model.actor_w, actor_w_init))

        trainer.training_step(model, {})
        # After k=1 (midpoint): critic stepped ONCE; actor weights UNCHANGED and actor grads STILL ACCUMULATED!
        self.assertFalse(torch.equal(model.critic_w, critic_w_init))
        self.assertFalse(torch.equal(vhead.w, vhead_w_init))
        self.assertTrue(torch.equal(model.actor_w, actor_w_init))
        self.assertIsNotNone(model.actor_w.grad)
        self.assertIsNone(model.critic_w.grad)
        self.assertIsNone(vhead.w.grad)
        critic_w_mid = model.critic_w.detach().clone()

        # Run micro-batches k=2, 3 (serpentine minibatch 1: tags [1, 2], lengths [2, 3], mean=2.5)
        trainer.training_step(model, {})
        accel.sync_gradients = True
        trainer.training_step(model, {})

        # Verify serpentine order [0, 3, 1, 2] and perfectly balanced token normalizers [2.5, 2.5, 2.5, 2.5]
        self.assertEqual(seen_actor_tags, [0, 3, 1, 2])
        self.assertEqual(seen_critic_norms, [2.5, 2.5, 2.5, 2.5])

        # Actor grad accumulated across ALL 4 micro-batches must equal exact global token-weighted average:
        # sum_{k} (tok_k * x_k) / sum_k tok_k = (1*0 + 2*1 + 3*2 + 4*3) / 10 = 20 / 10 = 2.0
        expected_actor_grad = torch.full_like(model.actor_w, 2.0)
        self.assertTrue(torch.allclose(model.actor_w.grad, expected_actor_grad, atol=1e-5))

        # Critic grad at end of k=3 must equal exact Minibatch 1 token-weighted average:
        # (2*1 + 3*2) / 5 = 8 / 5 = 1.6
        expected_critic_mb1_grad = torch.full_like(model.critic_w, 1.6)
        self.assertTrue(torch.allclose(model.critic_w.grad, expected_critic_mb1_grad, atol=1e-5))
        # Midpoint step happened, and end-of-step leaves weights at critic_w_mid for HF Trainer's final step
        self.assertTrue(torch.equal(model.critic_w, critic_w_mid))
        # Final HF Trainer optimizer.step() advances actor once and critic a 2nd time
        trainer.optimizer.step()
        # Simulate HF Trainer calling model.zero_grad() (which misses external self.value_head!)
        model.zero_grad(set_to_none=True)
        self.assertIsNotNone(vhead.w.grad)
        self.assertFalse(torch.equal(model.actor_w, actor_w_init))
        self.assertFalse(torch.equal(model.critic_w, critic_w_mid))
        # AdamW step counter on critic_w should be 2 (midpoint + final)
        self.assertEqual(trainer.optimizer.state[model.critic_w]["step"], 2)
        self.assertEqual(trainer.optimizer.state[vhead.w]["step"], 2)

        # Next outer step must clear stale vhead.w.grad BEFORE running backward (Bug A regression test)
        accel.sync_gradients = False
        trainer._buffered_inputs = [_make_mb(1, 0), _make_mb(2, 1), _make_mb(3, 2), _make_mb(4, 3)]
        trainer._stratified_buffer_id = None
        vhead_grads_seen: list[torch.Tensor] = []

        orig_critic = trainer._compute_critic_loss

        def _capture_vhead_grad(m, inp, token_normalizer=None):
            if vhead.w.grad is not None:
                vhead_grads_seen.append(vhead.w.grad.clone())
            return orig_critic(m, inp, token_normalizer=token_normalizer)

        trainer._compute_critic_loss = _capture_vhead_grad
        trainer.training_step(model, {})
        # Before k=0 backward of outer step 2, vhead.w.grad was cleared to None (nothing captured)
        self.assertEqual(len(vhead_grads_seen), 0)

    def test_critic_minibatch_edge_cases_max_grad_norm_partial_tail_and_group_indices(self) -> None:
        from contextlib import nullcontext

        from dual_lora_ppo.trainer import DualLoRAPPOTrainer

        torch.manual_seed(7)

        class _FakeModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.actor_w = torch.nn.Parameter(torch.randn(4, 4) * 0.1)
                self.critic_w = torch.nn.Parameter(torch.randn(4, 4) * 0.1)

            def set_adapter(self, name: str) -> None:
                pass

        class _FakeVHead(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(1, 4) * 0.1)

        class _RecordingAdamW(torch.optim.AdamW):
            def __init__(self, params):
                super().__init__(params)
                self.observed_group_lengths: list[int] = []
                self.observed_nonempty_indices: list[list[int]] = []

            def step(self, closure=None):
                self.observed_group_lengths.append(len(self.param_groups))
                self.observed_nonempty_indices.append(
                    [i for i, g in enumerate(self.param_groups) if len(g["params"]) > 0]
                )
                return super().step(closure=closure)

        class _FakeAccelerator:
            def __init__(self, ga: int) -> None:
                self.gradient_accumulation_steps = ga
                self.device = torch.device("cpu")
                self.sync_gradients = False
                self.scaler = None

            def unwrap_model(self, m):
                return m

            def backward(self, loss: torch.Tensor) -> None:
                (loss / float(self.gradient_accumulation_steps)).backward()

        model = _FakeModel()
        vhead = _FakeVHead()
        accel = _FakeAccelerator(ga=4)
        opt = _RecordingAdamW(
            [
                {"params": [model.actor_w], "lr": 1e-2},
                {"params": [model.critic_w], "lr": 1e-2},
                {"params": [vhead.w], "lr": 2e-2},
            ]
        )

        trainer = DualLoRAPPOTrainer.__new__(DualLoRAPPOTrainer)
        trainer.model = model
        trainer.value_head = vhead
        trainer.accelerator = accel
        trainer.optimizer = opt
        trainer.actor_adapter_name = "default"
        trainer.critic_adapter_name = "critic"
        trainer._actor_params = [model.actor_w]
        trainer._critic_params = [model.critic_w]
        trainer._critic_param_group_indices = None
        trainer._stratified_buffer_id = None
        trainer._step_normalizer_cache = {}
        trainer._critic_ev_moments = None
        trainer._critic_warmup_done = True
        trainer._last_critic_ev = 0.5
        trainer._micro_in_step = 0
        trainer._needs_vhead_zero_grad = False
        trainer._pending_ppo_metrics = {"train": {}, "eval": {}}
        trainer._metrics = {"train": {"ppo/in_critic_warmup": [], "ppo/critic_grad_norm": []}}
        trainer._step = 0
        trainer.num_iterations = 1
        trainer.state = SimpleNamespace(global_step=10)
        trainer.compute_loss_context_manager = nullcontext
        trainer.args = SimpleNamespace(
            gradient_accumulation_steps=4,
            steps_per_generation=4,
            num_iterations=1,
            critic_updates_before_actor=0,
            critic_num_minibatches=2,
            critic_residual_on_actor=False,
            global_token_normalization=False,
            max_grad_norm=0.0,  # Disabled clipping: must NOT zero intermediate critic grads!
            defer_metric_syncs=False,
            critic_warmup_steps=0,
            critic_warmup_min_ev=None,
            critic_warmup_max_steps=0,
        )

        def _mb():
            return {"completion_mask": torch.ones(1, 4)}

        # Step 1: partial tail step of 2 micro-batches (falls back to 1 critic mb; advances _step to 2)
        trainer.current_gradient_accumulation_steps = 2
        trainer._buffered_inputs = [_mb(), _mb()]
        trainer._prepare_inputs = lambda inp: trainer._buffered_inputs[trainer._step % len(trainer._buffered_inputs)]
        trainer._compute_actor_loss = lambda m, inp, token_normalizer=None: m.actor_w.pow(2).mean()
        trainer._compute_critic_loss = lambda m, inp, token_normalizer=None: m.critic_w.pow(2).mean() + vhead.w.pow(2).mean()

        accel.sync_gradients = False
        trainer.training_step(model, {})
        accel.sync_gradients = True
        trainer.training_step(model, {})
        # No intermediate step on partial tail; _micro_in_step reset to 0 despite _step == 2
        self.assertEqual(len(opt.observed_group_lengths), 0)
        self.assertEqual(trainer._micro_in_step, 0)
        self.assertEqual(trainer._step, 2)
        opt.step()
        model.zero_grad(set_to_none=True)

        # Step 2 (new epoch, _step starts at 2 != 0 mod 4!): full 4 micro-batches must step critic at midpoint!
        trainer.current_gradient_accumulation_steps = 4
        trainer._buffered_inputs = [_mb(), _mb(), _mb(), _mb()]
        trainer._stratified_buffer_id = None
        critic_before = model.critic_w.detach().clone()

        accel.sync_gradients = False
        trainer.training_step(model, {})  # micro_in_step=0
        trainer.training_step(model, {})  # micro_in_step=1 -> midpoint critic step!
        # Midpoint fired with max_grad_norm=0.0 -> weights updated AND param_groups length preserved!
        self.assertFalse(torch.equal(model.critic_w, critic_before))
        self.assertEqual(opt.observed_group_lengths[-1], 3)
        self.assertEqual(opt.observed_nonempty_indices[-1], [1, 2])
        self.assertIsNone(model.critic_w.grad)
        self.assertIsNotNone(model.actor_w.grad)

        trainer.training_step(model, {})  # micro_in_step=2
        accel.sync_gradients = True
        trainer.training_step(model, {})  # micro_in_step=3 -> NO intermediate step before outer sync!
        self.assertEqual(len(opt.observed_group_lengths), 2)  # Only tail outer step + epoch-2 midpoint so far
        self.assertIsNotNone(model.critic_w.grad)
        self.assertEqual(trainer._micro_in_step, 0)

    def test_use_critic_adapter_disables_actor_dropout_and_restores_on_exception(self) -> None:
        from dual_lora_ppo.trainer import DualLoRAPPOTrainer

        class _FakeLoraLayer(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lora_dropout = torch.nn.ModuleDict(
                    {"default": torch.nn.Dropout(0.1), "critic": torch.nn.Dropout(0.1)}
                )

        class _FakeTuner(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layer = _FakeLoraLayer()
                self.actor_p = torch.nn.Parameter(torch.randn(2, 2))
                self.critic_p = torch.nn.Parameter(torch.randn(2, 2))
                self.active = ["default"]

            def set_adapter(self, names):
                self.active = [names] if isinstance(names, str) else list(names)
                self.actor_p.requires_grad_("default" in self.active)
                self.critic_p.requires_grad_("critic" in self.active)

        class _FakePeft(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base_model = _FakeTuner()

            def set_adapter(self, name: str) -> None:
                self.base_model.set_adapter(name)

        model = _FakePeft()
        model.train()
        trainer = DualLoRAPPOTrainer.__new__(DualLoRAPPOTrainer)
        trainer.actor_adapter_name = "default"
        trainer.critic_adapter_name = "critic"
        trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
        trainer._actor_params = [model.base_model.actor_p]
        trainer._critic_params = [model.base_model.critic_p]
        trainer._has_lora_dropout = True
        trainer.args = SimpleNamespace(critic_residual_on_actor=True)

        with self.assertRaises(RuntimeError):
            with trainer._use_critic_adapter(model):
                self.assertFalse(model.base_model.layer.lora_dropout["default"].training)
                self.assertTrue(model.base_model.layer.lora_dropout["critic"].training)
                raise RuntimeError("boom")

        # Even after an exception, actor adapter, requires_grad, and dropout training mode are restored.
        self.assertEqual(model.base_model.active, ["default"])
        self.assertTrue(model.base_model.actor_p.requires_grad)
        self.assertTrue(model.base_model.layer.lora_dropout["default"].training)


if __name__ == "__main__":
    unittest.main()
