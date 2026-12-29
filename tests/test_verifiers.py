"""Unit tests for Countdown & Knights & Knaves RLVR verifiers and shared env helpers."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dual_lora_ppo.envs import extract_completion_text, get_env, has_valid_format, think_answer_format_reward
from dual_lora_ppo.envs.countdown import (
    countdown_accuracy_reward,
    safe_eval_countdown,
    score_countdown_completion,
)
from dual_lora_ppo.envs.knights_and_knaves import (
    make_kk_accuracy_reward,
    normalize_ground_truth_roles,
    parse_predicted_roles,
    score_kk_completion,
)


class TestSharedEnvHelpers(unittest.TestCase):
    def test_extract_completion_text_variants(self) -> None:
        self.assertEqual(extract_completion_text("plain"), "plain")
        self.assertEqual(extract_completion_text([{"role": "assistant", "content": "hi"}]), "hi")
        self.assertEqual(extract_completion_text({"content": "dict"}), "dict")

    def test_unknown_env_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_env("nonexistent_env")

    def test_strict_think_answer_format(self) -> None:
        self.assertTrue(has_valid_format("<think>a</think>\n<answer>b</answer>"))
        self.assertFalse(has_valid_format("<think>   </think><answer>b</answer>"))
        self.assertFalse(has_valid_format("<think>a</think><answer>   </answer>"))
        self.assertFalse(has_valid_format("<think>a</think><think>b</think><answer>c</answer>"))
        self.assertFalse(has_valid_format("<think>a</think><answer>b</answer> trailing"))
        self.assertFalse(has_valid_format("<answer>b</answer>"))


class TestCountdownVerifier(unittest.TestCase):
    def test_exact_match_and_format(self) -> None:
        text = "<think>44 - 19 = 25, 25 + 35 = 60</think>\n<answer>(44 - 19) + 35</answer>"
        res = score_countdown_completion(text, nums=[44, 19, 35], target=60)
        self.assertTrue(res["exact_match"])
        self.assertTrue(res["valid_format"])
        self.assertTrue(res["valid_numbers"])
        self.assertAlmostEqual(res["value"], 60.0)
        self.assertEqual(res["accuracy_reward"], 1.0)

    def test_duplicate_operands_multiset_checked(self) -> None:
        text = "<think>5 * 5 - 2 = 23</think><answer>5 * 5 - 2</answer>"
        self.assertTrue(score_countdown_completion(text, nums=[5, 5, 2], target=23)["exact_match"])
        res_bad = score_countdown_completion(text, nums=[5, 2, 2], target=23)
        self.assertFalse(res_bad["exact_match"])
        self.assertFalse(res_bad["valid_numbers"])

    def test_fractional_intermediate_division(self) -> None:
        text = "<think>(1 / 3 + 1) * 3 = 4</think><answer>(1 / 3 + 1) * 3</answer>"
        self.assertTrue(score_countdown_completion(text, nums=[1, 3, 1, 3], target=4)["exact_match"])

    def test_rejects_division_by_zero_and_unsafe_syntax(self) -> None:
        self.assertIsNone(safe_eval_countdown("10 / (5 - 5)"))
        self.assertIsNone(safe_eval_countdown("2 ** 1000000"))
        self.assertIsNone(safe_eval_countdown("__import__('os').system('ls')"))
        self.assertIsNone(safe_eval_countdown("10 + 5 = 15"))
        self.assertIsNone(safe_eval_countdown("10.5 + 2"))

    def test_trl_chat_completion_batch_interface(self) -> None:
        completions = [
            [{"role": "assistant", "content": "<think>ok</think><answer>10 + 5</answer>"}],
            [{"role": "assistant", "content": "<think>wrong</think><answer>10 - 5</answer>"}],
            "<think>missing num</think><answer>15</answer>",
        ]
        accs = countdown_accuracy_reward(
            completions=completions,
            nums=[[10, 5], [10, 5], [10, 5]],
            target=[15, 15, 15],
        )
        fmts = think_answer_format_reward(completions=completions)
        self.assertEqual(accs, [1.0, 0.0, 0.0])
        self.assertEqual(fmts, [1.0, 1.0, 1.0])


class TestKnightsAndKnavesVerifier(unittest.TestCase):
    def test_normalize_hf_bool_schema(self) -> None:
        gt = normalize_ground_truth_roles(
            {"names": ["William", "Evelyn", "Lucas"], "solution": [True, False, True]}
        )
        self.assertEqual(gt, {"William": "knight", "Evelyn": "knave", "Lucas": "knight"})

    def test_exact_match_and_flexible_formatting(self) -> None:
        gt = {"William": "knight", "Evelyn": "knave"}
        variants = [
            "<think>Deduction...</think>\n<answer>\nWilliam is a knight\nEvelyn is a knave\n</answer>",
            "<think>Deduction...</think><answer>1. **William**: Knight\n2. **Evelyn**: Knave</answer>",
            "<think>Deduction...</think><answer>William: a knight\nEvelyn - a knave</answer>",
            "<think>Deduction...</think><answer>William is **a knight**\nEvelyn is **a knave**</answer>",
            "<think>Deduction...</think><answer>William - knight, Evelyn - knave</answer>",
        ]
        for text in variants:
            res = score_kk_completion(text, gt)
            self.assertTrue(res["exact_match"], msg=f"Failed on: {text}")
            self.assertTrue(res["valid_format"])
            self.assertEqual(res["accuracy_reward"], 1.0)

    def test_think_hypotheses_do_not_leak_into_answer(self) -> None:
        gt = {"Alice": "knight", "Bob": "knave"}
        text = (
            "<think>Suppose Alice is a knave and Bob is a knight. Contradiction! "
            "Therefore Alice is a knight and Bob is a knave.</think>\n"
            "<answer>\nAlice is a knight\nBob is a knave\n</answer>"
        )
        self.assertTrue(score_kk_completion(text, gt)["exact_match"])

    def test_contradictory_or_missing_rejected(self) -> None:
        self.assertIsNone(parse_predicted_roles("Alice is a knight. Actually Alice is a knave.", ["Alice"]))
        gt = {"Alice": "knight", "Bob": "knave"}
        self.assertFalse(score_kk_completion("<think>hmm</think><answer>Alice is a knight</answer>", gt)["exact_match"])

    def test_partial_credit_mode(self) -> None:
        gt = {"Alice": "knight", "Bob": "knave", "Cara": "knight", "Dan": "knave"}
        text = (
            "<think>step</think><answer>"
            "Alice is a knight\nBob is a knight\nCara is a knight\nDan is a knave"
            "</answer>"
        )
        self.assertEqual(score_kk_completion(text, gt, partial_credit=False)["accuracy_reward"], 0.0)
        self.assertAlmostEqual(score_kk_completion(text, gt, partial_credit=True)["accuracy_reward"], 0.75)

    def test_trl_reward_fn_interface(self) -> None:
        gt = json.dumps({"William": "knight", "Evelyn": "knave"})
        completions = [
            [{"role": "assistant", "content": "<think>ok</think><answer>William is a knight\nEvelyn is a knave</answer>"}],
            [{"role": "assistant", "content": "William is a knight\nEvelyn is a knave"}],
        ]
        acc_fn = make_kk_accuracy_reward(partial_credit=False)
        self.assertEqual(acc_fn(completions=completions, ground_truth=[gt, gt]), [1.0, 0.0])
        self.assertEqual(think_answer_format_reward(completions=completions), [1.0, 0.0])

    def test_overlong_penalty_reward_soft_and_hard(self) -> None:
        from dual_lora_ppo.envs import make_overlong_penalty_reward

        fn = make_overlong_penalty_reward(max_completion_length=12, buffer_len=4, max_penalty=0.5)
        comps = ["a", "b", "c", "d"]
        cids = [[1] * 4, [1] * 8, [1] * 10, [1] * 12]
        scores = fn(completions=comps, completion_ids=cids)
        for got, exp in zip(scores, [0.0, 0.0, -0.25, -0.5]):
            self.assertAlmostEqual(got, exp, places=6)

        hard_fn = make_overlong_penalty_reward(max_completion_length=12, buffer_len=0, max_penalty=0.5)
        self.assertEqual(hard_fn(completions=comps, completion_ids=cids), [0.0, 0.0, 0.0, -0.5])

        class _DummyTok:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [1] * len(text)

        tok_fn = make_overlong_penalty_reward(
            max_completion_length=12, buffer_len=4, max_penalty=0.5, tokenizer=_DummyTok()
        )
        tok_scores = tok_fn(completions=["x" * 4, "x" * 10, "x" * 12])
        for got, exp in zip(tok_scores, [0.0, -0.25, -0.5]):
            self.assertAlmostEqual(got, exp, places=6)

    def test_countdown_split_indices_leakage_free_2048(self) -> None:
        from dual_lora_ppo.envs.countdown import _countdown_split_indices

        total = 490364
        tr512, ev512 = _countdown_split_indices(total, train_size=20000, eval_size=512)
        tr2048, ev2048 = _countdown_split_indices(total, train_size=20000, eval_size=2048)
        self.assertEqual(len(tr512), 20000)
        self.assertEqual(tr512, tr2048)
        self.assertEqual(tr2048[0], 512)
        self.assertEqual(len(ev2048), 2048)
        self.assertEqual(ev2048[:512], ev512)
        self.assertEqual(ev2048[512:], list(range(total - 1536, total)))
        self.assertTrue(set(tr2048).isdisjoint(set(ev2048)))

        # Full dataset (train_size=None) also stays disjoint from tail eval rows.
        tr_all, ev_all = _countdown_split_indices(total, train_size=None, eval_size=2048)
        self.assertTrue(set(tr_all).isdisjoint(set(ev_all)))
        self.assertEqual(len(tr_all) + len(ev_all), total)


if __name__ == "__main__":
    unittest.main()
