"""Unit tests for v11 inner-line prosody, cipai specs, decode v3, DPO, and multi-step GRPO."""
from __future__ import annotations

import os
import unittest

import _support  # noqa: F401
from pingshui import PingshuiTable
from prosody_inner import (
    CIPAI_SPECS,
    analyze_inner_prosody,
    detect_guping,
    detect_san_ping_tail,
    expected_inner_level,
    validate_cipai,
)

BASE = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
PS_PATH = os.path.join(BASE, "data", "v9", "pingshui_table.json")


class TestInnerProsodyAndCipai(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ps = PingshuiTable.load(PS_PATH)

    def test_classic_five_lv_high_inner_score(self):
        poem = (
            "空山新雨后，天气晚来秋。"
            "明月松间照，清泉石上流。"
            "竹喧归浣女，莲动下渔舟。"
            "随意春芳歇，王孙自可留。"
        )
        rep = analyze_inner_prosody(poem, "5lv", self.ps)
        self.assertIsNotNone(rep)
        self.assertGreaterEqual(rep.key_pos_rate, 0.85)
        self.assertEqual(rep.san_ping_lines, [])
        self.assertGreaterEqual(rep.score, 0.85)

    def test_san_ping_tail_detected(self):
        self.assertTrue(detect_san_ping_tail("白日江山风", self.ps))
        self.assertFalse(detect_san_ping_tail("天气晚来秋", self.ps))

    def test_guping_detected(self):
        self.assertTrue(detect_guping("月明石竹风", self.ps))
        self.assertFalse(detect_guping("空山新雨后", self.ps))

    def test_expected_inner_level_keys(self):
        self.assertEqual(expected_inner_level(5, 1, 0, 1), "平")
        self.assertEqual(expected_inner_level(5, 1, 0, 3), "仄")
        self.assertIsNone(expected_inner_level(5, 1, 0, 0))
        self.assertEqual(expected_inner_level(7, 1, 0, 1), "平")
        self.assertEqual(expected_inner_level(7, 1, 0, 3), "仄")
        self.assertEqual(expected_inner_level(7, 1, 0, 5), "平")

    def test_cipai_specs_and_validation(self):
        self.assertGreaterEqual(len(CIPAI_SPECS), 16)
        hxs = "雨歇云收暝绿深，风回麦弄新红暗。谁知倦客不归来，又见满天风露冷。短发萧疏霜后鬓，旧醅浓淡酒边风。"
        res = validate_cipai(hxs, "浣溪沙")
        self.assertTrue(res["known_cipai"])
        self.assertTrue(res["exact"])
        self.assertEqual(res["score"], 1.0)


try:
    import torch
    from build_v11_pref_pairs import build_prefix_ids, score_poem_rule
    from coherence_ranker import MultiDimRanker
    from config import ModelConfig
    from constrained_decode import VocabMasks, constrained_generate
    from dpo_v10 import _seq_logp
    from grpo_v11 import apply_diversity_penalty, compute_group_advantages, grpo_step
    from model import MiniGPT
    from tokenizer import CharTokenizer
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestV11TorchModules(unittest.TestCase):
    def test_constrained_decode_v3_inner_tone_and_no_san_ping(self):
        tok = CharTokenizer.load(os.path.join(BASE, "checkpoints", "tokenizer_v9.json"))
        ps = PingshuiTable.load(PS_PATH)
        masks = VocabMasks.build(tok, ps, device="cpu")

        class _UniformModel:
            class _Cfg:
                block_size = 128
            cfg = _Cfg()
            def __call__(self, idx):
                return torch.zeros(idx.shape[0], idx.shape[1], tok.vocab_size), None
            def eval(self):
                return self

        torch.manual_seed(42)
        text, _ = constrained_generate(
            _UniformModel(), tok, masks, "5jj",
            rhyme_mode="auto", pingshui=ps, tone_pattern=1,
            temperature=1.0, top_k=0, max_new_tokens=100,
            enforce_inner_tone=True, device="cpu",
        )
        rep = analyze_inner_prosody(text, "5jj", ps, tone_pattern=1)
        self.assertIsNotNone(rep)
        self.assertEqual(rep.key_pos_rate, 1.0, msg=f"text={text}")
        self.assertEqual(rep.san_ping_lines, [], msg=f"text={text}")

    def test_dpo_seq_logp_with_tone_and_cipai(self):
        tok = CharTokenizer.load(os.path.join(BASE, "checkpoints", "tokenizer_v10.json"))
        cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=96, n_layer=1, n_head=2, n_embd=32, use_swiglu=True)
        model = MiniGPT(cfg).eval()

        lp_jinti = _seq_logp(model, tok, "松窗四面开，风露入诗材。", "5jj", "山中", "cpu", tone=1)
        lp_ci = _seq_logp(model, tok, "雨歇云收暝绿深，风回麦弄新红暗。", "ci", "春游", "cpu", cipai="浣溪沙")
        self.assertTrue(torch.isfinite(lp_jinti))
        self.assertTrue(torch.isfinite(lp_ci))
        self.assertLess(float(lp_jinti.detach()), 0.0)
        self.assertLess(float(lp_ci.detach()), 0.0)

    def test_diversity_penalty_and_multistep_batched_grpo(self):
        pen = apply_diversity_penalty(["a", "b", "a"], [0.8, 0.8, 0.8], penalty=0.15)
        self.assertAlmostEqual(pen[0], 0.8)
        self.assertAlmostEqual(pen[2], 0.65)

        adv = compute_group_advantages([0.2, 0.5, 0.8, 0.5])
        self.assertAlmostEqual(sum(adv), 0.0, places=5)
        self.assertGreater(adv[2], adv[0])

        tok = CharTokenizer.load(os.path.join(BASE, "checkpoints", "tokenizer_v10.json"))
        ps = PingshuiTable.load(PS_PATH)
        ranker = MultiDimRanker(synonym_path="data/v10/synonym_fields.json", ngram_path="")
        # Song Ci rule scoring works cleanly
        ci_sc = score_poem_rule(
            "雨歇云收暝绿深，风回麦弄新红暗。谁知倦客不归来，又见满天风露冷。短发萧疏霜后鬓，旧醅浓淡酒边风。",
            "ci", "春游", ps, ranker, cipai="浣溪沙",
        )
        self.assertGreater(ci_sc["r_rule"], 0.7)

        cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=80, n_layer=1, n_head=2, n_embd=32, use_swiglu=True)
        policy = MiniGPT(cfg).eval()
        ref = MiniGPT(cfg).eval()
        ref.load_state_dict(policy.state_dict())
        opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)

        tasks = [
            {"fmt": "5jj", "tone": 1, "cipai": "", "title": "明月",
             "prompt_ids": build_prefix_ids(tok, "5jj", "明月", tone=1)},
            {"fmt": "ci", "tone": None, "cipai": "浣溪沙", "title": "春游",
             "prompt_ids": build_prefix_ids(tok, "ci", "春游", cipai="浣溪沙")},
        ]
        info = grpo_step(
            policy, ref, opt, tasks,
            tok=tok, ps=ps, ranker=ranker,
            group_size=2, max_new_tokens=20, ppo_epochs=2, device="cpu",
        )
        self.assertIn("reward_mean", info)
        self.assertIn("loss", info)
        # Policy stayed in eval mode (dropout off)
        self.assertFalse(policy.training)


if __name__ == "__main__":
    unittest.main()
