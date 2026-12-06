"""Unit tests for v11 inner-line prosody, cipai specs, decode v3, and GRPO."""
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
        # 王维《山居秋暝》：标准仄起不入韵（谱 4）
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
        # 末三字均为纯平：江山风
        self.assertTrue(detect_san_ping_tail("白日江山风", self.ps))
        self.assertFalse(detect_san_ping_tail("天气晚来秋", self.ps))

    def test_guping_detected(self):
        # 典型五言孤平：月明石竹风（月=入/仄，石=入/仄，竹=入/仄，风=平）
        self.assertTrue(detect_guping("月明石竹风", self.ps))
        self.assertFalse(detect_guping("空山新雨后", self.ps))

    def test_expected_inner_level_keys(self):
        # 五言谱 1 首句：平平仄仄平 -> pos1=平, pos3=仄
        self.assertEqual(expected_inner_level(5, 1, 0, 1), "平")
        self.assertEqual(expected_inner_level(5, 1, 0, 3), "仄")
        self.assertIsNone(expected_inner_level(5, 1, 0, 0))
        # 七言谱 1 首句：平平仄仄仄平平 -> pos1=平, pos3=仄, pos5=平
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
    from config import ModelConfig
    from constrained_decode import VocabMasks, constrained_generate
    from grpo_v11 import compute_group_advantages, grpo_step
    from model import MiniGPT
    from tokenizer import CharTokenizer
    from coherence_ranker import MultiDimRanker
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestV11TorchModules(unittest.TestCase):
    def test_constrained_decode_v3_inner_tone_and_no_san_ping(self):
        tok_path = os.path.join(BASE, "checkpoints", "tokenizer_v9.json")
        tok = CharTokenizer.load(tok_path)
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

    def test_grpo_advantages_and_smoke_step(self):
        adv = compute_group_advantages([0.2, 0.5, 0.8, 0.5])
        self.assertAlmostEqual(sum(adv), 0.0, places=5)
        self.assertGreater(adv[2], adv[0])
        self.assertEqual(compute_group_advantages([0.5, 0.5]), [0.0, 0.0])

        tok = CharTokenizer.load(os.path.join(BASE, "checkpoints", "tokenizer_v9.json"))
        ps = PingshuiTable.load(PS_PATH)
        ranker = MultiDimRanker()
        cfg = ModelConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=1, n_head=2, n_embd=32, use_swiglu=True)
        policy = MiniGPT(cfg)
        ref = MiniGPT(cfg).eval()
        ref.load_state_dict(policy.state_dict())
        opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)

        prompt_ids = [tok.bos_id, tok.fmt_id("5jj")]
        info = grpo_step(
            policy, ref, opt, prompt_ids,
            fmt="5jj", tone=1, title="明月",
            tok=tok, ps=ps, ranker=ranker,
            group_size=2, max_new_tokens=20, device="cpu",
        )
        self.assertIn("reward_mean", info)
        self.assertIn("loss", info)


if __name__ == "__main__":
    unittest.main()
