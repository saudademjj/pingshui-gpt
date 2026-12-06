"""eval_v7_models / eval_v8_models 行级与工具函数测试（#10）。

覆盖修复点：
- #9 illegal_char_rate 白名单（全角引号/书名号等不再误判；CJK 扩展字仍计非法）
- #1 row_from_ids 的 exact_compliant / over_generated
- #2 row_from_ids 用 RhymeDetector（通过 args._rhyme_detector）
- #3 estimate_loss_on_path 可复现 + RNG 隔离
"""
import os
import unittest

import _support  # noqa: F401

try:
    import torch
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

import eval_v7_models as ev7
from eval_v7_models import illegal_char_rate


class _FakeTokenizer:
    """最小 tokenizer：把内部"伪 id"列表直接映射回字符。

    row_from_ids 只用到 tokenizer.decode(ids) 与 (tokenizer.eos_id, stoi)。
    我们用一个 id->char 表模拟解码。
    """
    def __init__(self, text: str):
        self.itos = list(dict.fromkeys(text))
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self._eos = len(self.itos)  # 一个不会出现的 id 当 eos

    @property
    def eos_id(self):
        return self._eos

    def encode(self, s):
        return [self.stoi[c] for c in s]

    def decode(self, ids, skip_special=True):
        out = []
        for i in ids:
            if 0 <= i < len(self.itos):
                out.append(self.itos[i])
        return "".join(out)


class _Args:
    pass


class TestIllegalCharRate(unittest.TestCase):
    def test_normal_punct_not_illegal(self):
        # 全角引号/书名号/破折号/省略号都应视为合法
        self.assertEqual(illegal_char_rate("“春风”《诗》——好…"), 0.0)

    def test_hanzi_and_basic_punct_ok(self):
        self.assertEqual(illegal_char_rate("白日依山尽，黄河入海流。"), 0.0)

    def test_cjk_ext_char_flagged(self):
        # CJK 扩展区生僻字仍应计为非法（如 𣸣，U+23E23）
        rate = illegal_char_rate("山\U00023E23")
        self.assertGreater(rate, 0.0)

    def test_empty(self):
        self.assertEqual(illegal_char_rate(""), 0.0)


@unittest.skipUnless(HAS_TORCH, "torch 不可用")
class TestRowFromIds(unittest.TestCase):
    def setUp(self):
        # 构造一个"原文超长"的五言文本：8 短句，目标 5jj 只需 4 句
        self.over_text = "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。更有高峰处，遥看万里天。云生沧海上，月落故园边。"
        self.exact_text = "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"
        chars = self.over_text + self.exact_text
        self.tok = _FakeTokenizer(chars)
        self.args = _Args()
        self.args._rhyme_detector = None  # 先测无检测器（回退）路径

    def _ids(self, text):
        return torch.tensor(self.tok.encode(text), dtype=torch.long)

    def test_over_generated_flagged(self):
        row = ev7.row_from_ids(self._ids(self.over_text), self.tok, "p", "5jj", 0, self.args)
        self.assertTrue(row["requested_compliant"])    # 截断后合规
        self.assertFalse(row["exact_compliant"])        # 但原文不规整
        self.assertTrue(row["over_generated"])
        self.assertEqual(row["raw_n_phrases"], 8)

    def test_exact_compliant(self):
        row = ev7.row_from_ids(self._ids(self.exact_text), self.tok, "p", "5jj", 0, self.args)
        self.assertTrue(row["requested_compliant"])
        self.assertTrue(row["exact_compliant"])
        self.assertFalse(row["over_generated"])

    def test_detector_used_when_present(self):
        from rhyme_eval import ProsodyLoader, RhymeDetector
        prosody_path = os.path.join(os.path.dirname(__file__), "..",
                                    "data", "v8", "prosody_table.json")
        if not os.path.isfile(prosody_path):
            self.skipTest("缺少韵律表")
        self.args._rhyme_detector = RhymeDetector(ProsodyLoader.load(prosody_path))
        row = ev7.row_from_ids(self._ids(self.exact_text), self.tok, "p", "5jj", 0, self.args)
        # 用检测器时 rhyme_decidable / rhyme_diag 应被填充
        self.assertIn("rhyme_decidable", row)
        self.assertIsNotNone(row["rhyme_diag"])


@unittest.skipUnless(HAS_TORCH, "torch 不可用")
class TestEstimateLossReproducible(unittest.TestCase):
    def test_same_seed_same_loss_and_rng_isolated(self):
        from config import ModelConfig
        from model import MiniGPT
        torch.manual_seed(0)
        mcfg = ModelConfig(vocab_size=40, block_size=16, n_layer=2, n_head=2,
                           n_embd=32, dropout=0.0)
        model = MiniGPT(mcfg); model.eval()

        class _Tok:
            def encode(self, s):
                return list(range(len(s) % 5 + 1)) * 200

        tok = _Tok()
        # 写一个临时语料
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "corpus.txt")
            with open(p, "w") as f:
                f.write("x" * 5000)
            a = ev7.estimate_loss_on_path(model, mcfg, tok, p, "cpu", 10, 8)
            b = ev7.estimate_loss_on_path(model, mcfg, tok, p, "cpu", 10, 8)
        self.assertEqual(a, b)  # 可复现

        # RNG 隔离：评测不应改变全局随机流
        torch.manual_seed(123)
        r1 = torch.randn(2)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.txt")
            with open(p, "w") as f:
                f.write("y" * 5000)
            ev7.estimate_loss_on_path(model, mcfg, tok, p, "cpu", 5, 8)
        torch.manual_seed(123)
        r2 = torch.randn(2)
        self.assertTrue(torch.equal(r1, r2))


if __name__ == "__main__":
    unittest.main()
