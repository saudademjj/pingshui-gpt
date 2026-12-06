"""v10 主线 B′：约束解码升级（首句约束 + 韵部预定 + 多音字保候选集）的轻量测试。

不依赖大模型：用一个「均匀分布」的桩模型 + 真实 tokenizer + 平水韵表，
验证约束解码产出格式合规、严口径不出韵、首句受控、不卡死。
"""
import os
import unittest

import torch

import _support  # noqa: F401
from constrained_decode import VocabMasks, constrained_generate, _allowed_for_lineend, DecodeState, ConstraintStats
from pingshui import PingshuiTable
from tokenizer import CharTokenizer
from format_poem import validate_format, split_phrases
import prosody_pingshui as psd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _UniformModel:
    """返回均匀 logits 的桩模型，使采样完全由约束 mask 决定。"""
    class _Cfg:
        block_size = 128
    def __init__(self, vocab_size):
        self.cfg = self._Cfg()
        self.vocab_size = vocab_size
    def __call__(self, idx):
        B, T = idx.shape
        logits = torch.zeros(B, T, self.vocab_size)
        return logits, None
    def eval(self):
        return self


def _resolve_tok_v9() -> str:
    for rel in (("checkpoints", "tokenizer_v9.json"), ("data", "v9", "tokenizer_v9.json")):
        p = os.path.join(BASE, *rel)
        if os.path.exists(p):
            return p
    return os.path.join(BASE, "checkpoints", "tokenizer_v9.json")


class TestFirstLineConstraint(unittest.TestCase):
    def setUp(self):
        self.tok = CharTokenizer.load(_resolve_tok_v9())
        self.ps = PingshuiTable.load(os.path.join(BASE, "data", "v9", "pingshui_table.json"))
        self.masks = VocabMasks.build(self.tok, self.ps, device="cpu")

    def test_first_line_ze_for_pattern4(self):
        # 谱 4（仄起不入韵）：首句末字应「可仄」
        state = DecodeState(cpp=5, n_phrases=4)  # phrase_pos=1（首句）
        ids = _allowed_for_lineend(self.masks, state, None, ConstraintStats(),
                                   tone_pattern=4, is_seven=False)
        chars = [self.masks.id_to_char[i] for i in ids.tolist()]
        # 全部候选都可仄
        self.assertTrue(all(self.ps.can_be_ze(c) for c in chars if self.ps.levels_of(c)))

    def test_first_line_ping_for_pattern1(self):
        # 谱 1（平起入韵）：首句末字应「可平」
        state = DecodeState(cpp=5, n_phrases=4)
        ids = _allowed_for_lineend(self.masks, state, None, ConstraintStats(),
                                   tone_pattern=1, is_seven=False)
        chars = [self.masks.id_to_char[i] for i in ids.tolist()]
        self.assertTrue(all(self.ps.can_be_ping(c) for c in chars if self.ps.levels_of(c)))


class TestConstrainedGenerateStub(unittest.TestCase):
    def setUp(self):
        self.tok = CharTokenizer.load(_resolve_tok_v9())
        self.ps = PingshuiTable.load(os.path.join(BASE, "data", "v9", "pingshui_table.json"))
        self.masks = VocabMasks.build(self.tok, self.ps, device="cpu")
        self.model = _UniformModel(self.tok.vocab_size)

    def test_format_and_no_strict_out_of_rhyme(self):
        torch.manual_seed(7)
        for fmt in ("5jj", "7jj"):
            text, stats = constrained_generate(
                self.model, self.tok, self.masks, fmt,
                rhyme_mode="auto", pingshui=self.ps, tone_pattern=1,
                temperature=1.0, top_k=0, max_new_tokens=120, device="cpu")
            self.assertTrue(validate_format(text, fmt), msg=f"{fmt}: {text}")
            a = psd.analyze_poem({"format": fmt, "text": text}, self.ps, strict=True)
            self.assertIsNotNone(a)
            # 韵部预定 + 首句约束后，桩模型也应严口径不出韵
            self.assertFalse(a["out_of_rhyme"], msg=f"{fmt}: {text}")


if __name__ == "__main__":
    unittest.main()
