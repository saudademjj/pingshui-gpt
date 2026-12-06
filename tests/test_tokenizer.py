"""tokenizer 单元测试：编解码往返 + 特殊 token id 向后兼容契约。

报告反复强调"PAD/UNK/BOS/EOS/FMT 的 id 不变、v5/v6/v7 兼容、v8 韵部 token
追加其后"。这是一个明确契约——本测试把它固化下来，防止有人调整 specials
顺序后旧 checkpoint 静默错位。
"""
import json
import os
import tempfile
import unittest

import _support  # noqa: F401
from tokenizer import (
    CharTokenizer,
    BOS_TOKEN, EOS_TOKEN,
    FMT_5JJ, FMT_7JJ, FMT_5LV, FMT_7LV,
    FMT_TOKEN_MAP, RHYME_TOKEN_MAP, ALL_RHYME_TOKENS,
)


class TestSpecialIdContract(unittest.TestCase):
    """锁定特殊 token 的固定 id 顺序（向后兼容的核心契约）。"""

    def setUp(self):
        self.tk = CharTokenizer.from_text("床前明月光疑是地上霜")

    def test_fixed_prefix_ids(self):
        # PAD=0, UNK=1, BOS=2, EOS=3, FMT(4)=4..7，顺序不可变
        self.assertEqual(self.tk.stoi[CharTokenizer.PAD_TOKEN], 0)
        self.assertEqual(self.tk.stoi[CharTokenizer.UNK_TOKEN], 1)
        self.assertEqual(self.tk.stoi[BOS_TOKEN], 2)
        self.assertEqual(self.tk.stoi[EOS_TOKEN], 3)
        self.assertEqual(self.tk.stoi[FMT_5JJ], 4)
        self.assertEqual(self.tk.stoi[FMT_7JJ], 5)
        self.assertEqual(self.tk.stoi[FMT_5LV], 6)
        self.assertEqual(self.tk.stoi[FMT_7LV], 7)

    def test_rhyme_tokens_appended_after_fmt(self):
        # v8：14 个韵部 token 紧跟在 FMT 之后，id 8..21
        for gid in range(1, 15):
            self.assertEqual(self.tk.stoi[RHYME_TOKEN_MAP[gid]], 8 + gid - 1)

    def test_rhyme_id_helper(self):
        self.assertEqual(self.tk.rhyme_id(1), 8)
        self.assertEqual(self.tk.rhyme_id(14), 21)
        self.assertIsNone(self.tk.rhyme_id(99))  # 越界 -> None

    def test_fmt_id_helper(self):
        self.assertEqual(self.tk.fmt_id("5jj"), 4)
        self.assertIsNone(self.tk.fmt_id("free"))

    def test_real_chars_after_specials(self):
        # 真实汉字 id 必须 >= 22（8 个旧 special + 14 个韵部）
        for ch in "床前明月光":
            self.assertGreaterEqual(self.tk.stoi[ch], 22)


class TestEncodeDecode(unittest.TestCase):
    def setUp(self):
        self.tk = CharTokenizer.from_text("床前明月光疑是地上霜")

    def test_roundtrip_skip_special(self):
        text = "明月光"
        ids = self.tk.encode(text)
        self.assertEqual(self.tk.decode(ids), text)

    def test_decode_keep_special(self):
        s = f"{BOS_TOKEN}{FMT_5JJ}明月{EOS_TOKEN}"
        ids = self.tk.encode(s)
        # 默认跳过特殊 token
        self.assertEqual(self.tk.decode(ids), "明月")
        # 保留特殊 token 时应原样还原
        self.assertEqual(self.tk.decode(ids, skip_special=False), s)

    def test_unknown_char_maps_to_unk(self):
        # 词表外字符编码为 UNK，解码（默认跳过 special）后消失
        ids = self.tk.encode("龘")  # 不在训练文本里
        self.assertEqual(ids, [self.tk.stoi[CharTokenizer.UNK_TOKEN]])
        self.assertEqual(self.tk.decode(ids), "")

    def test_out_of_range_ids_ignored(self):
        # 解码遇到越界 id 应安全跳过，不抛异常
        self.assertEqual(self.tk.decode([10 ** 9, self.tk.stoi["明"]]), "明")


class TestSaveLoad(unittest.TestCase):
    def test_save_load_roundtrip(self):
        tk = CharTokenizer.from_text("春风又绿江南岸")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "tok.json")
            tk.save(p)
            tk2 = CharTokenizer.load(p)
        self.assertEqual(tk.itos, tk2.itos)
        self.assertEqual(tk.vocab_size, tk2.vocab_size)
        # 持久化后编码结果一致
        self.assertEqual(tk.encode("春风"), tk2.encode("春风"))


class TestRealCheckpointTokenizers(unittest.TestCase):
    """如存在 v7/v8 已保存 tokenizer，校验其与契约一致（向后兼容回归）。"""

    ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))

    def _load_itos(self, rel):
        p = os.path.join(self.ROOT, rel)
        if not os.path.isfile(p):
            self.skipTest(f"缺少 {rel}")
        with open(p, encoding="utf-8") as f:
            return json.load(f)["itos"]

    def test_v7_prefix_ids_stable(self):
        itos = self._load_itos("checkpoints/tokenizer_v7.json")
        self.assertEqual(itos[2], BOS_TOKEN)
        self.assertEqual(itos[3], EOS_TOKEN)
        self.assertEqual(itos[4:8], [FMT_5JJ, FMT_7JJ, FMT_5LV, FMT_7LV])

    def test_v8_appends_rhyme_tokens(self):
        itos = self._load_itos("checkpoints/tokenizer_v8.json")
        # v8 保持前 8 个 special 不变
        self.assertEqual(itos[2], BOS_TOKEN)
        self.assertEqual(itos[4:8], [FMT_5JJ, FMT_7JJ, FMT_5LV, FMT_7LV])
        # 且包含 14 个韵部 token
        for tok in ALL_RHYME_TOKENS:
            self.assertIn(tok, itos)


if __name__ == "__main__":
    unittest.main()
