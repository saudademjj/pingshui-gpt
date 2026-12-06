"""v9 tokenizer 向后兼容 + 新增 token 测试。

关键约定（V9_PLAN 3.1）：追加 平仄谱(5) + 标题分隔(1) token 后，
PAD/UNK/BOS/EOS/FMT(4)/RHYME(14) 的 id 必须**完全不变**，
保证 v5–v8 已保存的 tokenizer 与模型完全向后兼容。
"""
import unittest

import _support  # noqa: F401
from tokenizer import (
    CharTokenizer, BOS_TOKEN, EOS_TOKEN, TITLE_SEP_TOKEN,
    FMT_5JJ, FMT_7JJ, FMT_5LV, FMT_7LV,
    RHYME_TOKEN_MAP, TONE_TOKEN_MAP, ALL_TONE_TOKENS,
)


class TestSpecialTokenOrder(unittest.TestCase):
    def setUp(self):
        # 用包含正文的小文本构建；specials 总是排在最前
        self.tk = CharTokenizer.from_text("春风又绿江南岸，明月何时照我还。")

    def test_legacy_ids_unchanged(self):
        # 这些 id 是 v5–v8 固定下来的，不能变
        self.assertEqual(self.tk.stoi[CharTokenizer.PAD_TOKEN], 0)
        self.assertEqual(self.tk.stoi[CharTokenizer.UNK_TOKEN], 1)
        self.assertEqual(self.tk.bos_id, 2)
        self.assertEqual(self.tk.eos_id, 3)
        self.assertEqual(self.tk.fmt_id("5jj"), 4)
        self.assertEqual(self.tk.fmt_id("7jj"), 5)
        self.assertEqual(self.tk.fmt_id("5lv"), 6)
        self.assertEqual(self.tk.fmt_id("7lv"), 7)
        # 韵部 token：8..21（v8 区间）
        self.assertEqual(self.tk.rhyme_id(1), 8)
        self.assertEqual(self.tk.rhyme_id(14), 21)

    def test_tone_tokens_after_rhyme(self):
        # 平仄谱 token：22..26
        self.assertEqual(self.tk.tone_id(1), 22)
        self.assertEqual(self.tk.tone_id(5), 26)
        for tid in range(1, 6):
            self.assertIn(TONE_TOKEN_MAP[tid], self.tk.stoi)

    def test_title_sep_after_tone(self):
        self.assertEqual(self.tk.stoi[TITLE_SEP_TOKEN], 27)

    def test_specials_skipped_on_decode(self):
        ids = [self.tk.bos_id, self.tk.fmt_id("5jj"), self.tk.rhyme_id(8),
               self.tk.tone_id(1)]
        ids += self.tk.encode("春风")
        ids += [self.tk.stoi[TITLE_SEP_TOKEN]]
        ids += self.tk.encode("江南岸")
        ids += [self.tk.eos_id]
        decoded = self.tk.decode(ids)
        # 所有特殊 token 都被跳过，只剩正文
        self.assertEqual(decoded, "春风江南岸")
        for tok in (BOS_TOKEN, EOS_TOKEN, TITLE_SEP_TOKEN, FMT_5JJ) + ALL_TONE_TOKENS:
            self.assertNotIn(tok, decoded)

    def test_unknown_pattern_returns_none(self):
        self.assertIsNone(self.tk.tone_id(99))
        self.assertIsNone(self.tk.rhyme_id(99))


if __name__ == "__main__":
    unittest.main()
