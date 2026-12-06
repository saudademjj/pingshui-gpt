"""v10 主线 G/A：体裁分类 + 包裹 + 格律辅助标签测试。"""
import os
import unittest

import _support  # noqa: F401
from data_v10 import (
    make_record, V10PoemRecord, prosody_labels_for_text,
    count_genres, count_formats_v10,
)
from prepare_data_v10 import classify_jinti, classify_genre, quality_ok
from pingshui import PingshuiTable
from tokenizer import (
    CharTokenizer, BOS_TOKEN, EOS_TOKEN, CIPAI_SEP_TOKEN, TITLE_SEP_TOKEN,
)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PS = PingshuiTable.load(os.path.join(BASE, "data", "v9", "pingshui_table.json"))


class TestGenreClassification(unittest.TestCase):
    def test_jinti_formats(self):
        self.assertEqual(classify_jinti("白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"), "5jj")
        self.assertEqual(classify_jinti(
            "两个黄鹂鸣翠柳，一行白鹭上青天。窗含西岭千秋雪，门泊东吴万里船。"), "7jj")
        # 句数不定/长短不一 -> 非近体
        self.assertIsNone(classify_jinti("君不见黄河之水天上来，奔流到海不复回。"))

    def test_classify_genre_source(self):
        self.assertEqual(classify_genre("浣溪沙词正文", "ci"), ("ci", "ci"))
        self.assertEqual(classify_genre("散曲正文", "qu"), ("qu", "qu"))
        fmt, g = classify_genre("白日依山尽，黄河入海流。欲穷千里目，更上一层楼。", "shi")
        self.assertEqual((fmt, g), ("5jj", "jinti"))

    def test_quality_filter(self):
        self.assertTrue(quality_ok("白日依山尽，黄河入海流。"))
        self.assertFalse(quality_ok("白日□山尽，黄河入海流。"))   # 缺字
        self.assertFalse(quality_ok("白日依山尽"))                  # 无标点/过短


class TestWrapping(unittest.TestCase):
    def test_ci_uses_cipai_slot(self):
        r = make_record(0, "ci", "山一程，水一程。", cipai="长相思", genre_class="ci")
        w = r.wrapped
        self.assertIn(CIPAI_SEP_TOKEN, w)
        self.assertIn("长相思", w)
        self.assertTrue(w.startswith(BOS_TOKEN))
        self.assertTrue(w.endswith(EOS_TOKEN))

    def test_jinti_keeps_tone(self):
        r = make_record(0, "5jj", "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。",
                        rhyme=7, tone=4, title="登楼", genre_class="jinti")
        self.assertIn(TITLE_SEP_TOKEN, r.wrapped)


class TestProsodyLabels(unittest.TestCase):
    def test_lineend_labels_present(self):
        text = "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"
        labs = prosody_labels_for_text("5jj", text, PS)
        self.assertIsNotNone(labs)
        self.assertEqual(len(labs["tone"]), len(text))
        # 至少有两个韵脚位置被标平收(0)
        n_ping = sum(1 for t in labs["tone"] if t == 0)
        self.assertGreaterEqual(n_ping, 2)
        # 非句末位置应为 ignore(-100)
        self.assertEqual(labs["tone"][0], -100)

    def test_non_jinti_returns_none(self):
        self.assertIsNone(prosody_labels_for_text("gushi", "君不见黄河之水天上来。", PS))


class TestCounters(unittest.TestCase):
    def test_counts(self):
        poems = [
            make_record(0, "5jj", "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。", genre_class="jinti"),
            make_record(1, "ci", "山一程，水一程。", cipai="长相思", genre_class="ci"),
        ]
        g = count_genres(poems)
        self.assertEqual(g["jinti"], 1)
        self.assertEqual(g["ci"], 1)
        f = count_formats_v10(poems)
        self.assertEqual(f["5jj"], 1)
        self.assertEqual(f["ci"], 1)


if __name__ == "__main__":
    unittest.main()
