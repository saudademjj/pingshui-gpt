"""eval_quality 纯函数单元测试：押韵检测 / 重复字率。

锁定 check_rhyme 的边界语义（不足 2 个偶句、全未知字、已知字必须同韵组），
以及 repetition_rate 的口径（重复出现的字符数 / 总汉字数）。
"""
import unittest

import _support  # noqa: F401
from eval_quality import check_rhyme, repetition_rate, _last_hanzi


class TestLastHanzi(unittest.TestCase):
    def test_returns_last_hanzi_ignoring_punct(self):
        self.assertEqual(_last_hanzi("黄河入海流。"), "流")
        self.assertEqual(_last_hanzi("更上一层楼"), "楼")

    def test_no_hanzi_returns_empty(self):
        self.assertEqual(_last_hanzi("，。!"), "")
        self.assertEqual(_last_hanzi(""), "")


class TestCheckRhyme(unittest.TestCase):
    # 说明：check_rhyme 用的是 eval_quality 里的粗粒度《平水韵》表，
    # 韵组成员经实测确认（流/愁=第7组、山/前=第0组、光=第2组）。

    def test_rhyming_even_lines_true(self):
        # 第 2、4 句末字 "流""愁" 同属第 7 组 -> 押韵
        sents = ["孤帆远影碧空尽。", "唯见长江天际流。",
                 "故人西辞黄鹤去。", "烟花三月下扬愁。"]
        self.assertTrue(check_rhyme(sents))

    def test_non_rhyming_even_lines_false(self):
        # 偶句末字 "山"(第0组) 与 "光"(第2组) 分属不同已知韵组 -> 判否
        sents = ["一二三四五。", "远上有寒山。", "六七八九十。", "春日见晴光。"]
        self.assertFalse(check_rhyme(sents))

    def test_one_known_one_unknown_is_true(self):
        # 关键语义：只要"所有已知韵组相同"即算押韵，未知字被跳过。
        # 偶句末字 "流"(第7组) 已知、"𬣟" 未知 -> known=[7] 单一 -> True
        sents = ["一二三四。", "长江天际流。", "五六七八。", "末字生僻𬣟。"]
        self.assertTrue(check_rhyme(sents))

    def test_fewer_than_two_even_ends_false(self):
        # 只有 1 个偶句末字，无法判定押韵
        self.assertFalse(check_rhyme(["白日依山尽。", "黄河入海流。"]))

    def test_all_unknown_chars_false(self):
        # 偶句末字都不在粗韵表里 -> 无已知韵组 -> 判否
        sents = ["首句。", "末字僻𬣟。", "三句。", "另一僻𬜬。"]
        self.assertFalse(check_rhyme(sents))

    def test_empty_list_false(self):
        self.assertFalse(check_rhyme([]))


class TestRepetitionRate(unittest.TestCase):
    def test_no_repeat_is_zero(self):
        self.assertEqual(repetition_rate("白日依山尽"), 0.0)

    def test_empty_is_zero(self):
        self.assertEqual(repetition_rate(""), 0.0)
        self.assertEqual(repetition_rate("，。！"), 0.0)

    def test_repeat_counts_extra_occurrences(self):
        # "山山山" -> 3 个字符，重复多出 2 个 -> 2/3
        self.assertAlmostEqual(repetition_rate("山山山"), 2.0 / 3.0, places=6)

    def test_only_hanzi_counted(self):
        # 标点不计入分母；"花花" -> 1 个重复 / 2 个汉字
        self.assertAlmostEqual(repetition_rate("花，花。"), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
