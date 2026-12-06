"""format_poem 纯函数单元测试：格式验证 / 短句切分 / 截断。

这些函数直接决定报告里的"格式合规率"指标，且不依赖 GPU/模型，毫秒级可测。
"""
import unittest

import _support  # noqa: F401  (把 src/ 加入 path)
from format_poem import (
    FORMAT_SPEC,
    split_phrases,
    trim_to_format,
    validate_format,
    _count_chars,
)

WUJUE = "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"   # 5jj，4 短句各 5 字
QIJUE = "朝辞白帝彩云间，千里江陵一日还。两岸猿声啼不住，轻舟已过万重山。"  # 7jj
WULU = ("国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。"
        "烽火连三月，家书抵万金。白头搔更短，浑欲不胜簪。")  # 5lv，8 短句各 5 字


class TestSplitPhrases(unittest.TestCase):
    def test_basic_split_strips_punctuation(self):
        self.assertEqual(split_phrases("白日依山尽，黄河入海流。"),
                         ["白日依山尽", "黄河入海流"])

    def test_multiple_punctuation_kinds(self):
        # 逗号/句号/问号/感叹号/分号/顿号都应作为分隔符
        self.assertEqual(split_phrases("春眠不觉晓？处处闻啼鸟！夜来风雨声；花落知多少、"),
                         ["春眠不觉晓", "处处闻啼鸟", "夜来风雨声", "花落知多少"])

    def test_empty_and_whitespace(self):
        self.assertEqual(split_phrases(""), [])
        self.assertEqual(split_phrases("，。！"), [])


class TestCountChars(unittest.TestCase):
    def test_counts_only_hanzi(self):
        self.assertEqual(_count_chars("白日依山尽"), 5)
        # 标点/空格/字母不计入
        self.assertEqual(_count_chars("白日, 依山 尽!"), 5)


class TestValidateFormat(unittest.TestCase):
    def test_wujue_valid(self):
        self.assertTrue(validate_format(WUJUE, "5jj"))

    def test_qijue_valid(self):
        self.assertTrue(validate_format(QIJUE, "7jj"))

    def test_wulu_valid(self):
        self.assertTrue(validate_format(WULU, "5lv"))

    def test_wrong_char_count_rejected(self):
        # 五言诗按七言判定应失败
        self.assertFalse(validate_format(WUJUE, "7jj"))

    def test_too_few_phrases_rejected(self):
        # 只有 2 个短句，按 5jj（需 4 句）应失败
        self.assertFalse(validate_format("白日依山尽，黄河入海流。", "5jj"))

    def test_unknown_format_passthrough_true(self):
        # 非法/未知格式不做校验，按约定返回 True
        self.assertTrue(validate_format(WUJUE, "free"))

    def test_extra_phrases_ok_if_prefix_matches(self):
        # 律诗（8 句）按绝句（4 句）判定：只看前 4 句，应通过
        self.assertTrue(validate_format(WULU, "5jj"))


class TestTrimToFormat(unittest.TestCase):
    def test_trim_keeps_target_phrase_count(self):
        # 把 8 句的律诗按 5jj 截断，应只保留前 4 个短句（2 个整句）
        trimmed = trim_to_format(WULU, "5jj")
        self.assertEqual(len(split_phrases(trimmed)), 4)
        self.assertTrue(validate_format(trimmed, "5jj"))

    def test_trim_unknown_format_returns_input(self):
        self.assertEqual(trim_to_format(WUJUE, "free"), WUJUE)

    def test_all_formats_have_spec(self):
        self.assertEqual(set(FORMAT_SPEC), {"5jj", "7jj", "5lv", "7lv"})


if __name__ == "__main__":
    unittest.main()
