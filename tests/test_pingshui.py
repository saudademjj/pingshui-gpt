"""平水韵表 (pingshui) 单元测试：平仄/入声/多音字/平声韵部/平仄谱判定。

用手工构造的小表测试，不依赖原始 JSON 与网络。锁定 v9 平仄谱(tone)
与约束解码所依赖的语义：入声归仄、多音字「可平可仄」、起式与入韵判定。
"""
import unittest

import _support  # noqa: F401
from pingshui import PingshuiTable


def make_table():
    """小表：含入声字(白)、多音字(看=平/仄)、纯平(东/山)、纯仄(上声/去声)。"""
    return PingshuiTable(
        table={
            "东": {"levels": ["平"], "tones": ["平"], "ping_groups": [1],
                   "ping_group_names": ["一东"], "groups": []},
            "风": {"levels": ["平"], "tones": ["平"], "ping_groups": [1],
                   "ping_group_names": ["一东"], "groups": []},
            "山": {"levels": ["平"], "tones": ["平"], "ping_groups": [27],
                   "ping_group_names": ["十五删"], "groups": []},
            "白": {"levels": ["仄"], "tones": ["入"], "ping_groups": [],
                   "ping_group_names": [], "groups": []},
            "看": {"levels": ["平", "仄"], "tones": ["平", "去"], "ping_groups": [14],
                   "ping_group_names": ["十四寒"], "groups": []},
            "上": {"levels": ["仄"], "tones": ["去"], "ping_groups": [],
                   "ping_group_names": [], "groups": []},
        },
        ping_group_names={1: "一东", 14: "十四寒", 27: "十五删"},
    )


class TestLevels(unittest.TestCase):
    def setUp(self):
        self.t = make_table()

    def test_ping(self):
        self.assertTrue(self.t.can_be_ping("东"))
        self.assertFalse(self.t.can_be_ze("东"))

    def test_rusheng_is_ze(self):
        # 入声字「白」普通话读 bái(平)，平水韵必须判仄
        self.assertTrue(self.t.can_be_ze("白"))
        self.assertFalse(self.t.can_be_ping("白"))
        self.assertTrue(self.t.has_rush("白"))

    def test_polyphonic_ambiguous(self):
        self.assertTrue(self.t.is_ambiguous("看"))
        self.assertTrue(self.t.can_be_ping("看"))
        self.assertTrue(self.t.can_be_ze("看"))
        self.assertEqual(self.t.level_of("看"), "兼")

    def test_unknown(self):
        self.assertEqual(self.t.levels_of("〇"), [])
        self.assertIsNone(self.t.level_of("〇"))


class TestPingGroups(unittest.TestCase):
    def setUp(self):
        self.t = make_table()

    def test_rhyme_of(self):
        self.assertEqual(self.t.rhyme_of("东"), 1)
        self.assertEqual(self.t.rhyme_of("山"), 27)
        self.assertEqual(self.t.rhyme_of("白"), 0)  # 无平声读音

    def test_poem_rhyme_group_voting(self):
        # 偶句末字 风(一东)、东(一东) -> 主韵部 1
        phrases = ["首句山", "次句风", "三句白", "四句东"]
        self.assertEqual(self.t.poem_rhyme_group(phrases), 1)


class TestTonePattern(unittest.TestCase):
    def setUp(self):
        self.t = make_table()

    def test_ping_qi_ru_yun(self):
        # 首句「东风...东」：第二字 风(平)=平起；末字 东(平)=入韵 -> 谱式 1
        phrases = ["东风山东", "白山东风"]
        self.assertEqual(self.t.tone_pattern(phrases), 1)

    def test_ze_qi_bu_ru_yun(self):
        # 首句「白白...白」：第二字 白(仄)=仄起；末字 白(仄)=不入韵 -> 谱式 4
        phrases = ["白白白白", "东风山东"]
        self.assertEqual(self.t.tone_pattern(phrases), 4)

    def test_ambiguous_second_char_is_free(self):
        # 第二字为多音字「看」无法确定起式 -> 自由(5)
        phrases = ["东看山东", "白白白白"]
        self.assertEqual(self.t.tone_pattern(phrases), 5)

    def test_empty_is_free(self):
        self.assertEqual(self.t.tone_pattern([]), 5)
        self.assertEqual(self.t.tone_pattern(["东"]), 5)  # 不足两字


if __name__ == "__main__":
    unittest.main()
