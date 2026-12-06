"""prosody 单元测试：韵部映射 / 平仄 / 主韵部投票 / 押韵一致性。

ProsodyTable 用手工构造的小表测试，**不依赖 pypinyin**（pypinyin 仅本机数据
准备阶段用）。这样测试在任何环境都能跑，并锁定 v8 命中率/一致性所依赖的语义。
"""
import unittest

import _support  # noqa: F401
from prosody import (
    ProsodyTable,
    RHYME_GROUP_NAMES,
    N_RHYME_GROUPS,
    pinyin_to_rhyme,
    tone_to_level,
)


def make_table():
    """构造一个小韵律表：覆盖第 8(寒)、10(唐)、12(齐) 三个韵部的若干字。"""
    def entry(py, tone, rhyme):
        return {"pinyin": py, "tone": tone, "level": tone_to_level(tone),
                "rhyme": rhyme, "rhyme_name": RHYME_GROUP_NAMES.get(rhyme, "未知")}
    return ProsodyTable({
        "山": entry("shan", 1, 8),   # 寒
        "看": entry("kan", 4, 8),    # 寒
        "寒": entry("han", 2, 8),    # 寒
        "光": entry("guang", 1, 10), # 唐
        "长": entry("chang", 2, 10), # 唐
        "齐": entry("qi", 2, 12),    # 齐
    })


class TestPinyinToRhyme(unittest.TestCase):
    def test_known_finals(self):
        self.assertEqual(pinyin_to_rhyme("shan", "shan"), 8)    # an -> 寒
        self.assertEqual(pinyin_to_rhyme("guang", "guang"), 10) # ang -> 唐
        self.assertEqual(pinyin_to_rhyme("hong", "hong"), 11)   # ong -> 庚

    def test_zhi_chi_shi_group(self):
        # 整体认读音节归到第 13(支)
        for s in ("zhi", "chi", "shi", "ri", "zi", "ci", "si"):
            self.assertEqual(pinyin_to_rhyme(s, s), 13)

    def test_yu_as_v(self):
        # ju/qu/xu 的 u 实为 ü -> 第 12(齐)
        self.assertEqual(pinyin_to_rhyme("ju", "ju"), 12)

    def test_unknown_returns_zero(self):
        self.assertEqual(pinyin_to_rhyme("", ""), 0)


class TestToneToLevel(unittest.TestCase):
    def test_ping(self):
        self.assertEqual(tone_to_level(1), "平")
        self.assertEqual(tone_to_level(2), "平")

    def test_ze(self):
        self.assertEqual(tone_to_level(3), "仄")
        self.assertEqual(tone_to_level(4), "仄")
        self.assertEqual(tone_to_level(5), "仄")  # 轻声粗略记为仄


class TestProsodyTableQuery(unittest.TestCase):
    def setUp(self):
        self.tbl = make_table()

    def test_rhyme_of_known_and_unknown(self):
        self.assertEqual(self.tbl.rhyme_of("山"), 8)
        self.assertEqual(self.tbl.rhyme_of("不在表里"[0]), 0)  # 未知字 -> 0

    def test_level_of(self):
        self.assertEqual(self.tbl.level_of("山"), "平")  # shan1
        self.assertEqual(self.tbl.level_of("看"), "仄")  # kan4
        self.assertIsNone(self.tbl.level_of("罕"))       # 不在表里

    def test_last_hanzi_static(self):
        self.assertEqual(ProsodyTable._last_hanzi("远上寒山。"), "山")
        self.assertEqual(ProsodyTable._last_hanzi("，。"), "")


class TestPoemRhymeGroup(unittest.TestCase):
    def setUp(self):
        self.tbl = make_table()

    def test_voting_picks_majority(self):
        # 偶数句(第2、4句)末字 山(8)、寒(8) -> 主韵部 8
        phrases = ["首句光", "次句山", "三句长", "四句寒"]
        self.assertEqual(self.tbl.poem_rhyme_group(phrases), 8)

    def test_voting_with_one_off_rhyme(self):
        # 偶句末字 山(8)、寒(8)、光(10) -> 多数为 8
        phrases = ["a山", "b山", "c长", "d寒", "e齐", "f光"]
        # 偶数位(索引1,3,5)= 山(8)、寒(8)、光(10) -> 8 占多数
        self.assertEqual(self.tbl.poem_rhyme_group(phrases), 8)

    def test_no_known_rhyme_returns_zero(self):
        phrases = ["首句甲", "次句乙"]  # 末字都不在表里
        self.assertEqual(self.tbl.poem_rhyme_group(phrases), 0)


class TestRhymeConsistency(unittest.TestCase):
    def setUp(self):
        self.tbl = make_table()

    def test_all_same_group_is_one(self):
        # 偶句末字 山(8)、寒(8) 全同 -> 1.0
        phrases = ["首句光", "次句山", "三句长", "四句寒"]
        self.assertEqual(self.tbl.rhyme_consistency(phrases), 1.0)

    def test_partial_consistency(self):
        # 偶句末字 山(8)、寒(8)、光(10) -> 主韵部8占 2/3
        phrases = ["a甲", "b山", "c甲", "d寒", "e甲", "f光"]
        self.assertAlmostEqual(self.tbl.rhyme_consistency(phrases), 2.0 / 3.0, places=6)

    def test_fewer_than_two_known_is_zero(self):
        # 关键约定：少于 2 个已知韵脚返回 0.0（而非 1.0）
        phrases = ["首句光", "次句山"]  # 仅 1 个偶句末字
        self.assertEqual(self.tbl.rhyme_consistency(phrases), 0.0)


class TestRhymeGroupConstants(unittest.TestCase):
    def test_fourteen_groups_plus_unknown(self):
        self.assertEqual(N_RHYME_GROUPS, 14)
        # 0..14 共 15 个名字（含 0 号未知）
        self.assertEqual(len(RHYME_GROUP_NAMES), 15)
        self.assertEqual(RHYME_GROUP_NAMES[0], "未知")


if __name__ == "__main__":
    unittest.main()
