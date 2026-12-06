"""rhyme_eval 单元测试：修复后的押韵检测（独立可复用模块）。

锁定两处 bug 的修复语义：
1) 绝句（按短句取第 2、4 句末字）不再因"整句切分"而恒判 0；
2) 用中华新韵十四韵静态表查韵组，门/频 等常见字不再丢失。

并固化"可判定/不可判定"语义与押韵率分母（= 可判定样本数）。
使用手工小韵律表，不依赖 pypinyin / 大表，任何环境可跑。
"""
import unittest

import _support  # noqa: F401
from rhyme_eval import (
    ProsodyLoader,
    RhymeDetector,
    aggregate_rhyme,
    REASON_OK,
    REASON_INSUFFICIENT,
    REASON_ALL_UNKNOWN,
    REASON_EMPTY,
)
from prosody import ProsodyTable, RHYME_GROUP_NAMES, tone_to_level


def _entry(py, tone, rhyme):
    return {"pinyin": py, "tone": tone, "level": tone_to_level(tone),
            "rhyme": rhyme, "rhyme_name": RHYME_GROUP_NAMES.get(rhyme, "未知")}


def make_loader():
    """覆盖第 7(尤)、8(寒)、9(文)、10(唐) 几个韵部的小表。"""
    table = ProsodyTable({
        # 尤 (7)
        "流": _entry("liu", 2, 7), "楼": _entry("lou", 2, 7), "愁": _entry("chou", 2, 7),
        # 寒 (8)
        "山": _entry("shan", 1, 8), "寒": _entry("han", 2, 8),
        # 文 (9) —— 门/频 这种旧表漏收的常见韵脚
        "门": _entry("men", 2, 9), "频": _entry("pin", 2, 9), "深": _entry("shen", 1, 9),
        # 唐 (10)
        "光": _entry("guang", 1, 10), "长": _entry("chang", 2, 10),
    })
    return ProsodyLoader(table)


class TestProsodyLoader(unittest.TestCase):
    def setUp(self):
        self.loader = make_loader()

    def test_known_char_returns_group(self):
        self.assertEqual(self.loader.rhyme_group("流"), 7)
        self.assertEqual(self.loader.rhyme_group("门"), 9)   # 旧表漏收，新表命中

    def test_unknown_char_returns_zero(self):
        self.assertEqual(self.loader.rhyme_group("𬣟"), 0)

    def test_valid_group_bounds(self):
        self.assertTrue(ProsodyLoader.is_valid_group(1))
        self.assertTrue(ProsodyLoader.is_valid_group(14))
        self.assertFalse(ProsodyLoader.is_valid_group(0))
        self.assertFalse(ProsodyLoader.is_valid_group(15))

    def test_load_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            ProsodyLoader.load("/no/such/prosody_table.json")

    def test_exposes_tone_and_level(self):
        # Requirement 6.3：tone/level/rhyme 同源暴露，供后续平仄检测
        self.assertEqual(self.loader.level_of("山"), "平")
        self.assertEqual(self.loader.tone_of("寒"), 2)


class TestFootPositions(unittest.TestCase):
    def test_jueju_positions(self):
        self.assertEqual(RhymeDetector.foot_positions("5jj"), [2, 4])
        self.assertEqual(RhymeDetector.foot_positions("7jj"), [2, 4])

    def test_lushi_positions(self):
        self.assertEqual(RhymeDetector.foot_positions("5lv"), [2, 4, 6, 8])
        self.assertEqual(RhymeDetector.foot_positions("7lv"), [2, 4, 6, 8])

    def test_unknown_format_is_none(self):
        self.assertIsNone(RhymeDetector.foot_positions(None))
        self.assertIsNone(RhymeDetector.foot_positions("free"))


class TestJuejuNoLongerZero(unittest.TestCase):
    """核心回归：绝句押韵不再因整句切分而恒判 False。"""

    def setUp(self):
        self.det = RhymeDetector(make_loader())

    def test_rhyming_jueju_is_rhymed(self):
        # 第 2、4 短句末字 流(7)、楼(7) 同韵 -> 押韵且可判定
        text = "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"
        r = self.det.detect(text, "5jj")
        self.assertTrue(r.decidable)
        self.assertTrue(r.rhymed)
        self.assertEqual([f.char for f in r.feet], ["流", "楼"])

    def test_non_rhyming_jueju_is_not_rhymed(self):
        # 第 2、4 短句末字 流(7)、光(10) 不同韵 -> 不押韵但可判定
        text = "甲乙丙丁戊，子丑寅卯流。一二三四五，六七八九光。"
        r = self.det.detect(text, "5jj")
        self.assertTrue(r.decidable)
        self.assertFalse(r.rhymed)


class TestLushiUsesDenseTable(unittest.TestCase):
    def setUp(self):
        self.det = RhymeDetector(make_loader())

    def test_common_feet_now_recognized(self):
        # 偶句末字 门/频/深 均属 文(9)，旧表会漏收 门/频
        text = ("起句甲，相思入梦门。次句乙，新声出塞频。"
                "三句丙，孤灯照夜深。四句丁，远客倚长门。")
        r = self.det.detect(text, "5lv")
        self.assertTrue(r.decidable)
        self.assertTrue(r.rhymed)
        self.assertEqual(r.main_group, 9)


class TestUndecidableCases(unittest.TestCase):
    def setUp(self):
        self.det = RhymeDetector(make_loader())

    def test_empty_text(self):
        r = self.det.detect("，。！", "5jj")
        self.assertFalse(r.decidable)
        self.assertEqual(r.reason, REASON_EMPTY)

    def test_all_unknown_feet(self):
        # 偶句末字都不在表里 -> 全未知 -> 不可判定
        text = "首句甲，次句𬣟。三句乙，四句𬜬。"
        r = self.det.detect(text, "5jj")
        self.assertFalse(r.decidable)
        self.assertEqual(r.reason, REASON_ALL_UNKNOWN)

    def test_insufficient_feet(self):
        # 只够 1 个韵脚位置 -> 韵脚不足
        text = "白日依山尽，黄河入海流。"
        r = self.det.detect(text, "5jj")
        self.assertFalse(r.decidable)
        self.assertEqual(r.reason, REASON_INSUFFICIENT)

    def test_unknown_foot_excluded_not_fatal(self):
        # 一个有效(流=7)、一个未知 -> 有效韵脚仅 1 个 -> 不可判定（不足 2）
        text = "甲乙丙丁戊，子丑寅卯流。一二三四五，六七八九𬣟。"
        r = self.det.detect(text, "5jj")
        self.assertFalse(r.decidable)


class TestAggregate(unittest.TestCase):
    def setUp(self):
        self.det = RhymeDetector(make_loader())

    def test_rate_denominator_is_decidable_only(self):
        texts = [
            ("白日依山尽，黄河入海流。欲穷千里目，更上一层楼。", "5jj"),   # 押韵
            ("甲乙丙丁戊，子丑寅卯流。一二三四五，六七八九光。", "5jj"),   # 不押韵（可判定）
            ("，。！", "5jj"),                                          # 不可判定
        ]
        results = [self.det.detect(t, f) for t, f in texts]
        agg = aggregate_rhyme(results)
        self.assertEqual(agg["n_total"], 3)
        self.assertEqual(agg["n_decidable"], 2)
        self.assertEqual(agg["n_undecidable"], 1)
        self.assertEqual(agg["n_rhymed"], 1)
        self.assertAlmostEqual(agg["rhyme_rate"], 0.5, places=6)

    def test_all_undecidable_rate_is_none(self):
        results = [self.det.detect("，。", "5jj")]
        agg = aggregate_rhyme(results)
        self.assertIsNone(agg["rhyme_rate"])


if __name__ == "__main__":
    unittest.main()
