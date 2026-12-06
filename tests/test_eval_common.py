"""eval_common.quality_summary 单元测试（#10）。

锁定修复后的口径：
- #1 exact_format_compliance / over_generation
- #2 押韵率以"可判定"样本为分母（rhyme_decidable）
- #4 with_rhyme_cond 的命中率/一致性聚合
- 安全除零（空格式分组不报错）
"""
import unittest

import _support  # noqa: F401
from eval_common import quality_summary

FORMATS = ["5jj", "7jj", "5lv", "7lv"]


def row(fmt, *, compliant=True, exact=True, over=False, rhymed=True,
        decidable=True, rep=0.0, sents=2, eos=True, illegal=0.0,
        hit=True, consist=1.0):
    return {
        "fmt_requested": fmt,
        "requested_compliant": compliant,
        "exact_compliant": exact,
        "over_generated": over,
        "rhymed": rhymed,
        "rhyme_decidable": decidable,
        "rep_rate": rep,
        "n_sentences": sents,
        "eos_ended": eos,
        "illegal_char_rate": illegal,
        "rhyme_cond_hit": hit,
        "rhyme_consistency": consist,
    }


class TestExactAndOverGeneration(unittest.TestCase):
    def test_exact_and_over_rates(self):
        sel = [
            row("5jj", exact=True, over=False),
            row("5jj", exact=False, over=True),
            row("5jj", exact=False, over=True),
            row("5jj", exact=True, over=False),
        ]
        s = quality_summary(sel, FORMATS, per_format=4, candidate_per_prompt=2)
        self.assertEqual(s["requested_format_compliance_rate"], 1.0)
        self.assertEqual(s["exact_format_compliance_rate"], 0.5)
        self.assertEqual(s["over_generation_rate"], 0.5)


class TestRhymeRateDecidableDenominator(unittest.TestCase):
    def test_undecidable_excluded_from_denominator(self):
        # 4 首：2 首可判定（1 押韵 1 不押韵），2 首不可判定 -> 押韵率应为 1/2
        sel = [
            row("5lv", rhymed=True, decidable=True),
            row("5lv", rhymed=False, decidable=True),
            row("5lv", rhymed=False, decidable=False),
            row("5lv", rhymed=False, decidable=False),
        ]
        s = quality_summary(sel, FORMATS, per_format=4, candidate_per_prompt=1)
        self.assertEqual(s["rhyme_rate"], 0.5)
        self.assertEqual(s["rhyme_n_decidable"], 2)

    def test_all_undecidable_gives_none(self):
        sel = [row("5jj", decidable=False) for _ in range(3)]
        s = quality_summary(sel, FORMATS, per_format=3, candidate_per_prompt=1)
        self.assertIsNone(s["rhyme_rate"])
        self.assertEqual(s["rhyme_n_decidable"], 0)

    def test_legacy_fallback_when_no_decidable_field(self):
        # 没有 rhyme_decidable 字段时回退到全样本为分母
        sel = [
            {"fmt_requested": "5jj", "requested_compliant": True, "rhymed": True,
             "rep_rate": 0, "n_sentences": 2, "eos_ended": True, "illegal_char_rate": 0},
            {"fmt_requested": "5jj", "requested_compliant": True, "rhymed": False,
             "rep_rate": 0, "n_sentences": 2, "eos_ended": True, "illegal_char_rate": 0},
        ]
        s = quality_summary(sel, FORMATS, per_format=2, candidate_per_prompt=1)
        self.assertEqual(s["rhyme_rate"], 0.5)


class TestRhymeCondAggregation(unittest.TestCase):
    def test_with_rhyme_cond(self):
        sel = [
            row("5lv", hit=True, consist=1.0),
            row("5lv", hit=False, consist=0.5),
        ]
        s = quality_summary(sel, FORMATS, per_format=2, candidate_per_prompt=1,
                            with_rhyme_cond=True)
        self.assertEqual(s["rhyme_cond_hit_rate"], 0.5)
        self.assertAlmostEqual(s["avg_rhyme_consistency"], 0.75)
        self.assertIn("rhyme_cond_hit_rate", s["format_breakdown"]["5lv"])

    def test_without_rhyme_cond_absent(self):
        sel = [row("5lv")]
        s = quality_summary(sel, FORMATS, per_format=1, candidate_per_prompt=1)
        self.assertNotIn("rhyme_cond_hit_rate", s)


class TestFormatBreakdownSafety(unittest.TestCase):
    def test_empty_format_skipped(self):
        # 只有 5jj 样本，其余格式不应在 breakdown 中（不会除零）
        sel = [row("5jj")]
        s = quality_summary(sel, FORMATS, per_format=1, candidate_per_prompt=1)
        self.assertEqual(set(s["format_breakdown"]), {"5jj"})


if __name__ == "__main__":
    unittest.main()
