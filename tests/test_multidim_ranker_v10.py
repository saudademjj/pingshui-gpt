"""v10 主线 C：MultiDimRanker（合掌 / 雅俗 OOD / 起承转合 / 跳脱）测试。"""
import unittest

import _support  # noqa: F401
from coherence_ranker import MultiDimRanker, CoherenceRanker


class TestParallelism(unittest.TestCase):
    def setUp(self):
        self.mr = MultiDimRanker()

    def test_hezhang_detected(self):
        # 颔联同位「愁/恨」「看/望」「孤/独」同义场重复 -> 合掌
        poem = ("江楼独倚晚，望断水云间。愁看孤雁远，恨望独云还。"
                "客心随逝水，归梦绕家山。何处堪惆怅，斜阳满旧关。")
        r = self.mr.score_full(poem, fmt="5lv")
        self.assertTrue(r.semantic_parallel)
        self.assertGreaterEqual(len(r.parallel_hits), 2)

    def test_normal_parallel_not_flagged(self):
        # 山居秋暝颔颈联：正常工稳对仗，不应误判合掌
        poem = ("空山新雨后，天气晚来秋。明月松间照，清泉石上流。"
                "竹喧归浣女，莲动下渔舟。随意春芳歇，王孙自可留。")
        r = self.mr.score_full(poem, fmt="5lv")
        self.assertFalse(r.semantic_parallel)


class TestAbruptReferent(unittest.TestCase):
    def setUp(self):
        self.mr = MultiDimRanker()

    def test_abrupt_jun_fang(self):
        poem = "空山新雨后，天气晚来秋。明月松间照，何意入君房。"
        r = self.mr.score_full(poem, fmt="7jj")
        self.assertTrue(r.abrupt_referent)

    def test_no_abrupt_when_referent_present_before(self):
        # 「君」在前文已出现，则末句出现不算凭空引入
        poem = "忆君青草渡，别后几回看。明月随君去，何时入梦端。"
        r = self.mr.score_full(poem, fmt="7jj")
        self.assertFalse(r.abrupt_referent)


class TestOODBigram(unittest.TestCase):
    def setUp(self):
        self.mr = MultiDimRanker()

    def test_ood_present(self):
        # 生造组合应抬高 OOD 率（若 n-gram 表存在）
        if not self.mr.bigrams:
            self.skipTest("no ngram table")
        weird = self.mr.ood_bigram_rate("龘龘朤朤，槑槑兲兲。")
        natural = self.mr.ood_bigram_rate("春风又绿江南岸，明月何时照我还。")
        self.assertGreaterEqual(weird, natural)


class TestBackwardCompat(unittest.TestCase):
    def test_multidim_is_coherence_ranker(self):
        mr = MultiDimRanker()
        self.assertIsInstance(mr, CoherenceRanker)
        # 旧 score 接口仍可用
        r = mr.score("春风吹柳绿，江上一帆轻。")
        self.assertTrue(hasattr(r, "score"))


if __name__ == "__main__":
    unittest.main()
