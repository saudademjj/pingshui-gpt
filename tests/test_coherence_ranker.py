"""coherence_ranker 单元测试：互斥词典 / 过渡词白名单 / 用字多样性 / 重排序。"""
import unittest

import _support  # noqa: F401
from coherence_ranker import CoherenceRanker


class TestConflictDetection(unittest.TestCase):
    def setUp(self):
        self.r = CoherenceRanker()

    def test_weather_conflict_rain_vs_moon(self):
        # 「雨夜」+「月明」同篇且无过渡词 -> 晴雨矛盾
        conflicts, has_trans = self.r.detect_conflicts("松风雨夜入松关，月明千里照孤山。")
        self.assertTrue(any("晴雨" in c for c in conflicts))
        self.assertFalse(has_trans)

    def test_transition_whitelist_suppresses_conflict(self):
        # 有「雨过」「初」过渡词 -> 不判矛盾
        conflicts, has_trans = self.r.detect_conflicts("雨过天晴云破处，月明初上海门山。")
        self.assertTrue(has_trans)
        self.assertEqual(conflicts, [])

    def test_season_conflict(self):
        conflicts, _ = self.r.detect_conflicts("秋风吹落叶，春色满园林。")
        self.assertTrue(any("季节" in c for c in conflicts))

    def test_no_conflict_clean_poem(self):
        conflicts, _ = self.r.detect_conflicts("春风吹柳绿，江上一帆轻。远客思归路，孤云入晚晴。")
        self.assertEqual(conflicts, [])


class TestDiversity(unittest.TestCase):
    def setUp(self):
        self.r = CoherenceRanker()

    def test_duplicate_chars_lower_score(self):
        dup = self.r.score("山山山山，水水水水。")
        clean = self.r.score("春风吹柳绿，江上一帆轻。")
        self.assertLess(dup.score, clean.score)
        self.assertGreater(dup.dup_char_rate, 0.5)


class TestRanking(unittest.TestCase):
    def setUp(self):
        self.r = CoherenceRanker()

    def test_best_picks_coherent(self):
        cands = [
            "松风雨夜入松关，月明千里照孤山。",        # 矛盾 + 重字
            "春风吹柳绿，江上一帆轻。远客思归路，孤云入晚晴。",  # 干净
        ]
        best, res = self.r.best(cands)
        self.assertEqual(best, cands[1])
        self.assertFalse(res.has_conflict)

    def test_rank_returns_sorted(self):
        cands = ["山山山山。", "春风吹柳绿，江上一帆轻。"]
        ranked = self.r.rank(cands)
        self.assertEqual(ranked[0][1], cands[1])
        # 分数降序
        self.assertGreaterEqual(ranked[0][2].score, ranked[1][2].score)


if __name__ == "__main__":
    unittest.main()
