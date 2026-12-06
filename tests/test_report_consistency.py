"""报告↔数据一致性回归测试。

把"实验报告.md 里的关键数字必须与源 JSON 一致"这条约束固化下来，
防止以后改报告或重训后数字静默漂移。若相关产物缺失则跳过（非致命）。
"""
import json
import os
import re
import unittest

import _support  # noqa: F401

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))


def load_json(rel):
    p = os.path.join(ROOT, rel)
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def read_report():
    p = os.path.join(ROOT, "实验报告.md")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return f.read()


class TestV8BestFinal(unittest.TestCase):
    def setUp(self):
        self.rep = load_json("outputs/v8_cv_report.json")
        if self.rep is None:
            self.skipTest("缺少 outputs/v8_cv_report.json")
        self.runs = {r["model_name"]: r for r in self.rep.get("runs", [])}

    def test_best_final_is_v8_base_final(self):
        finals = [r for r in self.rep["runs"] if str(r.get("fold")) == "final"
                  and r.get("holdout_loss") is not None]
        best = min(finals, key=lambda r: r["holdout_loss"])
        self.assertEqual(best["model_name"], "v8_base_final")

    def test_base_final_numbers(self):
        bf = self.runs["v8_base_final"]
        self.assertAlmostEqual(bf["holdout_loss"], 3.8466, places=3)
        self.assertEqual(bf["n_params"], 5608800)
        self.assertEqual(bf["step"], 16000)
        q = bf["quality_summary"]
        self.assertEqual(q["requested_format_compliance_rate"], 1.0)
        self.assertAlmostEqual(q["rhyme_cond_hit_rate"], 0.9775, places=3)


class TestExportedCheckpointMatchesBestFinal(unittest.TestCase):
    def test_mini_gpt_v8_is_base_final(self):
        try:
            import torch
        except Exception:
            self.skipTest("torch 不可用")
        a_path = os.path.join(ROOT, "checkpoints/mini_gpt_v8.pt")
        b_path = os.path.join(ROOT, "checkpoints/v8/v8_base_final.pt")
        if not (os.path.isfile(a_path) and os.path.isfile(b_path)):
            self.skipTest("缺少 v8 checkpoint")
        a = torch.load(a_path, map_location="cpu", weights_only=False)
        b = torch.load(b_path, map_location="cpu", weights_only=False)
        self.assertEqual(a.get("variant"), "v8_base")
        self.assertEqual(str(a.get("fold")), "final")
        # 权重和一致（导出 == base_final）
        sa = sum(float(v.float().sum()) for v in a["model_state"].values())
        sb = sum(float(v.float().sum()) for v in b["model_state"].values())
        self.assertAlmostEqual(sa, sb, places=2)


class TestReportNumbersMatchData(unittest.TestCase):
    def setUp(self):
        self.text = read_report()
        if self.text is None:
            self.skipTest("缺少 实验报告.md")
        self.rep = load_json("outputs/v8_cv_report.json")
        if self.rep is None:
            self.skipTest("缺少 outputs/v8_cv_report.json")

    def test_report_quotes_correct_v8_holdout(self):
        # 报告应出现 v8_base_final 的真实 holdout（动态读取，避免重跑后写死失配）
        runs = {r["model_name"]: r for r in self.rep["runs"]}
        holdout = runs["v8_base_final"]["holdout_loss"]
        self.assertIn(f"{holdout:.4f}", self.text)

    def test_report_quotes_correct_v7_holdout(self):
        self.assertIn("4.0009", self.text)

    def test_report_iteration_count_is_nine(self):
        # 标题/正文应已从"八次迭代"更新为"九次迭代"（v9 完成后）
        self.assertIn("九次迭代", self.text)
        self.assertNotIn("八次迭代演进", self.text)
        self.assertNotIn("七次迭代演进", self.text)

    def test_report_figure_refs_exist(self):
        # 报告引用的所有 figures/*.png 必须真实存在
        refs = re.findall(r"\(figures/([^)]+\.png)\)", self.text)
        self.assertTrue(refs, "报告里未找到任何图引用")
        for r in refs:
            p = os.path.join(ROOT, "figures", r)
            self.assertTrue(os.path.isfile(p), f"报告引用了不存在的图: {r}")


class TestV7RhymeRecompute(unittest.TestCase):
    """押韵率修正（issue 1）：报告引用的真实押韵率必须与重算 JSON 一致。"""

    def setUp(self):
        self.data = load_json("outputs/v7_rhyme_recompute.json")
        if self.data is None:
            self.skipTest("缺少 outputs/v7_rhyme_recompute.json")
        self.text = read_report()

    def test_overall_new_rate_is_70_2(self):
        o = self.data["overall"]
        self.assertAlmostEqual(o["new_rhyme_rate"], 0.7025, places=4)
        # 旧的坏指标应≈0.4775（用于对照）
        self.assertAlmostEqual(o["old_rhyme_rate"], 0.4775, places=4)
        self.assertEqual(o["new_n_decidable"], 400)

    def test_jueju_no_longer_zero(self):
        # 修复核心：绝句押韵率不再恒为 0
        self.assertEqual(self.data["by_format"]["5jj"]["old_rhyme_rate"], 0.0)
        self.assertGreater(self.data["by_format"]["5jj"]["new_rhyme_rate"], 0.5)
        self.assertEqual(self.data["by_format"]["7jj"]["old_rhyme_rate"], 0.0)
        self.assertGreater(self.data["by_format"]["7jj"]["new_rhyme_rate"], 0.5)

    def test_report_quotes_corrected_rhyme(self):
        if self.text is None:
            self.skipTest("缺少 实验报告.md")
        # 报告正文应引用修正后的 70.2%
        self.assertIn("70.2%", self.text)


class TestTrainingBudgetDisclosure(unittest.TestCase):
    """候选对比公平性披露（issue 2）：训练预算 JSON 必须存在且自洽。"""

    def setUp(self):
        self.v7 = load_json("outputs/v7_training_budget.json")
        self.v8 = load_json("outputs/v8_training_budget.json")
        if self.v7 is None or self.v8 is None:
            self.skipTest("缺少 training_budget JSON")

    def test_v8_deep_early_stopped_not_undertrained(self):
        # v8_deep 各 CV 折应被标记为早停（last_step < max_iters），而非欠训
        deep = next(r for r in self.v8["rows"] if r["variant"] == "v8_deep")
        self.assertEqual(deep["n_early_stopped"], deep["n_cv_folds"])
        self.assertLess(deep["best_step_mean"], deep["max_iters"])

    def test_budgets_differ_across_candidates(self):
        # 候选之间 batch/block/max_iters 确实不同（这正是要披露的点）
        rows = self.v8["rows"]
        blocks = {r["variant"]: r["block_size"] for r in rows}
        self.assertGreater(len(set(blocks.values())), 1)

    def test_base_is_most_trained(self):
        # v8_base 见过的 token 在 best 步最多，与"被选为最优"一致
        rows = {r["variant"]: r for r in self.v8["rows"]}
        base_tok = rows["v8_base"]["tokens_at_best_mean"]
        for v, r in rows.items():
            if v != "v8_base":
                self.assertGreaterEqual(base_tok, r["tokens_at_best_mean"])


if __name__ == "__main__":
    unittest.main()
