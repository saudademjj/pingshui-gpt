"""评测公共逻辑（消除 v7 / v8 / v8_fast 三处重复，#7）。

把"分格式 + 整体的质量汇总"抽到一处，所有评测脚本共用同一口径，
避免任何指标定义被改一处漏两处而静默漂移。

押韵率口径（#2）：分母为"可判定"样本（rhyme_decidable=True），与
rhyme_eval.aggregate_rhyme 一致；不可判定（绝句韵脚不足/全未知字）不计入。
"""
from __future__ import annotations

from typing import Iterable


def _safe_div(num: float, den: float):
    return (num / den) if den else None


def _rhyme_rate(rows: list[dict]):
    """以"可判定"样本为分母计算押韵率；若该批无 rhyme_decidable 字段则回退到
    "全样本为分母"的旧口径（兼容缺韵律表的降级路径）。返回 (rate, n_decidable)。"""
    has_decidable = any("rhyme_decidable" in r for r in rows)
    if has_decidable:
        decidable = [r for r in rows if r.get("rhyme_decidable")]
        rhymed = sum(1 for r in decidable if r.get("rhymed"))
        return _safe_div(rhymed, len(decidable)), len(decidable)
    # 旧口径回退
    n = len(rows)
    return (_safe_div(sum(1 for r in rows if r.get("rhymed")), n), n)


def quality_summary(selected: list[dict], formats: list[str], *,
                    per_format: int, candidate_per_prompt: int,
                    with_rhyme_cond: bool = False) -> dict:
    """从已选样本计算统一的质量摘要。

    with_rhyme_cond=True 时额外汇总 v8 的韵律条件命中率 / 押韵一致性。
    """
    n = len(selected)
    rhyme_rate, n_decidable = _rhyme_rate(selected)
    summary = {
        "n_samples": n,
        "per_format": per_format,
        "candidate_per_prompt": candidate_per_prompt,
        "requested_format_compliance_rate": _safe_div(
            sum(r["requested_compliant"] for r in selected), n),
        # #1：未截断口径——原文即规整 / 过度生成
        "exact_format_compliance_rate": _safe_div(
            sum(1 for r in selected if r.get("exact_compliant")), n),
        "over_generation_rate": _safe_div(
            sum(1 for r in selected if r.get("over_generated")), n),
        # #2：押韵率（可判定为分母）
        "rhyme_rate": rhyme_rate,
        "rhyme_n_decidable": n_decidable,
        "avg_rep_rate": _safe_div(sum(r["rep_rate"] for r in selected), n),
        "avg_sentences": _safe_div(sum(r["n_sentences"] for r in selected), n),
        "eos_end_rate": _safe_div(sum(r["eos_ended"] for r in selected), n),
        "illegal_char_rate": _safe_div(sum(r["illegal_char_rate"] for r in selected), n),
        "format_breakdown": {},
    }
    if with_rhyme_cond:
        summary["rhyme_cond_hit_rate"] = _safe_div(
            sum(r["rhyme_cond_hit"] for r in selected), n)
        summary["avg_rhyme_consistency"] = _safe_div(
            sum(r["rhyme_consistency"] for r in selected), n)

    for fmt in formats:
        rows = [r for r in selected if r["fmt_requested"] == fmt]
        if not rows:
            continue
        fr_rate, fr_dec = _rhyme_rate(rows)
        block = {
            "n": len(rows),
            "format_rate": _safe_div(sum(r["requested_compliant"] for r in rows), len(rows)),
            "exact_format_rate": _safe_div(
                sum(1 for r in rows if r.get("exact_compliant")), len(rows)),
            "over_generation_rate": _safe_div(
                sum(1 for r in rows if r.get("over_generated")), len(rows)),
            "rhyme_rate": fr_rate,
            "rhyme_n_decidable": fr_dec,
            "avg_rep_rate": _safe_div(sum(r["rep_rate"] for r in rows), len(rows)),
            "eos_end_rate": _safe_div(sum(r["eos_ended"] for r in rows), len(rows)),
        }
        if with_rhyme_cond:
            block["rhyme_cond_hit_rate"] = _safe_div(
                sum(r["rhyme_cond_hit"] for r in rows), len(rows))
            block["avg_rhyme_consistency"] = _safe_div(
                sum(r["rhyme_consistency"] for r in rows), len(rows))
        summary["format_breakdown"][fmt] = block
    return summary
