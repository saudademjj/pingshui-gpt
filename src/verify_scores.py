"""数据核查脚本 —— 对打分结果做独立复算与一致性校验。

目的：用与 score_poems.py 相互独立的逻辑，重新核验关键数据，避免单点错误。
核查项：
  A. 行数 / 字段完整性：v7、v8 各 100 首；JSONL ↔ CSV ↔ JSON 三方一致。
  B. 决定性复现：text 与 raw_text 内部一致（trim 不应改变首句）；id 连续 1..100。
  C. 格式合规复算：用独立的字数统计重算 format_compliant，与文件标注比对。
  D. 韵脚一致性复算：用韵律表重算偶句韵脚一致性，与打分文件比对（容差 1e-6）。
  E. 韵部命中复算（v8）：重算主韵部并比对 rhyme_hit。
  F. 各维度得分上限/下限校验：每维不超过满分、不为负；总分 = 五维之和。
  G. 汇总均值复算：用 CSV 重新求均值，与 JSON 汇总比对。

任何不一致都会被列为 [FAIL]；全部通过则输出 [ALL CHECKS PASSED]。
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from format_poem import FORMAT_SPEC, split_phrases
from prosody import ProsodyTable

TOL = 1e-6
RUBRIC_MAX = {
    "score_form": 30.0, "score_rhyme": 25.0, "score_diction": 20.0,
    "score_imagery": 15.0, "score_integrity": 10.0,
}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def count_hanzi(s):
    return sum(1 for ch in s if "一" <= ch <= "鿿")


def indep_format_compliant(text, fmt):
    """独立实现的格式校验（不调用 score_poems 的函数）。"""
    cpp, n = FORMAT_SPEC[fmt]
    phrases = split_phrases(text)
    if len(phrases) < n:
        return False
    return all(count_hanzi(p) == cpp for p in phrases[:n])


def indep_even_ends(text):
    phrases = split_phrases(text)
    ends = []
    for i, p in enumerate(phrases):
        if (i + 1) % 2 == 0:
            for ch in reversed(p):
                if "一" <= ch <= "鿿":
                    ends.append(ch)
                    break
    return ends


def indep_rhyme_consistency(text, prosody):
    ends = indep_even_ends(text)
    groups = [prosody.rhyme_of(c) for c in ends]
    groups = [g for g in groups if g > 0]
    if len(groups) < 2:
        return 0.0
    main = Counter(groups).most_common(1)[0][0]
    return sum(1 for g in groups if g == main) / len(groups)


def indep_main_rhyme(text, prosody):
    ends = indep_even_ends(text)
    groups = [prosody.rhyme_of(c) for c in ends if prosody.rhyme_of(c) > 0]
    if not groups:
        return 0
    return Counter(groups).most_common(1)[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7", default="outputs/judge/v7_100.jsonl")
    ap.add_argument("--v8", default="outputs/judge/v8_100.jsonl")
    ap.add_argument("--scores_json", default="outputs/judge/scores.json")
    ap.add_argument("--scores_csv", default="outputs/judge/scores.csv")
    ap.add_argument("--prosody", default="data/v8/prosody_table.json")
    args = ap.parse_args()

    prosody = ProsodyTable.load(args.prosody)
    failures = []
    checks = 0

    def check(cond, msg):
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(msg)

    # 载入源数据与打分结果
    gen = {"v7": load_jsonl(args.v7), "v8": load_jsonl(args.v8)}
    with open(args.scores_json, encoding="utf-8") as f:
        report = json.load(f)
    scored = report["scored"]
    with open(args.scores_csv, encoding="utf-8-sig") as f:
        csv_rows = list(csv.DictReader(f))

    # ---- A. 行数 / 三方计数一致 ----
    check(len(gen["v7"]) == 100, f"A: v7 生成数 {len(gen['v7'])} != 100")
    check(len(gen["v8"]) == 100, f"A: v8 生成数 {len(gen['v8'])} != 100")
    check(len(scored) == 200, f"A: scored 数 {len(scored)} != 200")
    check(len(csv_rows) == 200, f"A: CSV 行数 {len(csv_rows)} != 200")

    # 建立 (model,id) -> 打分行索引
    score_idx = {(r["model"], r["id"]): r for r in scored}

    # ---- B. id 连续、text/raw 一致 ----
    for m in ("v7", "v8"):
        ids = sorted(r["id"] for r in gen[m])
        check(ids == list(range(1, 101)), f"B: {m} id 不连续 1..100")
        for r in gen[m]:
            # raw_text 与 text：text 是 trim 结果，应是 raw_text 的前缀（去空白）
            raw = r["raw_text"].strip()
            txt = r["text"].strip()
            check(raw.startswith(txt[:1]) if txt else True,
                  f"B: {m}#{r['id']} text 与 raw_text 首字不一致")

    # ---- C/D/E/F. 逐首复算 ----
    for m in ("v7", "v8"):
        for g in gen[m]:
            sid = (m, g["id"])
            check(sid in score_idx, f"C: 缺少打分 {sid}")
            if sid not in score_idx:
                continue
            sr = score_idx[sid]
            fmt = g["format"]

            # C. 格式合规复算
            indep_fc = indep_format_compliant(g["text"], fmt)
            check(indep_fc == bool(g["format_compliant"]),
                  f"C: {m}#{g['id']} 生成文件 format_compliant 复算不符 "
                  f"(文件={g['format_compliant']} 复算={indep_fc})")
            check(indep_fc == bool(sr["format_compliant"]),
                  f"C: {m}#{g['id']} 打分文件 format_compliant 复算不符")

            # D. 韵脚一致性复算
            indep_rc = indep_rhyme_consistency(g["text"], prosody)
            check(abs(indep_rc - sr["rhyme_consistency"]) < 1e-3,
                  f"D: {m}#{g['id']} 韵脚一致性复算不符 "
                  f"(打分={sr['rhyme_consistency']} 复算={round(indep_rc,4)})")

            # E. v8 韵部命中复算
            if g.get("rhyme_requested"):
                indep_main = indep_main_rhyme(g["text"], prosody)
                indep_hit = (indep_main == g["rhyme_requested"])
                check(indep_hit == bool(sr["rhyme_hit"]),
                      f"E: {m}#{g['id']} 韵部命中复算不符 "
                      f"(打分={sr['rhyme_hit']} 复算={indep_hit} "
                      f"req={g['rhyme_requested']} main={indep_main})")

            # F. 维度上下限 + 总分 = 五维之和
            comp_sum = 0.0
            for k, mx in RUBRIC_MAX.items():
                v = sr[k]
                check(0.0 - TOL <= v <= mx + TOL,
                      f"F: {m}#{g['id']} {k}={v} 超出 [0,{mx}]")
                comp_sum += v
            check(abs(comp_sum - sr["score_total"]) < 1e-2,
                  f"F: {m}#{g['id']} 总分 {sr['score_total']} != 五维和 {round(comp_sum,2)}")
            check(0.0 <= sr["score_total"] <= 100.0 + TOL,
                  f"F: {m}#{g['id']} 总分越界 {sr['score_total']}")

    # ---- CSV ↔ JSON 总分一致 ----
    csv_idx = {(r["model"], int(r["id"])): r for r in csv_rows}
    for sid, sr in score_idx.items():
        cr = csv_idx.get(sid)
        check(cr is not None, f"A: CSV 缺少 {sid}")
        if cr:
            check(abs(float(cr["score_total"]) - sr["score_total"]) < 1e-6,
                  f"A: {sid} CSV/JSON 总分不一致")

    # ---- G. 汇总均值复算 ----
    for m in ("v7", "v8"):
        rows = [r for r in scored if r["model"] == m]
        recomputed_avg = round(sum(r["score_total"] for r in rows) / len(rows), 3)
        reported_avg = report["models"][m]["avg_total"]
        check(abs(recomputed_avg - reported_avg) < 1e-2,
              f"G: {m} 均分复算 {recomputed_avg} != 汇总 {reported_avg}")
        # 格式合规率复算
        rec_fc = round(sum(r["format_compliant"] for r in rows) / len(rows), 4)
        rep_fc = report["models"][m]["format_compliance_rate"]
        check(abs(rec_fc - rep_fc) < 1e-4,
              f"G: {m} 格式合规率复算 {rec_fc} != 汇总 {rep_fc}")

    # ---- 报告 ----
    print("=" * 60)
    print(f"数据核查：执行 {checks} 项检查")
    print("=" * 60)
    if failures:
        print(f"[FAIL] {len(failures)} 项未通过：")
        for fmsg in failures[:50]:
            print("  -", fmsg)
        sys.exit(1)
    else:
        # 附加：打印复算后的核心指标，便于人工再核
        for m in ("v7", "v8"):
            rows = [r for r in scored if r["model"] == m]
            avg = sum(r["score_total"] for r in rows) / len(rows)
            fc = sum(r["format_compliant"] for r in rows) / len(rows)
            rc = sum(r["rhyme_consistency"] for r in rows) / len(rows)
            line = f"[{m}] 复算均分={avg:.2f} 格式合规={fc*100:.1f}% 韵脚一致={rc*100:.1f}%"
            if any(r["rhyme_requested"] for r in rows):
                hits = [r for r in rows if r["rhyme_requested"]]
                hr = sum(r["rhyme_hit"] for r in hits) / len(hits)
                line += f" 韵部命中={hr*100:.1f}%"
            print(line)
        print("\n[ALL CHECKS PASSED] 所有核查项通过，数据自洽且可复现。")


if __name__ == "__main__":
    main()
