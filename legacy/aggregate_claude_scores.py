"""聚合并核查 Claude（外部模型）人工打分。

claude_scores.csv 是我（外部大模型）逐首阅读后给出的整体印象分（0-100）+ 短评。
本脚本：
  1. 核查覆盖：v7、v8 各 100 首，id 与生成文件一一对应，无缺漏无重复。
  2. 核查取值：分数在 [0,100]，format/prompt/rhyme 与生成文件一致。
  3. 汇总：分模型、分格式均分；与规则打分(score_poems)对照。
  4. 输出 claude_scoreboard.md（含 Top10）与 claude_summary.json。
"""
from __future__ import annotations
import csv
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(_HERE)

JUDGE = os.path.join(BASE, "outputs", "judge")
CLAUDE_CSV = os.path.join(JUDGE, "claude_scores.csv")
V7 = os.path.join(JUDGE, "v7_100.jsonl")
V8 = os.path.join(JUDGE, "v8_100.jsonl")
RULE_JSON = os.path.join(JUDGE, "scores.json")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    failures = []

    # 载入我的打分
    with open(CLAUDE_CSV, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["id"] = int(r["id"])
        r["claude_score"] = float(r["claude_score"])
        # CSV 用全局 id 1..200 保证唯一；v8 部分(101..200)映射回生成文件的 1..100
        r["gen_id"] = r["id"] - 100 if r["model"] == "v8" else r["id"]

    # 载入生成文件，建立 (model,id)->记录
    gen = {}
    for m, path in (("v7", V7), ("v8", V8)):
        for g in load_jsonl(path):
            gen[(m, g["id"])] = g

    # ---- 核查 1：覆盖 ----
    seen = set()
    for r in rows:
        key = (r["model"], r["gen_id"])
        if key in seen:
            failures.append(f"重复打分 {key}")
        seen.add(key)
        if key not in gen:
            failures.append(f"打分项 {key} 在生成文件中不存在")
    for key in gen:
        if key not in seen:
            failures.append(f"生成诗 {key} 缺少打分")
    for m in ("v7", "v8"):
        n = sum(1 for r in rows if r["model"] == m)
        if n != 100:
            failures.append(f"{m} 打分数 {n} != 100")

    # ---- 核查 2：取值与元数据一致 ----
    for r in rows:
        if not (0 <= r["claude_score"] <= 100):
            failures.append(f"{r['model']}#{r['id']} 分数越界 {r['claude_score']}")
        g = gen.get((r["model"], r["gen_id"]))
        if g:
            if r["format"] != g["format"]:
                failures.append(f"{r['model']}#{r['id']} format 不一致 "
                                f"({r['format']} vs {g['format']})")
            if r["prompt"] != g["prompt"]:
                failures.append(f"{r['model']}#{r['id']} prompt 不一致 "
                                f"({r['prompt']} vs {g['prompt']})")
            # 韵部（仅 v8）：CSV 写法如 "8寒"，比对编号
            if g.get("rhyme_requested"):
                want = str(g["rhyme_requested"])
                if not r["rhyme"].startswith(want):
                    failures.append(f"{r['model']}#{r['id']} 韵部不一致 "
                                    f"(CSV={r['rhyme']} gen={g['rhyme_requested']})")

    if failures:
        print(f"[FAIL] 核查未通过 {len(failures)} 项：")
        for x in failures[:50]:
            print("  -", x)
        sys.exit(1)

    # ---- 汇总 ----
    def avg(rs):
        return round(sum(r["claude_score"] for r in rs) / len(rs), 2) if rs else 0.0

    formats = ["5jj", "7jj", "5lv", "7lv"]
    summary = {}
    for m in ("v7", "v8"):
        mr = [r for r in rows if r["model"] == m]
        summary[m] = {
            "n": len(mr),
            "avg": avg(mr),
            "min": min(r["claude_score"] for r in mr),
            "max": max(r["claude_score"] for r in mr),
            "by_format": {fmt: {"n": len([r for r in mr if r["format"] == fmt]),
                                 "avg": avg([r for r in mr if r["format"] == fmt])}
                          for fmt in formats},
        }

    # 与规则打分对照
    rule = None
    if os.path.exists(RULE_JSON):
        with open(RULE_JSON, encoding="utf-8") as f:
            rule = json.load(f)["models"]

    with open(os.path.join(JUDGE, "claude_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary,
                   "rule_based_avg": {m: rule[m]["avg_total"] for m in ("v7", "v8")} if rule else None},
                  f, ensure_ascii=False, indent=2)

    # Markdown
    L = ["# v7 / v8 生成诗 —— 外部模型(Claude)打分表\n",
         "由外部大模型逐首通读后给出 0–100 整体印象分（综合格律、音韵、文采、意境、完成度），附一句点评。\n",
         "## 汇总\n",
         "| 模型 | 首数 | 均分 | 最低 | 最高 | 5jj | 7jj | 5lv | 7lv |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for m in ("v7", "v8"):
        s = summary[m]
        bf = s["by_format"]
        L.append(f"| {m} | {s['n']} | {s['avg']:.2f} | {s['min']:.0f} | {s['max']:.0f} | "
                 f"{bf['5jj']['avg']:.1f} | {bf['7jj']['avg']:.1f} | "
                 f"{bf['5lv']['avg']:.1f} | {bf['7lv']['avg']:.1f} |")
    if rule:
        L.append("\n## 与规则自动打分对照\n")
        L.append("| 模型 | 外部模型均分 | 规则自动均分 |")
        L.append("| --- | ---: | ---: |")
        for m in ("v7", "v8"):
            L.append(f"| {m} | {summary[m]['avg']:.2f} | {rule[m]['avg_total']:.2f} |")
    for m in ("v7", "v8"):
        mr = sorted([r for r in rows if r["model"] == m],
                    key=lambda r: r["claude_score"], reverse=True)[:10]
        L.append(f"\n## {m} 外部模型评分 Top 10\n")
        L.append("| 排名 | id | 格式 | prompt | 分数 | 点评 |")
        L.append("| ---: | ---: | --- | --- | ---: | --- |")
        for i, r in enumerate(mr, 1):
            g = gen[(m, r["gen_id"])]
            L.append(f"| {i} | {r['id']} | {r['format']} | {r['prompt']} | "
                     f"{r['claude_score']:.0f} | {r['comment']} |")
    with open(os.path.join(JUDGE, "claude_scoreboard.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    # console
    print("=" * 56)
    print("外部模型(Claude)打分 —— 核查通过")
    print("=" * 56)
    for m in ("v7", "v8"):
        s = summary[m]
        line = f"[{m}] 均分={s['avg']:.2f} (min {s['min']:.0f} / max {s['max']:.0f})"
        if rule:
            line += f"  | 规则自动均分={rule[m]['avg_total']:.2f}"
        print(line)
        bf = s["by_format"]
        print(f"     5jj={bf['5jj']['avg']:.1f} 7jj={bf['7jj']['avg']:.1f} "
              f"5lv={bf['5lv']['avg']:.1f} 7lv={bf['7lv']['avg']:.1f}")
    print("\n[ok] claude_scoreboard.md / claude_summary.json 已生成")


if __name__ == "__main__":
    main()
