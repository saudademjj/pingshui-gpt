"""专业打分脚本 —— 对 v7 / v8 各 100 首生成诗进行多维评分。

评分采用「五项加权制」，总分 100，模拟古典诗词评审的关注维度：

  1. 格律工整 (Form)        30 分  —— 字数/句数是否符合所请求诗体；句长一致性。
  2. 音韵和谐 (Rhyme&Tone)  25 分  —— 偶句韵脚一致性、是否押平声韵、平仄收尾规整度；
                                       v8 额外考察「请求韵部命中」。
  3. 用词文采 (Diction)     20 分  —— 用字丰富度（不重复）、无生僻乱码、意象密度。
  4. 意境连贯 (Imagery)     15 分  —— 意象词密度 + 连贯度（避免机械重复同字收尾等）。
  5. 完成度 (Integrity)     10 分  —— 是否正常以 EOS 收束、无截断、无未知字。

所有客观维度均由《中华新韵》韵律表与格式校验函数精确计算，可复现。
脚本输出：
  - outputs/judge/scores.csv      逐首明细（机器可读，便于复核）
  - outputs/judge/scores.json     逐首明细 + 汇总（含分维度、分格式统计）
  - outputs/judge/scoreboard.md   人类可读打分表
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

from format_poem import FORMAT_SPEC, split_phrases, _split_sentences, _count_chars
from prosody import ProsodyTable, RHYME_GROUP_NAMES

# 常见诗词意象字（用于「意境」维度的密度估计，非穷举，仅作客观代理指标）
IMAGERY_CHARS = set(
    "月日风云山水江河海湖泉溪雨雪霜烟波涛潮"
    "春秋花草木叶松竹梅兰菊柳桃李荷莲"
    "鸟雁鹤莺燕鸥猿鱼蝶蜂鹿"
    "天地星辰夜晓暮晨暝霞光影"
    "楼台亭阁桥舟帆寺钟磬僧鹤琴"
    "愁思梦泪别离归乡客魂恨情"
    "酒诗书剑衣襟鬓发病老"
    "城关塞门径路阶庭窗帘户"
)


def last_hanzi(s: str) -> str:
    for ch in reversed(s):
        if "一" <= ch <= "鿿":
            return ch
    return ""


def even_end_chars(phrases: list[str]) -> list[str]:
    out = []
    for i, p in enumerate(phrases):
        if (i + 1) % 2 == 0:
            ch = last_hanzi(p)
            if ch:
                out.append(ch)
    return out


def distinct_ratio(text: str) -> float:
    chars = [c for c in text if "一" <= c <= "鿿"]
    if not chars:
        return 0.0
    return len(set(chars)) / len(chars)


def repetition_rate(text: str) -> float:
    chars = [c for c in text if "一" <= c <= "鿿"]
    if not chars:
        return 0.0
    cnt = Counter(chars)
    repeated = sum(v - 1 for v in cnt.values() if v > 1)
    return repeated / len(chars)


def imagery_density(text: str) -> float:
    chars = [c for c in text if "一" <= c <= "鿿"]
    if not chars:
        return 0.0
    hits = sum(1 for c in chars if c in IMAGERY_CHARS)
    return hits / len(chars)


def has_unknown(text: str) -> bool:
    # □ 是 decode 时未知字 / 截断的占位；UNK 也可能直接出现
    return ("□" in text) or ("\ufffd" in text) or ("<unk>" in text)


def duplicate_end_rate(end_chars: list[str]) -> float:
    """偶句韵脚出现重复同字的比例（合格律诗应避免重韵/同字）。"""
    if not end_chars:
        return 0.0
    cnt = Counter(end_chars)
    repeated = sum(v - 1 for v in cnt.values() if v > 1)
    return repeated / len(end_chars)


def score_poem(row: dict, prosody: ProsodyTable) -> dict:
    fmt = row["format"]
    text = row["text"]
    char_per, n_target = FORMAT_SPEC[fmt]
    phrases = split_phrases(text)
    n_phrases = len(phrases)

    # ---------- 客观特征 ----------
    # 句长正确数（前 n_target 句字数是否等于 char_per）
    correct_len = sum(1 for p in phrases[:n_target] if _count_chars(p) == char_per)
    len_consistency = correct_len / n_target if n_target else 0.0
    phrase_count_ok = (n_phrases == n_target)
    fully_compliant = bool(row.get("format_compliant"))

    end_chars = even_end_chars(phrases)
    rhyme_consistency = prosody.rhyme_consistency(phrases)
    rhyme_main = prosody.poem_rhyme_group(phrases)
    rhyme_req = row.get("rhyme_requested")
    rhyme_hit = bool(rhyme_req) and (rhyme_main == rhyme_req)

    # 押平声韵比例（古典近体诗以平声韵为正格）
    levels = [prosody.level_of(c) for c in end_chars]
    level_known = [l for l in levels if l]
    ping_end_ratio = (sum(1 for l in level_known if l == "平") / len(level_known)
                      if level_known else 0.0)

    rep = repetition_rate(text)
    distinct = distinct_ratio(text)
    img = imagery_density(text)
    unk = has_unknown(text)
    dup_end = duplicate_end_rate(end_chars)
    eos_ok = bool(row.get("eos_ended", True)) and not unk and phrase_count_ok

    # ---------- 维度打分 ----------
    # 1) 格律工整 (30)
    s_form = 0.0
    s_form += 18.0 * len_consistency           # 句长正确度
    s_form += 8.0 if phrase_count_ok else 0.0  # 句数正确
    s_form += 4.0 if fully_compliant else 0.0  # 完全合规额外分
    s_form = min(30.0, s_form)

    # 2) 音韵和谐 (25)
    s_rhyme = 0.0
    s_rhyme += 12.0 * rhyme_consistency        # 韵脚一致性
    s_rhyme += 5.0 * ping_end_ratio            # 押平声韵
    s_rhyme -= 4.0 * dup_end                   # 重韵/同字惩罚
    if rhyme_req:                              # v8：请求韵部命中
        s_rhyme += 8.0 if rhyme_hit else 0.0
    else:                                      # v7：无显式韵部，给与基础结构分
        s_rhyme += 8.0 * rhyme_consistency
    s_rhyme = max(0.0, min(25.0, s_rhyme))

    # 3) 用词文采 (20)
    s_diction = 0.0
    s_diction += 12.0 * distinct               # 用字丰富度
    s_diction += 5.0 * min(1.0, img / 0.5)     # 意象密度（0.5 封顶折算）
    s_diction += 3.0 if not unk else 0.0       # 无乱码
    s_diction -= 8.0 * rep                     # 重复字惩罚
    s_diction = max(0.0, min(20.0, s_diction))

    # 4) 意境连贯 (15)
    s_imagery = 0.0
    s_imagery += 9.0 * min(1.0, img / 0.45)    # 意象浓度
    s_imagery += 6.0 * (1.0 - dup_end)         # 收尾不机械重复
    s_imagery -= 6.0 * rep                     # 连贯：避免堆砌重复
    s_imagery = max(0.0, min(15.0, s_imagery))

    # 5) 完成度 (10)
    s_integrity = 0.0
    s_integrity += 6.0 if eos_ok else 0.0
    s_integrity += 4.0 if not unk else 0.0
    s_integrity = min(10.0, s_integrity)

    total = s_form + s_rhyme + s_diction + s_imagery + s_integrity

    # 各维度先四舍五入到两位，总分取「已四舍五入维度」之和，
    # 保证 总分 ≡ 五维显示值之和（避免独立取整带来的 0.01 偏差）。
    r_form = round(s_form, 2)
    r_rhyme = round(s_rhyme, 2)
    r_diction = round(s_diction, 2)
    r_imagery = round(s_imagery, 2)
    r_integrity = round(s_integrity, 2)
    r_total = round(r_form + r_rhyme + r_diction + r_imagery + r_integrity, 2)

    return {
        "id": row["id"],
        "model": row["model"],
        "format": fmt,
        "format_desc": row.get("format_desc"),
        "prompt": row["prompt"],
        "rhyme_requested": rhyme_req,
        "rhyme_name": row.get("rhyme_name"),
        "rhyme_main": rhyme_main,
        "rhyme_main_name": RHYME_GROUP_NAMES.get(rhyme_main, "未知"),
        "rhyme_hit": rhyme_hit,
        "n_phrases": n_phrases,
        "format_compliant": fully_compliant,
        "len_consistency": round(len_consistency, 4),
        "rhyme_consistency": round(rhyme_consistency, 4),
        "ping_end_ratio": round(ping_end_ratio, 4),
        "distinct_ratio": round(distinct, 4),
        "rep_rate": round(rep, 4),
        "imagery_density": round(img, 4),
        "dup_end_rate": round(dup_end, 4),
        "has_unknown": unk,
        "score_form": r_form,
        "score_rhyme": r_rhyme,
        "score_diction": r_diction,
        "score_imagery": r_imagery,
        "score_integrity": r_integrity,
        "score_total": r_total,
        "text": text,
    }


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize(scored: list[dict]) -> dict:
    n = len(scored)
    def avg(key):
        return round(sum(r[key] for r in scored) / n, 3) if n else 0.0
    summary = {
        "n": n,
        "avg_total": avg("score_total"),
        "avg_form": avg("score_form"),
        "avg_rhyme": avg("score_rhyme"),
        "avg_diction": avg("score_diction"),
        "avg_imagery": avg("score_imagery"),
        "avg_integrity": avg("score_integrity"),
        "format_compliance_rate": round(sum(r["format_compliant"] for r in scored) / n, 4),
        "avg_rhyme_consistency": avg("rhyme_consistency"),
        "avg_distinct_ratio": avg("distinct_ratio"),
        "avg_rep_rate": avg("rep_rate"),
        "avg_imagery_density": avg("imagery_density"),
        "n_unknown": sum(r["has_unknown"] for r in scored),
        "by_format": {},
    }
    if any(r["rhyme_requested"] for r in scored):
        hits = [r for r in scored if r["rhyme_requested"]]
        summary["rhyme_cond_hit_rate"] = round(sum(r["rhyme_hit"] for r in hits) / len(hits), 4)
    for fmt in FORMAT_SPEC:
        rows = [r for r in scored if r["format"] == fmt]
        if not rows:
            continue
        summary["by_format"][fmt] = {
            "n": len(rows),
            "avg_total": round(sum(r["score_total"] for r in rows) / len(rows), 3),
            "format_rate": round(sum(r["format_compliant"] for r in rows) / len(rows), 4),
            "avg_rhyme_consistency": round(sum(r["rhyme_consistency"] for r in rows) / len(rows), 4),
        }
    return summary


CSV_FIELDS = [
    "id", "model", "format", "format_desc", "prompt",
    "rhyme_requested", "rhyme_name", "rhyme_main", "rhyme_main_name", "rhyme_hit",
    "n_phrases", "format_compliant", "len_consistency", "rhyme_consistency",
    "ping_end_ratio", "distinct_ratio", "rep_rate", "imagery_density",
    "dup_end_rate", "has_unknown",
    "score_form", "score_rhyme", "score_diction", "score_imagery",
    "score_integrity", "score_total", "text",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7", default="outputs/judge/v7_100.jsonl")
    ap.add_argument("--v8", default="outputs/judge/v8_100.jsonl")
    ap.add_argument("--prosody", default="data/v8/prosody_table.json")
    ap.add_argument("--out_csv", default="outputs/judge/scores.csv")
    ap.add_argument("--out_json", default="outputs/judge/scores.json")
    ap.add_argument("--out_md", default="outputs/judge/scoreboard.md")
    args = ap.parse_args()

    prosody = ProsodyTable.load(args.prosody)

    all_scored = []
    per_model = {}
    for model, path in (("v7", args.v7), ("v8", args.v8)):
        rows = load_jsonl(path)
        scored = [score_poem(r, prosody) for r in rows]
        per_model[model] = {"scored": scored, "summary": summarize(scored)}
        all_scored.extend(scored)

    # CSV
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in all_scored:
            w.writerow({k: r.get(k) for k in CSV_FIELDS})

    # JSON
    report = {
        "rubric": {
            "格律工整 Form": 30, "音韵和谐 Rhyme&Tone": 25,
            "用词文采 Diction": 20, "意境连贯 Imagery": 15, "完成度 Integrity": 10,
        },
        "models": {m: per_model[m]["summary"] for m in per_model},
        "scored": all_scored,
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Markdown scoreboard
    lines = ["# v7 / v8 生成诗专业打分表\n",
             "评分制：格律工整(30) + 音韵和谐(25) + 用词文采(20) + 意境连贯(15) + 完成度(10) = 100\n"]
    lines.append("## 模型汇总\n")
    lines.append("| 模型 | 均分 | 格律 | 音韵 | 文采 | 意境 | 完成度 | 格式合规 | 韵脚一致 | 用字丰富 | 重复字率 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in ("v7", "v8"):
        s = per_model[m]["summary"]
        lines.append(
            f"| {m} | {s['avg_total']:.2f} | {s['avg_form']:.2f} | {s['avg_rhyme']:.2f} | "
            f"{s['avg_diction']:.2f} | {s['avg_imagery']:.2f} | {s['avg_integrity']:.2f} | "
            f"{s['format_compliance_rate']*100:.1f}% | {s['avg_rhyme_consistency']*100:.1f}% | "
            f"{s['avg_distinct_ratio']*100:.1f}% | {s['avg_rep_rate']*100:.1f}% |"
        )
    lines.append("")
    for m in ("v7", "v8"):
        s = per_model[m]["summary"]
        lines.append(f"## {m} 分格式均分\n")
        lines.append("| 格式 | n | 均分 | 格式合规 | 韵脚一致 |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for fmt, fs in s["by_format"].items():
            lines.append(f"| {fmt} | {fs['n']} | {fs['avg_total']:.2f} | "
                         f"{fs['format_rate']*100:.1f}% | {fs['avg_rhyme_consistency']*100:.1f}% |")
        if "rhyme_cond_hit_rate" in s:
            lines.append(f"\n请求韵部命中率：{s['rhyme_cond_hit_rate']*100:.1f}%")
        lines.append("")
    # Top 10 each
    for m in ("v7", "v8"):
        top = sorted(per_model[m]["scored"], key=lambda r: r["score_total"], reverse=True)[:10]
        lines.append(f"## {m} Top 10\n")
        lines.append("| 排名 | id | 格式 | prompt | 总分 | 正文 |")
        lines.append("| ---: | ---: | --- | --- | ---: | --- |")
        for rank, r in enumerate(top, 1):
            lines.append(f"| {rank} | {r['id']} | {r['format']} | {r['prompt']} | "
                         f"{r['score_total']:.2f} | {r['text']} |")
        lines.append("")
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # console
    print("=" * 60)
    print("专业打分完成")
    print("=" * 60)
    for m in ("v7", "v8"):
        s = per_model[m]["summary"]
        print(f"\n[{m}] n={s['n']} 均分={s['avg_total']:.2f}")
        print(f"  格律={s['avg_form']:.2f}/30 音韵={s['avg_rhyme']:.2f}/25 "
              f"文采={s['avg_diction']:.2f}/20 意境={s['avg_imagery']:.2f}/15 "
              f"完成度={s['avg_integrity']:.2f}/10")
        print(f"  格式合规={s['format_compliance_rate']*100:.1f}% "
              f"韵脚一致={s['avg_rhyme_consistency']*100:.1f}% "
              f"用字丰富={s['avg_distinct_ratio']*100:.1f}% "
              f"重复字率={s['avg_rep_rate']*100:.1f}%")
        if "rhyme_cond_hit_rate" in s:
            print(f"  请求韵部命中率={s['rhyme_cond_hit_rate']*100:.1f}%")
    print(f"\n[ok] CSV:  {args.out_csv}")
    print(f"[ok] JSON: {args.out_json}")
    print(f"[ok] MD:   {args.out_md}")


if __name__ == "__main__":
    main()
