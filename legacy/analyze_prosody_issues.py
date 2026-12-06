"""格律诊断 —— 用《中华新韵》韵律表量化近体诗的格律问题。

近体诗（绝句/律诗）的核心格律要求，逐项检测：
  1. 韵脚平声：偶数句末字应为「平」声（押平声韵为正格）。
  2. 白脚仄收：奇数句（首句可平可仄）末字应为「仄」声，与韵脚形成平仄对立。
  3. 不出韵：偶数句末字应同属一个韵部（用韵律表投票主韵部）。
  4. 不重韵：韵脚不应使用重复的同一个字。
  5. 节奏点平仄交替：每句第 2/4(/6) 字平仄应交替（「二四六分明」的简化检测）。
  6. 联内相对：一联上下句节奏点平仄应相反（对）。
  7. 联间相粘：下一联出句与上一联对句节奏点平仄应相同（粘）。

注：v7/v8 模型只学到字数/句数（v8 多学韵部），并未显式约束平仄/粘对，
因此本脚本量化的正是「模型未受约束维度」的实际表现，用于诚实评估残留问题。
"""
from __future__ import annotations
import json
import os
import sys
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from format_poem import FORMAT_SPEC, split_phrases
from prosody import ProsodyTable

JUDGE = os.path.join(BASE, "outputs", "judge")
PROSODY = os.path.join(BASE, "data", "v8", "prosody_table.json")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def hanzi(s):
    return [c for c in s if "一" <= c <= "鿿"]


def rhythm_levels(prosody, phrase, positions):
    """取句中指定位置(1-based)的平/仄，未知记 None。"""
    chars = hanzi(phrase)
    out = []
    for p in positions:
        if p - 1 < len(chars):
            out.append(prosody.level_of(chars[p - 1]))
        else:
            out.append(None)
    return out


def analyze_poem(g, prosody):
    fmt = g["format"]
    cpp, n = FORMAT_SPEC[fmt]
    phrases = split_phrases(g["text"])[:n]
    if len(phrases) < n:
        return None  # 格式不符，单独统计

    # 节奏点位置：五言看 2/4；七言看 2/4/6
    positions = [2, 4] if cpp == 5 else [2, 4, 6]

    # 句末平仄
    end_levels = []
    end_chars = []
    for ph in phrases:
        cs = hanzi(ph)
        if cs:
            end_chars.append(cs[-1])
            end_levels.append(prosody.level_of(cs[-1]))
        else:
            end_chars.append("")
            end_levels.append(None)

    # 1. 韵脚平声：偶数句(下标1,3,5,7)末字为平
    rhyme_pos = [i for i in range(len(phrases)) if (i + 1) % 2 == 0]
    rhyme_levels = [end_levels[i] for i in rhyme_pos]
    rhyme_known = [l for l in rhyme_levels if l]
    ping_rhyme = all(l == "平" for l in rhyme_known) and len(rhyme_known) >= 2

    # 2. 白脚仄收：奇数句(下标2,4,6，即第3/5/7句；首句除外)末字为仄
    bai_pos = [i for i in range(len(phrases)) if (i + 1) % 2 == 1 and i != 0]
    bai_levels = [end_levels[i] for i in bai_pos]
    bai_known = [l for l in bai_levels if l]
    ze_bai = all(l == "仄" for l in bai_known) and len(bai_known) >= 1

    # 3. 出韵：偶句末字韵部
    rhyme_groups = [prosody.rhyme_of(end_chars[i]) for i in rhyme_pos]
    rhyme_groups = [r for r in rhyme_groups if r > 0]
    out_of_rhyme = False
    main = 0
    if len(rhyme_groups) >= 2:
        main = Counter(rhyme_groups).most_common(1)[0][0]
        out_of_rhyme = any(r != main for r in rhyme_groups)

    # 4. 重韵：韵脚同字。首句入韵时其末字也是韵脚，需一并计入避免漏判。
    rhyme_idx = list(rhyme_pos)
    first_end = end_chars[0] if end_chars else ""
    if first_end:
        first_group = prosody.rhyme_of(first_end)
        first_is_rhyme = (
            first_group > 0
            and end_levels[0] == "平"
            and (first_group == main if main else first_group in rhyme_groups)
        )
        if first_is_rhyme:
            rhyme_idx = [0] + rhyme_idx
    rhyme_end_chars = [end_chars[i] for i in rhyme_idx if end_chars[i]]
    dup_rhyme = len(rhyme_end_chars) != len(set(rhyme_end_chars))

    # 5/6/7. 节奏点平仄
    rows = [rhythm_levels(prosody, ph, positions) for ph in phrases]
    # 句内交替：相邻节奏点应平仄相反
    intra_ok = 0
    intra_total = 0
    for r in rows:
        for a, b in zip(r, r[1:]):
            if a and b:
                intra_total += 1
                if a != b:
                    intra_ok += 1
    # 联内相对：同一联(0-1),(2-3)... 第二字平仄相反
    dui_ok = 0
    dui_total = 0
    for i in range(0, len(rows) - 1, 2):
        a, b = rows[i][0], rows[i + 1][0]  # 第2字
        if a and b:
            dui_total += 1
            if a != b:
                dui_ok += 1
    # 联间相粘：下一联出句(2,4,6行)与上一联对句(1,3,5行)第二字相同
    nian_ok = 0
    nian_total = 0
    for i in range(2, len(rows), 2):
        a, b = rows[i - 1][0], rows[i][0]
        if a and b:
            nian_total += 1
            if a == b:
                nian_ok += 1

    return {
        "ping_rhyme": ping_rhyme,
        "ze_bai": ze_bai,
        "out_of_rhyme": out_of_rhyme,
        "dup_rhyme": dup_rhyme,
        "intra_ok": intra_ok, "intra_total": intra_total,
        "dui_ok": dui_ok, "dui_total": dui_total,
        "nian_ok": nian_ok, "nian_total": nian_total,
        "perfect_ge": ping_rhyme and ze_bai and not out_of_rhyme and not dup_rhyme,
    }


def summarize(model, rows, prosody):
    n_total = len(rows)
    analyzed = []
    n_format_bad = 0
    for g in rows:
        a = analyze_poem(g, prosody)
        if a is None:
            n_format_bad += 1
        else:
            analyzed.append(a)
    n = len(analyzed)
    def rate(key):
        return sum(a[key] for a in analyzed) / n if n else 0.0
    intra_ok = sum(a["intra_ok"] for a in analyzed)
    intra_total = sum(a["intra_total"] for a in analyzed)
    dui_ok = sum(a["dui_ok"] for a in analyzed)
    dui_total = sum(a["dui_total"] for a in analyzed)
    nian_ok = sum(a["nian_ok"] for a in analyzed)
    nian_total = sum(a["nian_total"] for a in analyzed)
    return {
        "model": model,
        "n_total": n_total,
        "n_format_bad": n_format_bad,
        "n_analyzed": n,
        "ping_rhyme_rate": rate("ping_rhyme"),
        "ze_bai_rate": rate("ze_bai"),
        "out_of_rhyme_rate": rate("out_of_rhyme"),
        "dup_rhyme_rate": rate("dup_rhyme"),
        "perfect_ge_rate": rate("perfect_ge"),
        "intra_alt_rate": intra_ok / intra_total if intra_total else 0.0,
        "dui_rate": dui_ok / dui_total if dui_total else 0.0,
        "nian_rate": nian_ok / nian_total if nian_total else 0.0,
    }


def main():
    prosody = ProsodyTable.load(PROSODY)
    results = {}
    for m in ("v7", "v8"):
        rows = load_jsonl(os.path.join(JUDGE, f"{m}_100.jsonl"))
        results[m] = summarize(m, rows, prosody)

    print("=" * 64)
    print("格律诊断（基于《中华新韵》韵律表，100 首/模型）")
    print("=" * 64)
    hdr = ("指标", "v7", "v8")
    print(f"{hdr[0]:<22}{hdr[1]:>10}{hdr[2]:>10}")
    def line(label, key, pct=True):
        a, b = results["v7"][key], results["v8"][key]
        if pct:
            print(f"{label:<24}{a*100:>9.1f}%{b*100:>9.1f}%")
        else:
            print(f"{label:<24}{a:>10}{b:>10}")
    line("格式不符(首数)", "n_format_bad", pct=False)
    line("韵脚押平声率", "ping_rhyme_rate")
    line("白脚仄收率", "ze_bai_rate")
    line("出韵率(↓越低越好)", "out_of_rhyme_rate")
    line("重韵率(↓越低越好)", "dup_rhyme_rate")
    line("句内节奏点交替率", "intra_alt_rate")
    line("联内相对率(对)", "dui_rate")
    line("联间相粘率(粘)", "nian_rate")
    line("完全合格律率", "perfect_ge_rate")

    with open(os.path.join(JUDGE, "prosody_issues.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[ok] {os.path.join(JUDGE, 'prosody_issues.json')}")


if __name__ == "__main__":
    main()
