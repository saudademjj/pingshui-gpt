"""基于《平水韵》的格律诊断 —— v9 校准口径

与 analyze_prosody_issues.py（中华新韵）同口径、同指标，但：
1. 平仄判定用平水韵（含入声）；多音字「可平可仄」时按「能满足要求即合格」处理，
   消除单一普通话读音造成的误判。
2. 押韵/出韵判定用平水韵 30 平声韵部；多音字把其所有平声韵部计入候选，
   只要存在一种读音落在主韵部即不算出韵（古人用韵正是按字的某个韵部）。

输出指标与中华新韵版完全一致，便于「同诗、两把尺子」对照，量化误判比例。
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
from pingshui import PingshuiTable

PINGSHUI = os.path.join(BASE, "data", "v9", "pingshui_table.json")


def _hanzi(s):
    return [c for c in s if "一" <= c <= "鿿"]


def _end_char(phrase: str) -> str:
    cs = _hanzi(phrase)
    return cs[-1] if cs else ""


def _strict_out_of_rhyme(tbl: PingshuiTable, end_chars: list[str], rhyme_pos: list[int],
                         first_is_rhyme_ping: bool) -> tuple[bool, int]:
    """v10 P0 严口径出韵判定。

    韵脚集合 = 偶句末字 ∪ (首句末字 if 可平/平收)。
    出韵 = 不存在一个被「所有韵脚」共享的平声韵部，且多音字救场超过上限。

    多音字救场上限：对每个韵脚先取「主候选韵部」（第一个平声韵部）；
    若所有韵脚的主候选无公共交集，则允许「至多一个韵脚」用其全部候选去桥接，
    寻找能让其余韵脚主候选 + 该韵脚某候选共享的公共韵部。
    需要两个及以上韵脚都靠非主候选桥接，即判出韵（杜绝多音字无限救场）。

    返回 (out_of_rhyme, main_group)。main_group 为命中的公共平声韵部（0 表示无）。
    """
    # 收集韵脚位置：偶句 + (首句若可平)
    foot_idx = list(rhyme_pos)
    if first_is_rhyme_ping:
        foot_idx = [0] + foot_idx

    cand_sets: list[set[int]] = []   # 每个韵脚的全部平声韵部候选
    main_cands: list[int] = []       # 每个韵脚的主候选（首个平声韵部）
    for i in foot_idx:
        ch = end_chars[i] if i < len(end_chars) else ""
        pg = tbl.ping_groups_of(ch)
        if pg:
            cand_sets.append(set(pg))
            main_cands.append(pg[0])
    if len(cand_sets) < 2:
        return False, (main_cands[0] if main_cands else 0)

    # 1) 全部用主候选即可统一 -> 不出韵
    common_main = set(main_cands)
    if len(common_main) == 1:
        return False, next(iter(common_main))

    # 2) 允许「一次跨部桥接」：固定其余韵脚用主候选，单独让一个韵脚用全部候选
    #    找一个 group g，使得「除某个韵脚外所有主候选 == g」且该韵脚候选含 g。
    from collections import Counter as _C
    cnt = _C(main_cands)
    # 若除恰好一个「离群」主候选外其余主候选一致，则尝试用该韵脚的候选集合桥接
    most_g, most_n = cnt.most_common(1)[0]
    n_foot = len(main_cands)
    if most_n == n_foot - 1:
        # 找到那个离群韵脚，看它的候选集合是否含 most_g
        for cs, mc in zip(cand_sets, main_cands):
            if mc != most_g and most_g in cs:
                return False, most_g  # 一次桥接成功
    # 3) 还有另一种桥接：所有韵脚的「候选集合交集」非空（每个都可选到同一部）
    inter = set.intersection(*cand_sets)
    if inter:
        # 但要求至多一个韵脚的「主候选」不在该公共部，否则视为多音字过度救场
        g0 = next(iter(inter))
        n_bridge = sum(1 for mc in main_cands if mc not in inter)
        if n_bridge <= 1:
            return False, g0
    return True, most_g


def analyze_poem(g, tbl: PingshuiTable, strict: bool = False):
    """返回单首诗的格律布尔诊断（多音字按可满足处理）。

    strict（v10 P0 严口径）：
    - 韵脚集合纳入「首句末字（若平收/可平，视为入韵）」，不再把首句排除在出韵判定外；
    - 出韵 = 不存在一个被「所有韵脚」共享的平声韵部（公共韵部为空即出韵），
      取代旧版「众数主韵部 + 个别韵脚不在主韵部才算出韵」的宽判；
    - 多音字救场设上限：仅允许「一次跨部桥接」——即至多一个韵脚靠它的非主候选
      韵部并入公共集合，超过一个则判出韵，杜绝多音字无限救场虚低出韵率。
    默认 strict=False 保持 v9 历史口径不变（便于「同诗两把尺子」对照与复现）。
    """
    fmt = g["format"]
    if fmt not in FORMAT_SPEC:
        return None
    cpp, n = FORMAT_SPEC[fmt]
    phrases = split_phrases(g["text"])[:n]
    if len(phrases) < n:
        return None

    positions = [2, 4] if cpp == 5 else [2, 4, 6]
    end_chars = [_end_char(p) for p in phrases]

    # 1. 韵脚押平声：偶数句末字「可为平」即算合格（多音字宽松）
    rhyme_pos = [i for i in range(len(phrases)) if (i + 1) % 2 == 0]
    rhyme_known = [end_chars[i] for i in rhyme_pos if tbl.levels_of(end_chars[i])]
    ping_rhyme = (len(rhyme_known) >= 2 and
                  all(tbl.can_be_ping(c) for c in rhyme_known))

    # 2. 白脚仄收：奇数句（除首句）末字「可为仄」
    bai_pos = [i for i in range(len(phrases)) if (i + 1) % 2 == 1 and i != 0]
    bai_known = [end_chars[i] for i in bai_pos if tbl.levels_of(end_chars[i])]
    ze_bai = (len(bai_known) >= 1 and all(tbl.can_be_ze(c) for c in bai_known))

    # ---- 3. 出韵判定 ----
    first_end = end_chars[0] if end_chars else ""
    first_is_rhyme_ping = bool(first_end and tbl.can_be_ping(first_end))

    if strict:
        out_of_rhyme, main_group = _strict_out_of_rhyme(tbl, end_chars, rhyme_pos,
                                                        first_is_rhyme_ping)
    else:
        # 旧（v9）宽口径：仅偶句末字投票出主韵部，个别韵脚不在主韵部才算出韵
        foot_groups = []
        for i in rhyme_pos:
            pg = set(tbl.ping_groups_of(end_chars[i]))
            if pg:
                foot_groups.append(pg)
        out_of_rhyme = False
        main_group = 0
        if len(foot_groups) >= 2:
            cnt = Counter()
            for pg in foot_groups:
                for g_ in pg:
                    cnt[g_] += 1
            main_group, hit = cnt.most_common(1)[0]
            out_of_rhyme = any(main_group not in pg for pg in foot_groups)

    # 4. 重韵：韵脚同字。七律/七绝首句常入韵，其末字也是韵脚，需一并计入，
    #    否则会漏判「首句与某偶句韵脚同字」（如「浓…浓」）。
    rhyme_idx = list(rhyme_pos)
    if first_end and first_is_rhyme_ping:
        first_groups = set(tbl.ping_groups_of(first_end))
        # 首句入韵判定：已知主韵部则要求落在主韵部；未知主韵部则要求与任一偶句韵脚同部
        if main_group:
            first_is_rhyme = main_group in first_groups
        else:
            foot_groups = [set(tbl.ping_groups_of(end_chars[i])) for i in rhyme_pos]
            first_is_rhyme = any(first_groups & pg for pg in foot_groups if pg)
        if first_is_rhyme:
            rhyme_idx = [0] + rhyme_idx
    rhyme_end_chars = [end_chars[i] for i in rhyme_idx if end_chars[i]]
    dup_rhyme = len(rhyme_end_chars) != len(set(rhyme_end_chars))

    # 5/6/7. 节奏点平仄（用「确定平仄」的字；多音字记为不确定，跳过）
    def fixed_level(ch):
        lv = tbl.levels_of(ch)
        return lv[0] if len(lv) == 1 else None

    rows = []
    for ph in phrases:
        cs = _hanzi(ph)
        rows.append([fixed_level(cs[p - 1]) if p - 1 < len(cs) else None
                     for p in positions])

    intra_ok = intra_total = 0
    for r in rows:
        for a, b in zip(r, r[1:]):
            if a and b:
                intra_total += 1
                intra_ok += int(a != b)
    dui_ok = dui_total = 0
    for i in range(0, len(rows) - 1, 2):
        a, b = rows[i][0], rows[i + 1][0]
        if a and b:
            dui_total += 1
            dui_ok += int(a != b)
    nian_ok = nian_total = 0
    for i in range(2, len(rows), 2):
        a, b = rows[i - 1][0], rows[i][0]
        if a and b:
            nian_total += 1
            nian_ok += int(a == b)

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


def summarize(model, rows, tbl: PingshuiTable, strict: bool = False):
    analyzed = []
    n_format_bad = 0
    for g in rows:
        a = analyze_poem(g, tbl, strict=strict)
        if a is None:
            n_format_bad += 1
        else:
            analyzed.append(a)
    n = len(analyzed)

    def rate(key):
        return sum(a[key] for a in analyzed) / n if n else 0.0

    def micro(ok, tot):
        o = sum(a[ok] for a in analyzed)
        t = sum(a[tot] for a in analyzed)
        return o / t if t else 0.0

    return {
        "model": model,
        "scheme": "平水韵(严口径)" if strict else "平水韵",
        "strict": strict,
        "n_total": len(rows),
        "n_format_bad": n_format_bad,
        "n_analyzed": n,
        "ping_rhyme_rate": rate("ping_rhyme"),
        "ze_bai_rate": rate("ze_bai"),
        "out_of_rhyme_rate": rate("out_of_rhyme"),
        "dup_rhyme_rate": rate("dup_rhyme"),
        "perfect_ge_rate": rate("perfect_ge"),
        "intra_alt_rate": micro("intra_ok", "intra_total"),
        "dui_rate": micro("dui_ok", "dui_total"),
        "nian_rate": micro("nian_ok", "nian_total"),
    }


if __name__ == "__main__":
    tbl = PingshuiTable.load(PINGSHUI)
    demo = [
        {"format": "5jj", "text": "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"},
        {"format": "5lv", "text": "国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。"
                                  "烽火连三月，家书抵万金。白头搔更短，浑欲不胜簪。"},
    ]
    # P1 隐性出韵示例（首句「开」灰韵 / 尾「师」支韵不同部）：严口径应判出韵
    demo.append(
        {"format": "7jj", "text": "桃花欲尽日初开，燕子归来旧垒台。一夜东风吹细雨，门前依旧忆君师。"})
    print("[宽口径]", summarize("demo", demo, tbl))
    print("[严口径]", summarize("demo", demo, tbl, strict=True))
    print("\n[逐首严口径出韵]")
    for g in demo:
        a = analyze_poem(g, tbl, strict=True)
        print(f"  out_of_rhyme={a['out_of_rhyme']} perfect_ge={a['perfect_ge']} | {g['text'][:16]}…")
