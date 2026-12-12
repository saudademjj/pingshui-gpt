"""Classical Song Ci Cilin Zhengyun (词林正韵) Rhyme Verifier + Regulated Couplet Antithesis (对仗) Scorer.

1. Cilin Zhengyun (《词林正韵》):
   Maps the 30 Pingshui level-tone rhyme groups (1..30 in `data/v9/pingshui_table.json`) deterministically
   onto the canonical 14 Song Ci level-tone rhyme groups (第一部至第十四部), plus Rush (入声) detection
   for oblique-rhyme cipai (满江红 / 念奴娇 / 永遇乐 etc.). Zero external dependencies!

2. Classical Couplet Antithesis (律诗颔联/颈联对仗):
   Evaluates regulated 5lv/7lv middle couplets (phrases 2-3 & 4-5) on:
   - Tonal opposition (平↔仄 across positions 2, 4, 6)
   - Zero repeated characters across the couplet
   - Classical poetic category alignment (numbers, colors, directions, seasons/time, nature/astronomy, flora)
   - Anti-cliche / non-redundant pairing
"""
from __future__ import annotations

import re
from collections import Counter

from format_poem import FORMAT_SPEC, split_phrases
from pingshui import PingshuiTable


# 30 Pingshui level-tone rhyme IDs (1..15 上平, 16..30 下平) -> 14 Cilin Zhengyun groups (1..14)
# 上平: 1东 2冬 3江 4支 5微 6鱼 7虞 8齐 9佳 10灰 11真 12文 13元 14寒 15删
# 下平: 16先 17萧 18肴 19豪 20歌 21麻 22阳 23庚 24青 25蒸 26尤 27侵 28覃 29盐 30咸
PINGSHUI_TO_CILIN_PING: dict[int, int] = {
    1: 1, 2: 1,                  # 第一部：东冬
    3: 2, 22: 2,                 # 第二部：江阳
    4: 3, 5: 3, 8: 3,            # 第三部：支微齐（及灰半）
    6: 4, 7: 4,                  # 第四部：鱼虞
    9: 5, 10: 5,                 # 第五部：佳灰
    11: 6, 12: 6,                # 第六部：真文（及元半）
    13: 7, 14: 7, 15: 7, 16: 7,  # 第七部：元寒删先
    17: 8, 18: 8, 19: 8,         # 第八部：萧肴豪
    20: 9,                       # 第九部：歌
    21: 10,                      # 第十部：麻
    23: 11, 24: 11, 25: 11,      # 第十一部：庚青蒸
    26: 12,                      # 第十二部：尤
    27: 13,                      # 第十三部：侵
    28: 14, 29: 14, 30: 14,      # 第十四部：覃盐咸
}

# Classical poetic semantic classes for couplet antithesis (对仗词类对齐)
_ANTITHESIS_CLASSES: list[set[str]] = [
    set("一二三四五六七八九十百千万双孤半几数重再"),                      # 数目字
    set("青红白黑绿黄碧紫金银朱翠丹苍素玄黛绛蓝绯"),                      # 颜色字
    set("东西南北上下左右前后内外远近高低深浅长短"),                        # 方位/尺度
    set("春夏秋冬朝暮早晚今古岁年日夜晓昏晴阴寒暖冷热"),                    # 时令/天时
    set("山水风云花月雪雨烟霞雾露霜电雷虹江海河湖溪泉石峰峦岭崖谷"),      # 自然山水
    set("松竹梅兰柳桃杏荷菊草木枝叶林树苔藤柏梧桐芭蕉"),                    # 草木花卉
    set("雁燕莺鸥鹤鹭猿蝉蝶蜂鱼龙马牛鹿犬鸦鹊鸟禽虫"),                      # 飞禽走兽
    set("舟船帆棹楼台亭阁殿寺庵馆桥城关塞村郭门窗帘户"),                    # 舟车建筑
    set("酒茶琴棋书画剑笛箫鼓钟磬灯烛香杯樽笺笔墨诗"),                      # 器物雅事
    set("心魂梦愁思情意泪眼眉鬓发颜声影迹身客僧人君"),                      # 人事身心
]


def _hanzi(s: str) -> str:
    return "".join(c for c in s if "\u4e00" <= c <= "\u9fff")


def cilin_ping_groups_of(ch: str, ps: PingshuiTable) -> set[int]:
    """Return all valid Cilin Zhengyun level-tone rhyme groups (1..14) for a character."""
    out: set[int] = set()
    for pg in ps.ping_groups_of(ch):
        cg = PINGSHUI_TO_CILIN_PING.get(pg)
        if cg is not None:
            out.add(cg)
    return out


def score_ci_cilin_rhyme(text: str, cipai: str, ps: PingshuiTable) -> dict:
    """Evaluate Song Ci rhyme coherence under 《词林正韵》 on sentence-ending (。！？) rhyme anchors."""
    sent_ends = [_hanzi(s)[-1] for s in re.split(r"[。！？!?]+", text) if _hanzi(s)]
    if len(sent_ends) < 2:
        return {"cilin_score": 0.0, "dup_rhyme_chars": 0, "n_anchors": len(sent_ends)}

    # Check duplicate rhyme character penalty (重韵)
    dup_chars = max(0, len(sent_ends) - len(set(sent_ends)))

    # 1) Level-tone Cilin group consistency
    cilin_sets = [cilin_ping_groups_of(c, ps) for c in sent_ends]
    votes = Counter(g for s in cilin_sets for g in s)
    best_ping_ratio = 0.0
    if votes:
        top_g = votes.most_common(1)[0][0]
        best_ping_ratio = sum(1 for s in cilin_sets if top_g in s) / len(sent_ends)

    # 2) Oblique-tone (仄韵) / Rush-tone (入声韵，如满江红/念奴娇/永遇乐) consistency
    ze_ratio = sum(1 for c in sent_ends if ps.can_be_ze(c)) / len(sent_ends)
    rush_ratio = sum(1 for c in sent_ends if ps.has_rush(c)) / len(sent_ends)

    # Cipai that canonically use Rush/Oblique rhymes (满江红/念奴娇/永遇乐/蝶恋花/渔家傲/苏幕遮/踏莎行)
    oblique_cipai = {"满江红", "念奴娇", "永遇乐", "蝶恋花", "渔家傲", "苏幕遮", "踏莎行"}
    rush_cipai = {"满江红", "念奴娇", "永遇乐"}
    if cipai in rush_cipai:
        # Reward either consistent Rush rhymes OR clean Oblique rhymes
        rhyme_coh = max(rush_ratio, 0.85 * ze_ratio)
    elif cipai in oblique_cipai:
        rhyme_coh = max(ze_ratio, 0.7 * best_ping_ratio)
    else:
        # Primarily level-tone (浣溪沙/鹧鸪天/水调歌头/江城子/临江仙/沁园春) or mixed (菩萨蛮/清平乐/西江月)
        rhyme_coh = max(best_ping_ratio, 0.75 * ze_ratio)

    score = max(0.0, min(1.0, rhyme_coh - 0.14 * dup_chars))
    return {
        "cilin_score": round(score, 4),
        "ping_cilin_ratio": round(best_ping_ratio, 4),
        "ze_ratio": round(ze_ratio, 4),
        "dup_rhyme_chars": dup_chars,
        "n_anchors": len(sent_ends),
    }


def _char_class_id(ch: str) -> int:
    for idx, cls in enumerate(_ANTITHESIS_CLASSES):
        if ch in cls:
            return idx
    return -1


def score_couplet_antithesis(line_a: str, line_b: str, ps: PingshuiTable) -> float:
    """Score classical antithesis (对仗) between two equal-length lines (5 or 7 hanzi)."""
    a, b = _hanzi(line_a), _hanzi(line_b)
    n = len(a)
    if n != len(b) or n not in (5, 7):
        return 0.0

    # 1. Exact duplicate characters across couplet (重字大忌)
    overlap = len(set(a) & set(b))
    dup_pen = 0.25 * overlap

    # 2. Tonal opposition (平↔仄) across all positions (stronger weight on 2, 4, 6 & tail)
    key_pos = (1, 3, 4) if n == 5 else (1, 3, 5, 6)
    opp_hits = 0
    for pos in key_pos:
        la, lb = set(ps.levels_of(a[pos])), set(ps.levels_of(b[pos]))
        if not la or not lb:
            opp_hits += 0.5
        elif ("平" in la and "仄" in lb) or ("仄" in la and "平" in lb):
            opp_hits += 1.0
    tone_opp = opp_hits / len(key_pos)

    # 3. Poetic semantic class alignment (数对数、色对色、山水对山水、草木对草木等)
    cls_checks = 0
    cls_hits = 0
    for i in range(n):
        ca, cb = _char_class_id(a[i]), _char_class_id(b[i])
        if ca >= 0 or cb >= 0:
            cls_checks += 1
            if ca == cb and a[i] != b[i]:
                cls_hits += 1
    sem_align = (cls_hits / cls_checks) if cls_checks > 0 else 0.45

    return round(max(0.0, min(1.0, 0.55 * tone_opp + 0.45 * sem_align - dup_pen)), 4)


def score_poem_antithesis(text: str, fmt: str, ps: PingshuiTable) -> float:
    """Evaluate 颔联 (lines 2-3) & 颈联 (lines 4-5) antithesis for 5lv/7lv regulated verse."""
    if fmt not in ("5lv", "7lv"):
        return 1.0
    phrases = [_hanzi(p) for p in split_phrases(text)]
    if len(phrases) != 8:
        return 0.0
    s_han = score_couplet_antithesis(phrases[2], phrases[3], ps)
    s_jing = score_couplet_antithesis(phrases[4], phrases[5], ps)
    return round(0.5 * (s_han + s_jing), 4)
