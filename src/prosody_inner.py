"""v11 主线 I：近体诗句中平仄、孤平/三平调检测与宋词词牌句式谱。

在 v10 平水韵句末严口径基础上，补齐近体诗「句内格律」与「词牌结构」两块短板：
1. 「一三五不论，二四六分明」：按标准四谱检查五言第 2/4 位、七言第 2/4/6 位平仄；
2. 犯孤平检测：平收韵句（五言平平仄仄平、七言仄仄平平仄仄平）中除韵脚外再无平声；
3. 三平调 / 三仄尾检测：句末连续三纯平或三纯仄；
4. 16 个高频宋词词牌标准分句字数谱校验（`CIPAI_SPECS` + `validate_cipai`）。

所有判断均基于 `PingshuiTable` 的多音字集合（可平可仄字不误杀），可直接作为
约束解码 v3、多维重排序与 GRPO 强化学习的硬指标 Reward。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from format_poem import FORMAT_SPEC, split_phrases
from pingshui import PingshuiTable


# ---------- 近体诗标准四谱句式模板（按句序 0-based）----------
# 编号沿用 tokenizer.py / pingshui.py 的 TONE_TOKEN_MAP：
#   1: 平起首句入韵   2: 平起首句不入韵
#   3: 仄起首句入韵   4: 仄起首句不入韵
# 每个模板用 "平"/"仄" 表示理想正格（检查时重点核对关键位 2/4/6）。

_FIVE_LINES = {
    "A": "平平仄仄平",  # 平起平收（韵）
    "B": "平平平仄仄",  # 平起仄收（白）
    "C": "仄仄仄平平",  # 仄起平收（韵）
    "D": "仄仄平平仄",  # 仄起仄收（白）
}

_SEVEN_LINES = {
    "A": "仄仄平平仄仄平",  # 仄起平收（对应五言平起平收）
    "B": "仄仄平平平仄仄",  # 仄起仄收
    "C": "平平仄仄仄平平",  # 平起平收
    "D": "平平仄仄平平仄",  # 平起仄收
}

# 五言四谱（前 4 句为绝句；律诗 8 句即前 4 句循环一次，且首句入韵仅作用于第一句）
_FIVE_PATTERNS: dict[int, list[str]] = {
    1: ["A", "C", "D", "A", "B", "C", "D", "A"],  # 平起入韵
    2: ["B", "C", "D", "A", "B", "C", "D", "A"],  # 平起不入韵
    3: ["C", "A", "B", "C", "D", "A", "B", "C"],  # 仄起入韵
    4: ["D", "A", "B", "C", "D", "A", "B", "C"],  # 仄起不入韵
}

# 七言四谱（注意：七言「平起」指第 2 字为平，对应 _SEVEN_LINES 的 C/D）
_SEVEN_PATTERNS: dict[int, list[str]] = {
    1: ["C", "A", "B", "C", "D", "A", "B", "C"],  # 平起入韵（首句 平平仄仄仄平平）
    2: ["D", "A", "B", "C", "D", "A", "B", "C"],  # 平起不入韵（首句 平平仄仄平平仄）
    3: ["A", "C", "D", "A", "B", "C", "D", "A"],  # 仄起入韵（首句 仄仄平平仄仄平）
    4: ["B", "C", "D", "A", "B", "C", "D", "A"],  # 仄起不入韵（首句 仄仄平平平仄仄）
}


def line_template(cpp: int, tone_pattern: int, line_idx: int) -> Optional[str]:
    """返回指定每句字数(5/7)、平仄谱(1-4)与句序(0-based)的标准平仄串。"""
    if tone_pattern not in (1, 2, 3, 4) or cpp not in (5, 7):
        return None
    seq = _FIVE_PATTERNS[tone_pattern] if cpp == 5 else _SEVEN_PATTERNS[tone_pattern]
    table = _FIVE_LINES if cpp == 5 else _SEVEN_LINES
    code = seq[line_idx % len(seq)]
    return table[code]


def expected_inner_level(cpp: int, tone_pattern: int, line_idx: int, char_idx: int) -> Optional[str]:
    """返回句内关键位（五言 1,3 / 七言 1,3,5，0-based）要求的平仄；非关键位返回 None。"""
    tmpl = line_template(cpp, tone_pattern, line_idx)
    if tmpl is None:
        return None
    key_positions = (1, 3) if cpp == 5 else (1, 3, 5)
    if char_idx not in key_positions:
        return None
    return tmpl[char_idx]


def _hanzi_only(s: str) -> str:
    return "".join(c for c in s if "\u4e00" <= c <= "\u9fff")


def _char_matches(ch: str, req: str, ps: PingshuiTable) -> bool:
    levels = ps.levels_of(ch)
    if not levels:
        return True  # 未收录生僻字不误杀
    return req in levels


def _is_strict_ping(ch: str, ps: PingshuiTable) -> bool:
    levels = ps.levels_of(ch)
    return bool(levels) and set(levels) == {"平"}


def _is_strict_ze(ch: str, ps: PingshuiTable) -> bool:
    levels = ps.levels_of(ch)
    return bool(levels) and set(levels) == {"仄"}


def detect_guping(line: str, ps: PingshuiTable) -> bool:
    """检测经典「犯孤平」：平收韵句（五言平平仄仄平 / 七言仄仄平平仄仄平）中，
    除末字韵脚外，整句不存在任何可平字（五言看第 1,2 位；七言看第 3,4 位，
    即首字或第 3 字改仄后若第 2/4 位又不可平，且无拗救）。
    """
    hz = _hanzi_only(line)
    n = len(hz)
    if n not in (5, 7):
        return False
    # 仅针对平收句
    if not ps.can_be_ping(hz[-1]):
        return False
    # 五言：若第 3/4 位可仄（构成 * * 仄 仄 平），而第 1/2 位均纯仄 -> 犯孤平
    if n == 5:
        if ps.can_be_ze(hz[2]) and ps.can_be_ze(hz[3]):
            if _is_strict_ze(hz[0], ps) and not ps.can_be_ping(hz[1]):
                return True
            # 典型孤平：仄平仄仄平（第 1 字纯仄，第 2 字平，第 3/4 字纯仄，且无拗救）
            if _is_strict_ze(hz[0], ps) and _is_strict_ze(hz[2], ps) and _is_strict_ze(hz[3], ps):
                return True
    # 七言：前 2 字仄起（第 2 字纯仄），第 5/6 字纯仄，第 3 字又纯仄 -> 仄仄仄平仄仄平（孤平）
    if n == 7:
        if _is_strict_ze(hz[1], ps) and _is_strict_ze(hz[2], ps) and _is_strict_ze(hz[4], ps) and _is_strict_ze(hz[5], ps):
            return True
    return False


def detect_san_ping_tail(line: str, ps: PingshuiTable) -> bool:
    """检测句末「三平调」（连续三字均为纯平声，近体诗大忌）。"""
    hz = _hanzi_only(line)
    if len(hz) < 3:
        return False
    return all(_is_strict_ping(c, ps) for c in hz[-3:])


def detect_san_ze_tail(line: str, ps: PingshuiTable) -> bool:
    """检测句末「三仄尾」（连续三字均为纯仄声）。"""
    hz = _hanzi_only(line)
    if len(hz) < 3:
        return False
    return all(_is_strict_ze(c, ps) for c in hz[-3:])


@dataclass
class InnerProsodyReport:
    best_pattern: int
    key_pos_total: int
    key_pos_hits: int
    key_pos_rate: float
    guping_lines: list[int] = field(default_factory=list)
    san_ping_lines: list[int] = field(default_factory=list)
    san_ze_lines: list[int] = field(default_factory=list)
    score: float = 1.0


def analyze_inner_prosody(
    text: str,
    fmt: str,
    ps: PingshuiTable,
    tone_pattern: Optional[int] = None,
) -> Optional[InnerProsodyReport]:
    """对一首近体诗做句内关键位平仄 + 孤平 + 三平调/三仄尾检测。"""
    spec = FORMAT_SPEC.get(fmt)
    if spec is None:
        return None
    cpp, n_phrases = spec
    phrases = [_hanzi_only(p) for p in split_phrases(text)]
    if len(phrases) != n_phrases or any(len(p) != cpp for p in phrases):
        return None

    candidate_patterns = [tone_pattern] if tone_pattern in (1, 2, 3, 4) else [1, 2, 3, 4]
    key_positions = (1, 3) if cpp == 5 else (1, 3, 5)

    best_pat = candidate_patterns[0]
    best_hits = -1
    total = n_phrases * len(key_positions)
    for pat in candidate_patterns:
        hits = 0
        for li, line in enumerate(phrases):
            tmpl = line_template(cpp, pat, li)
            assert tmpl is not None
            for pos in key_positions:
                if _char_matches(line[pos], tmpl[pos], ps):
                    hits += 1
        if hits > best_hits:
            best_hits = hits
            best_pat = pat

    guping = [li for li, line in enumerate(phrases) if detect_guping(line, ps)]
    san_ping = [li for li, line in enumerate(phrases) if detect_san_ping_tail(line, ps)]
    san_ze = [li for li, line in enumerate(phrases) if detect_san_ze_tail(line, ps)]

    key_rate = best_hits / max(total, 1)
    # 综合句内格律分 [0, 1]：三平调扣分最重，孤平次之，三仄尾轻微扣分
    penalty = 0.25 * len(san_ping) + 0.18 * len(guping) + 0.06 * len(san_ze)
    score = max(0.0, min(1.0, key_rate - penalty))
    return InnerProsodyReport(
        best_pattern=best_pat,
        key_pos_total=total,
        key_pos_hits=best_hits,
        key_pos_rate=round(key_rate, 4),
        guping_lines=guping,
        san_ping_lines=san_ping,
        san_ze_lines=san_ze,
        score=round(score, 4),
    )


# ---------- 16 个高频宋词词牌标准分句字数谱 ----------

CIPAI_SPECS: dict[str, list[int]] = {
    "浣溪沙": [7, 7, 7, 7, 7, 7],
    "菩萨蛮": [7, 7, 5, 5, 5, 5, 5, 5],
    "清平乐": [4, 5, 7, 6, 6, 6, 6, 6],
    "西江月": [6, 6, 7, 6, 6, 6, 7, 6],
    "临江仙": [7, 6, 7, 5, 5, 7, 6, 7, 5, 5],
    "蝶恋花": [7, 4, 5, 7, 7, 7, 4, 5, 7, 7],
    "渔家傲": [7, 7, 7, 3, 7, 7, 7, 7, 3, 7],
    "苏幕遮": [3, 3, 4, 5, 7, 4, 5, 3, 3, 4, 5, 7, 4, 5],
    "鹧鸪天": [7, 7, 7, 7, 3, 3, 7, 7, 7],
    "踏莎行": [4, 4, 7, 7, 7, 4, 4, 7, 7, 7],
    "江城子": [7, 3, 3, 4, 5, 7, 3, 3, 7, 3, 3, 4, 5, 7, 3, 3],
    "满江红": [4, 7, 7, 7, 8, 7, 7, 3, 5, 3, 3, 5, 5, 8, 7, 7, 3, 5],
    "水调歌头": [5, 5, 6, 5, 6, 6, 5, 5, 5, 3, 3, 3, 4, 7, 6, 6, 5, 5, 5],
    "念奴娇": [4, 3, 6, 4, 5, 4, 4, 5, 4, 4, 6, 6, 4, 5, 4, 4, 5, 4, 6],
    "永遇乐": [4, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4, 5, 4, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4, 5],
    "沁园春": [4, 4, 4, 5, 4, 4, 4, 4, 7, 4, 5, 4, 6, 4, 4, 4, 5, 4, 4, 4, 4, 7, 4, 5, 4],
}


def validate_cipai(text: str, cipai: str) -> dict:
    """评估词作与指定词牌标准分句字数谱的吻合度（返回句数、字数差与综合分 [0, 1]）。"""
    spec = CIPAI_SPECS.get(cipai)
    phrases = [_hanzi_only(p) for p in re.split(r"[，,。！？!?；;、\n]+", text) if _hanzi_only(p)]
    got_lens = [len(p) for p in phrases]
    if spec is None:
        return {"known_cipai": False, "got_lens": got_lens, "expected_lens": None, "score": 0.0, "exact": False}

    tot_expected = sum(spec)
    tot_got = sum(got_lens)
    char_ratio = max(0.0, 1.0 - abs(tot_got - tot_expected) / max(tot_expected, 1))

    paired = min(len(spec), len(got_lens))
    line_matches = sum(1 for i in range(paired) if spec[i] == got_lens[i])
    line_ratio = line_matches / max(len(spec), len(got_lens), 1)
    exact = (got_lens == spec)
    score = round(0.65 * line_ratio + 0.35 * char_ratio, 4)
    return {
        "known_cipai": True,
        "cipai": cipai,
        "exact": exact,
        "expected_lens": spec,
        "got_lens": got_lens,
        "line_match_rate": round(line_ratio, 4),
        "score": score,
    }
