"""v9 data helpers: 平仄谱(tone) + 标题(title) 条件的诗记录（主线 A + D）。

v9 在 v8（格式 + 韵部）基础上再加两维条件：
  - [TONE] 平仄谱 token（平起/仄起 × 入韵/不入韵 / 自由），由《平水韵》离线标注；
  - [TITLE] 标题/主题软提示（可选；标题数据由 build_title_map.py 从 chinese-poetry 还原）。

包裹格式（向后兼容，缺项自动省略，退化为 v8/v7 行为）：
    v7:  BOS [FMT] text EOS
    v8:  BOS [FMT][RHYME] text EOS
    v9:  BOS [FMT][RHYME][TONE] (标题 [TITLE])? text EOS

- [RHYME] 沿用 v8 的《中华新韵》十四韵 token（保留 v8 韵律可控能力，99% 命中）。
- [TONE]  为 v9 新增，用《平水韵》判定（含入声，纠正普通话误判）。
- 平仄/韵部双口径并存是有意为之：韵部 token 做「软条件」，
  平水韵在「约束解码」里做「硬约束」，两者互补。

架构（model.py）完全不变。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Iterable, Optional

from tokenizer import (
    BOS_TOKEN, EOS_TOKEN, TITLE_SEP_TOKEN,
    FMT_TOKEN_MAP, RHYME_TOKEN_MAP, TONE_TOKEN_MAP,
)
from format_poem import split_phrases
from prosody import ProsodyTable
from pingshui import PingshuiTable

# 标题最大保留汉字数（软提示，过长截断；去掉「赋得/奉和」等冗长前缀由 build_title_map 处理）
MAX_TITLE_CHARS = 12


@dataclass(frozen=True)
class TonePoemRecord:
    id: int
    fmt: str
    text: str
    rhyme: int            # 0=未判定, 1-14 中华新韵（沿用 v8）
    tone: int             # 1-5 平水韵平仄谱（5=自由/未定）
    title: str = ""       # 可选主题词；空串表示无标题

    @property
    def wrapped(self) -> str:
        fmt_tok = FMT_TOKEN_MAP.get(self.fmt, "")
        rhyme_tok = RHYME_TOKEN_MAP.get(self.rhyme, "") if self.rhyme else ""
        tone_tok = TONE_TOKEN_MAP.get(self.tone, "") if self.tone else ""
        title_seg = f"{self.title}{TITLE_SEP_TOKEN}" if self.title else ""
        return f"{BOS_TOKEN}{fmt_tok}{rhyme_tok}{tone_tok}{title_seg}{self.text}{EOS_TOKEN}"


def _clean_title(raw: str) -> str:
    if not raw:
        return ""
    # 仅保留汉字，截断到 MAX_TITLE_CHARS
    hz = "".join(c for c in raw if "一" <= c <= "鿿")
    return hz[:MAX_TITLE_CHARS]


def annotate_tone_title(
    poems: list,
    xinyun: ProsodyTable,
    pingshui: PingshuiTable,
    title_map: Optional[dict[str, str]] = None,
) -> list[TonePoemRecord]:
    """给 v7/v8 诗记录标注（中华新韵韵部 + 平水韵平仄谱 + 可选标题）。

    poems: 具有 .id/.fmt/.text 的记录列表（data_v7.PoemRecord 或 v8 记录）。
    title_map: {text -> 标题}；缺失则标题为空（退化为无标题）。
    """
    out: list[TonePoemRecord] = []
    title_map = title_map or {}
    for p in poems:
        phrases = split_phrases(p.text)
        rhyme = xinyun.poem_rhyme_group(phrases)
        tone = pingshui.tone_pattern(phrases)
        title = _clean_title(title_map.get(p.text, "")) if title_map else ""
        out.append(TonePoemRecord(id=p.id, fmt=p.fmt, text=p.text,
                                  rhyme=rhyme, tone=tone, title=title))
    return out


def poems_to_stream(poems: Iterable[TonePoemRecord]) -> str:
    return "".join(p.wrapped for p in poems)


def write_stream(path: str, poems: Iterable[TonePoemRecord]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(poems_to_stream(poems))


def dump_jsonl(path: str, poems: Iterable[TonePoemRecord]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in poems:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def count_tones(poems: Iterable[TonePoemRecord]) -> dict[str, int]:
    cnt: dict[str, int] = {str(t): 0 for t in range(1, 6)}
    for p in poems:
        cnt[str(p.tone)] += 1
    return cnt


def count_titled(poems: Iterable[TonePoemRecord]) -> int:
    return sum(1 for p in poems if p.title)


def subset_by_ids_v9(poems: list[TonePoemRecord], ids: Iterable[int]) -> list[TonePoemRecord]:
    by_id = {p.id: p for p in poems}
    return [by_id[i] for i in ids if i in by_id]
