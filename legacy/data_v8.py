"""v8 data helpers: rhyme-conditioned poem records.

v8 reuses v7 的诗级别划分（同一套 poems / splits），唯一的差异是在
BOS + 格式 token 之后再插入一个"韵部 token"（《中华新韵》十四韵），
让模型学习"格式 + 韵部"双重条件生成。

包裹格式：
    v7:  BOS [FMT] text EOS
    v8:  BOS [FMT] [RHYME] text EOS

韵部由整首诗偶数句末字投票决定（见 prosody.ProsodyTable.poem_rhyme_group）。
若无法判定（韵部=0），则不插入韵部 token，退化为 v7 行为，保证鲁棒。
架构（model.py）完全不变。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Iterable

from tokenizer import BOS_TOKEN, EOS_TOKEN, FMT_TOKEN_MAP, RHYME_TOKEN_MAP
from data_v7 import FORMAT_ORDER, count_formats, subset_by_ids  # noqa: F401
from format_poem import split_phrases
from prosody import ProsodyTable


@dataclass(frozen=True)
class RhymePoemRecord:
    id: int
    fmt: str
    text: str
    rhyme: int  # 0 = 未判定, 1-14 = 新韵韵部

    @property
    def wrapped(self) -> str:
        fmt_tok = FMT_TOKEN_MAP.get(self.fmt, "")
        rhyme_tok = RHYME_TOKEN_MAP.get(self.rhyme, "") if self.rhyme else ""
        return f"{BOS_TOKEN}{fmt_tok}{rhyme_tok}{self.text}{EOS_TOKEN}"


def annotate_rhyme(poems: list, prosody: ProsodyTable) -> list[RhymePoemRecord]:
    """给 v7 PoemRecord 列表标注韵部，返回 v8 记录。"""
    out: list[RhymePoemRecord] = []
    for p in poems:
        phrases = split_phrases(p.text)
        rhyme = prosody.poem_rhyme_group(phrases)
        out.append(RhymePoemRecord(id=p.id, fmt=p.fmt, text=p.text, rhyme=rhyme))
    return out


def poems_to_stream(poems: Iterable[RhymePoemRecord]) -> str:
    return "".join(p.wrapped for p in poems)


def write_stream(path: str, poems: Iterable[RhymePoemRecord]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(poems_to_stream(poems))


def dump_jsonl(path: str, poems: Iterable[RhymePoemRecord]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in poems:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def count_rhymes(poems: Iterable[RhymePoemRecord]) -> dict[str, int]:
    cnt: dict[str, int] = {str(g): 0 for g in range(0, 15)}
    for p in poems:
        cnt[str(p.rhyme)] += 1
    return cnt


def subset_by_ids_v8(poems: list[RhymePoemRecord], ids: Iterable[int]) -> list[RhymePoemRecord]:
    by_id = {p.id: p for p in poems}
    return [by_id[i] for i in ids if i in by_id]
