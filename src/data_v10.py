"""v10 data helpers：多体裁记录 + 格律辅助损失标签（主线 G + A）。

v10 在 v9（格式 + 韵部 + 平仄谱 + 标题）基础上：
  - 体裁扩展：近体(5jj/7jj/5lv/7lv) 之外新增 古体(gushi)/词(ci)/曲(qu)（主线 G）；
    词/曲带词牌/曲牌软提示 [CIPAI]（复用 [TITLE] 机制）。
  - 辅助损失标签：为「句末位置」生成平仄(0平/1仄)与韵部(0..30)标签序列，
    供 model.py 的可选辅助头计损失（主线 A）。非句末位置标签为 ignore(-100)。

包裹格式（向后兼容，缺项自动省略）：
  近体：BOS [FMT][RHYME][TONE] (标题 [TITLE])? 正文 EOS
  词曲：BOS [FMT_ci/qu][RHYME] 词牌 [CIPAI] (标题 [TITLE])? 正文 EOS
  古体：BOS [FMT_gushi][RHYME]? 正文 EOS

架构（model.py 主干）不变；辅助头是可选附加，不影响 LM 主路径。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Iterable, Optional

from tokenizer import (
    BOS_TOKEN, EOS_TOKEN, TITLE_SEP_TOKEN, CIPAI_SEP_TOKEN,
    FMT_TOKEN_MAP, FMT_GENRE_TOKEN_MAP, RHYME_TOKEN_MAP, TONE_TOKEN_MAP,
)
from format_poem import FORMAT_SPEC, split_phrases
from pingshui import PingshuiTable

MAX_TITLE_CHARS = 12
MAX_CIPAI_CHARS = 8

# 近体格式集合（参与合律率统计 + 平仄谱条件）
JINTI_FORMATS = ("5jj", "7jj", "5lv", "7lv")
# v10 全部体裁
GENRE_FORMATS = ("gushi", "ci", "qu")
ALL_V10_FORMATS = JINTI_FORMATS + GENRE_FORMATS


def _is_hanzi(ch: str) -> bool:
    return "一" <= ch <= "鿿"


@dataclass(frozen=True)
class V10PoemRecord:
    id: int
    fmt: str                  # 5jj/7jj/5lv/7lv/gushi/ci/qu
    text: str
    rhyme: int = 0            # 中华新韵韵部 0-14（近体；古体/词/曲可 0）
    tone: int = 5            # 平仄谱 1-5（仅近体有意义；其余=5自由）
    title: str = ""          # 主题软提示
    cipai: str = ""          # 词牌/曲牌（仅 ci/qu）
    genre_class: str = "jinti"  # jinti / gushi / ci / qu，用于分层与指标隔离

    @property
    def is_jinti(self) -> bool:
        return self.fmt in JINTI_FORMATS

    @property
    def wrapped(self) -> str:
        # 近体：复用 v9 包裹；体裁：FMT_genre + [RHYME]? + 词牌[CIPAI]? + 标题[TITLE]?
        fmt_tok = FMT_TOKEN_MAP.get(self.fmt) or FMT_GENRE_TOKEN_MAP.get(self.fmt, "")
        rhyme_tok = RHYME_TOKEN_MAP.get(self.rhyme, "") if self.rhyme else ""
        tone_tok = TONE_TOKEN_MAP.get(self.tone, "") if (self.is_jinti and self.tone) else ""
        cipai_seg = f"{self.cipai}{CIPAI_SEP_TOKEN}" if self.cipai else ""
        title_seg = f"{self.title}{TITLE_SEP_TOKEN}" if self.title else ""
        return (f"{BOS_TOKEN}{fmt_tok}{rhyme_tok}{tone_tok}"
                f"{cipai_seg}{title_seg}{self.text}{EOS_TOKEN}")


def _clean_short(raw: str, max_chars: int) -> str:
    if not raw:
        return ""
    hz = "".join(c for c in raw if _is_hanzi(c))
    return hz[:max_chars]


def make_record(idx: int, fmt: str, text: str, *, rhyme: int = 0, tone: int = 5,
                title: str = "", cipai: str = "", genre_class: str = "jinti") -> V10PoemRecord:
    return V10PoemRecord(
        id=idx, fmt=fmt, text=text, rhyme=rhyme, tone=tone,
        title=_clean_short(title, MAX_TITLE_CHARS),
        cipai=_clean_short(cipai, MAX_CIPAI_CHARS),
        genre_class=genre_class,
    )


# ---------- 主线 A：格律辅助损失标签 ----------

def prosody_labels_for_text(fmt: str, text: str, tbl: PingshuiTable) -> Optional[dict]:
    """为近体诗的「正文字符序列」生成句末位置的平仄/韵部标签。

    返回 {"tone": [...], "rhyme": [...]}，长度 = len(text)（与正文逐字对齐）：
      - 句末汉字位置：tone ∈ {0 平,1 仄}，rhyme ∈ {0..30}（韵脚=平声韵部，白脚=0）；
        其余位置 = -100（ignore）。
      - 标签依据：韵脚（偶句末 + 入韵首句末）应平收 → tone=0、rhyme=该韵脚平声韵部；
        白脚（奇句末，除入韵首句）应仄收 → tone=1、rhyme=0。
    非近体或格式不符返回 None（这些样本不参与辅助损失）。
    """
    if fmt not in FORMAT_SPEC:
        return None
    cpp, n = FORMAT_SPEC[fmt]
    phrases = split_phrases(text)[:n]
    if len(phrases) < n:
        return None

    # 主韵部：偶句末字平声韵部投票
    main_group = tbl.poem_rhyme_group(phrases)

    tone_lab = [-100] * len(text)
    rhyme_lab = [-100] * len(text)

    # 定位每句末字在 text 中的下标
    # 逐字扫描，按标点切句，记录每句最后一个汉字的位置
    phrase_idx = 0
    last_hanzi_pos = -1
    counted = 0
    PUNCT = set("，,。！？!?；;、")
    for i, ch in enumerate(text):
        if _is_hanzi(ch):
            last_hanzi_pos = i
        elif ch in PUNCT:
            if last_hanzi_pos >= 0 and phrase_idx < n:
                _set_lineend_label(tone_lab, rhyme_lab, last_hanzi_pos, phrase_idx,
                                   n, end_char=text[last_hanzi_pos], tbl=tbl,
                                   main_group=main_group)
                phrase_idx += 1
                counted += 1
            last_hanzi_pos = -1
    # 末句可能无尾标点
    if phrase_idx < n and last_hanzi_pos >= 0:
        _set_lineend_label(tone_lab, rhyme_lab, last_hanzi_pos, phrase_idx, n,
                           end_char=text[last_hanzi_pos], tbl=tbl, main_group=main_group)
    return {"tone": tone_lab, "rhyme": rhyme_lab}


def _set_lineend_label(tone_lab, rhyme_lab, pos, phrase_idx, n, *, end_char, tbl, main_group):
    phrase_pos = phrase_idx + 1  # 1-based
    is_even = (phrase_pos % 2 == 0)
    is_first = (phrase_pos == 1)
    # 首句入韵：可平即视为入韵韵脚
    first_enters = is_first and tbl.can_be_ping(end_char)
    if is_even or first_enters:
        tone_lab[pos] = 0  # 平收
        # 韵脚韵部：优先主韵部（若该字含主韵部），否则取该字首个平声韵部
        groups = tbl.ping_groups_of(end_char)
        if main_group and main_group in groups:
            rhyme_lab[pos] = main_group
        elif groups:
            rhyme_lab[pos] = groups[0]
        else:
            rhyme_lab[pos] = 0
    elif phrase_pos % 2 == 1:  # 白脚（奇句末，非入韵首句）
        tone_lab[pos] = 1  # 仄收
        rhyme_lab[pos] = 0


# ---------- IO ----------

def dump_jsonl(path: str, poems: Iterable[V10PoemRecord]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in poems:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[V10PoemRecord]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            out.append(V10PoemRecord(
                id=int(o["id"]), fmt=o["fmt"], text=o["text"],
                rhyme=int(o.get("rhyme", 0)), tone=int(o.get("tone", 5)),
                title=o.get("title", ""), cipai=o.get("cipai", ""),
                genre_class=o.get("genre_class", "jinti"),
            ))
    return out


def write_stream(path: str, poems: Iterable[V10PoemRecord]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(p.wrapped for p in poems))


def count_genres(poems: Iterable[V10PoemRecord]) -> dict[str, int]:
    from collections import Counter
    c = Counter(p.genre_class for p in poems)
    return {g: int(c.get(g, 0)) for g in ("jinti", "gushi", "ci", "qu")}


def count_formats_v10(poems: Iterable[V10PoemRecord]) -> dict[str, int]:
    from collections import Counter
    c = Counter(p.fmt for p in poems)
    return {fmt: int(c.get(fmt, 0)) for fmt in ALL_V10_FORMATS}


# ---------- 主线 A：构建与 token 流对齐的辅助标签流 ----------

def build_label_streams(poems: list[V10PoemRecord], tokenizer, tbl: PingshuiTable):
    """把诗集编码为 (token_ids, tone_labels, rhyme_labels) 三条等长流。

    - token_ids：把每首 wrapped 文本 encode 后顺序拼接（与 write_stream 的字符流一致）。
    - tone_labels / rhyme_labels：与 token_ids 等长；仅「近体正文句末位置」有标签
      （tone∈{0,1}，rhyme∈{0..30}），其余位置 = -100（ignore）。

    返回 (torch.LongTensor token_ids, torch.LongTensor tone, torch.LongTensor rhyme)。
    要求 tokenizer 与字符流逐字符一一对应（CharTokenizer 即如此）。
    """
    import torch
    tok_ids: list[int] = []
    tone_stream: list[int] = []
    rhyme_stream: list[int] = []
    for p in poems:
        wrapped = p.wrapped
        # 正文在 wrapped 中的起始字符下标
        body_start = wrapped.rfind(p.text)
        labs = None
        if p.is_jinti and body_start >= 0:
            labs = prosody_labels_for_text(p.fmt, p.text, tbl)
        for ci, ch in enumerate(wrapped):
            tok_ids.append(tokenizer.stoi.get(ch, tokenizer.stoi[tokenizer.UNK_TOKEN]))
            t_lab = r_lab = -100
            if labs is not None and body_start <= ci < body_start + len(p.text):
                off = ci - body_start
                t_lab = labs["tone"][off]
                r_lab = labs["rhyme"][off]
            tone_stream.append(t_lab)
            rhyme_stream.append(r_lab)
    return (torch.tensor(tok_ids, dtype=torch.long),
            torch.tensor(tone_stream, dtype=torch.long),
            torch.tensor(rhyme_stream, dtype=torch.long))
