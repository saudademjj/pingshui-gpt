"""v7 data helpers: poem-level indexing and stratified splits.

The v7 training code still consumes plain character streams, matching the
existing Mini-GPT pipeline. The important difference is that train/val/test
streams are built by concatenating whole poems, so one poem can never appear
across multiple splits.
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable

from tokenizer import BOS_TOKEN, EOS_TOKEN, FMT_TOKEN_MAP


FORMAT_ORDER = ("5jj", "7jj", "5lv", "7lv", "other")
FMT_TOKEN_TO_NAME = {v: k for k, v in FMT_TOKEN_MAP.items()}


@dataclass(frozen=True)
class PoemRecord:
    id: int
    fmt: str
    text: str

    @property
    def wrapped(self) -> str:
        fmt_tok = FMT_TOKEN_MAP.get(self.fmt, "")
        return f"{BOS_TOKEN}{fmt_tok}{self.text}{EOS_TOKEN}"


def _strip_wrapped_poem(chunk: str) -> tuple[str, str] | None:
    """Return (fmt, text) from one BOS/FMT/text chunk, or None if empty."""
    chunk = chunk.replace(BOS_TOKEN, "").strip()
    if not chunk:
        return None
    fmt = "other"
    for tok, name in FMT_TOKEN_TO_NAME.items():
        if chunk.startswith(tok):
            fmt = name
            chunk = chunk[len(tok):]
            break
    text = chunk.strip()
    if not text:
        return None
    return fmt, text


def load_v6_poems(path: str) -> list[PoemRecord]:
    """Load v6-format corpus into de-duplicated poem records."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    poems: list[PoemRecord] = []
    seen: set[tuple[str, str]] = set()
    for chunk in raw.split(EOS_TOKEN):
        parsed = _strip_wrapped_poem(chunk)
        if parsed is None:
            continue
        fmt, text = parsed
        key = (fmt, text)
        if key in seen:
            continue
        seen.add(key)
        poems.append(PoemRecord(id=len(poems), fmt=fmt, text=text))
    return poems


def dump_jsonl(path: str, poems: Iterable[PoemRecord]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in poems:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[PoemRecord]:
    poems: list[PoemRecord] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            poems.append(PoemRecord(id=int(obj["id"]), fmt=obj["fmt"], text=obj["text"]))
    return poems


def poems_to_stream(poems: Iterable[PoemRecord]) -> str:
    return "".join(p.wrapped for p in poems)


def write_stream(path: str, poems: Iterable[PoemRecord]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(poems_to_stream(poems))


def _round_robin_folds(ids: list[int], k: int) -> list[list[int]]:
    folds = [[] for _ in range(k)]
    for i, poem_id in enumerate(ids):
        folds[i % k].append(poem_id)
    return folds


def stratified_holdout_and_folds(
    poems: list[PoemRecord],
    k: int = 5,
    holdout_ratio: float = 0.10,
    seed: int = 2026,
) -> dict:
    """Create deterministic stratified holdout and k-fold CV indices.

    Stratification is by v7 format label. The holdout is carved out first;
    remaining poems are distributed round-robin into k validation folds.
    """
    if not 0.0 < holdout_ratio < 0.5:
        raise ValueError("holdout_ratio should be in (0, 0.5)")
    if k < 2:
        raise ValueError("k must be >= 2")

    grouped: dict[str, list[int]] = defaultdict(list)
    for p in poems:
        grouped[p.fmt].append(p.id)

    rng = random.Random(seed)
    holdout_ids: list[int] = []
    fold_val_ids = [[] for _ in range(k)]

    for fmt in FORMAT_ORDER:
        ids = list(grouped.get(fmt, []))
        if not ids:
            continue
        rng.shuffle(ids)
        n_holdout = max(1, round(len(ids) * holdout_ratio))
        # Keep enough examples in the CV pool whenever the class is tiny.
        if len(ids) - n_holdout < k and len(ids) > k:
            n_holdout = max(1, len(ids) - k)
        holdout_part = ids[:n_holdout]
        cv_part = ids[n_holdout:]
        holdout_ids.extend(holdout_part)
        for fold_idx, part in enumerate(_round_robin_folds(cv_part, k)):
            fold_val_ids[fold_idx].extend(part)

    all_ids = {p.id for p in poems}
    holdout_set = set(holdout_ids)
    cv_ids = sorted(all_ids - holdout_set)
    folds = []
    for i in range(k):
        val_set = set(fold_val_ids[i])
        train_ids = sorted(set(cv_ids) - val_set)
        folds.append({
            "fold": i,
            "train_ids": train_ids,
            "val_ids": sorted(val_set),
        })

    return {
        "seed": seed,
        "k": k,
        "holdout_ratio": holdout_ratio,
        "holdout_ids": sorted(holdout_set),
        "cv_ids": cv_ids,
        "folds": folds,
    }


def count_formats(poems: Iterable[PoemRecord]) -> dict[str, int]:
    cnt = Counter(p.fmt for p in poems)
    return {fmt: int(cnt.get(fmt, 0)) for fmt in FORMAT_ORDER}


def subset_by_ids(poems: list[PoemRecord], ids: Iterable[int]) -> list[PoemRecord]:
    by_id = {p.id: p for p in poems}
    return [by_id[i] for i in ids]
