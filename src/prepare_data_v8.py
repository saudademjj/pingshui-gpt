"""Prepare v8 rhyme-conditioned data (本机准备).

输入：
    data/v7/poems.jsonl     —— 复用 v7 诗集（保证与 v7 公平对比）
    data/v7/splits.json     —— 复用 v7 诗级别分层划分（同样的 fold / holdout）

输出：
    data/v8/prosody_table.json  —— 韵律表（char -> 拼音/声调/平仄/韵部）
    data/v8/poems.jsonl         —— 带韵部标注的诗集
    data/v8/tokenizer_v8.json   —— 含 14 个韵部 token 的词表
    data/v8/cv_train.txt / holdout.txt
    data/v8/fold{n}_train.txt / fold{n}_val.txt
    data/v8/summary.json

设计：
- 词表基于 cv_train 文本构建（含韵部前缀 token），与 v7 同源。
- 韵律表用 pypinyin 离线构建一次并固化为 JSON；训练/评测无需 pypinyin。
- 架构不变；v8 仅在数据层插入韵部前缀 token。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from data_v7 import FORMAT_ORDER, count_formats, load_jsonl, subset_by_ids
from data_v8 import (
    annotate_rhyme,
    count_rhymes,
    dump_jsonl,
    subset_by_ids_v8,
    write_stream,
)
from prosody import RHYME_GROUP_NAMES, ProsodyTable, build_char_prosody, save_prosody_table
from tokenizer import CharTokenizer


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7_dir", default="data/v7", help="reuse v7 poems + splits")
    ap.add_argument("--out_dir", default="data/v8")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    poems_path = os.path.join(args.v7_dir, "poems.jsonl")
    splits_path = os.path.join(args.v7_dir, "splits.json")
    if not os.path.exists(poems_path) or not os.path.exists(splits_path):
        raise RuntimeError(
            f"Missing v7 artifacts under {args.v7_dir}. Run prepare_data_v7.py first."
        )

    poems = load_jsonl(poems_path)
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    print(f"[load] {len(poems):,} poems, reusing v7 splits (k={splits['k']})")

    # 1) 构建韵律表（pypinyin，离线一次）
    all_chars = set()
    for p in poems:
        all_chars.update(p.text)
    print(f"[step] building prosody table over {len(all_chars):,} unique chars ...")
    table = build_char_prosody(all_chars)
    prosody_path = os.path.join(args.out_dir, "prosody_table.json")
    save_prosody_table(prosody_path, table)
    prosody = ProsodyTable(table)
    print(f"[ok] prosody table: {len(table):,} chars -> {prosody_path}")

    # 2) 标注韵部
    v8_poems = annotate_rhyme(poems, prosody)
    dump_jsonl(os.path.join(args.out_dir, "poems.jsonl"), v8_poems)
    rhyme_dist = count_rhymes(v8_poems)
    judged = sum(v for k, v in rhyme_dist.items() if k != "0")
    print(f"[ok] rhyme annotated: {judged:,}/{len(v8_poems):,} "
          f"({judged / len(v8_poems) * 100:.1f}%) have a determined rhyme group")

    # 3) 复用 v7 划分写出文本流
    cv_train = subset_by_ids_v8(v8_poems, splits["cv_ids"])
    holdout = subset_by_ids_v8(v8_poems, splits["holdout_ids"])
    write_stream(os.path.join(args.out_dir, "cv_train.txt"), cv_train)
    write_stream(os.path.join(args.out_dir, "holdout.txt"), holdout)

    fold_summaries = []
    for fold in splits["folds"]:
        train = subset_by_ids_v8(v8_poems, fold["train_ids"])
        val = subset_by_ids_v8(v8_poems, fold["val_ids"])
        write_stream(os.path.join(args.out_dir, f"fold{fold['fold']}_train.txt"), train)
        write_stream(os.path.join(args.out_dir, f"fold{fold['fold']}_val.txt"), val)
        fold_summaries.append({
            "fold": fold["fold"],
            "n_train": len(train),
            "n_val": len(val),
            "train_formats": count_formats(train),
            "val_formats": count_formats(val),
            "val_rhymes": count_rhymes(val),
        })

    # 4) 基于 cv_train 文本构建 v8 词表（含韵部 token）
    cv_text = "".join(p.wrapped for p in cv_train)
    full_text = "".join(p.wrapped for p in v8_poems)
    tokenizer = CharTokenizer.from_text(cv_text)
    tok_path = os.path.join(args.out_dir, "tokenizer_v8.json")
    tokenizer.save(tok_path)

    summary = {
        "source": poems_path,
        "splits_source": splits_path,
        "scheme": "中华新韵十四韵 (rhyme-conditioned)",
        "n_poems": len(v8_poems),
        "n_chars": len(full_text),
        "n_cv_chars": len(cv_text),
        "vocab_size": tokenizer.vocab_size,
        "prosody_chars": len(table),
        "rhyme_coverage": judged / len(v8_poems),
        "formats": count_formats(v8_poems),
        "rhyme_distribution": rhyme_dist,
        "rhyme_group_names": RHYME_GROUP_NAMES,
        "holdout": {
            "n_poems": len(holdout),
            "formats": count_formats(holdout),
            "rhymes": count_rhymes(holdout),
        },
        "folds": fold_summaries,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[ok] tokenizer: vocab={tokenizer.vocab_size:,} -> {tok_path}")
    print(f"[ok] cv_train poems={len(cv_train):,}, holdout poems={len(holdout):,}")
    print("\n[rhyme distribution] (0 = 未判定)")
    for gid in range(0, 15):
        n = rhyme_dist[str(gid)]
        name = RHYME_GROUP_NAMES.get(gid, "?")
        if n:
            print(f"  {gid:2d} {name}: {n:6,d} ({n / len(v8_poems) * 100:5.1f}%)")
    print("\n[format distribution]")
    total = len(v8_poems)
    fmt_cnt = Counter(summary["formats"])
    for fmt in FORMAT_ORDER:
        n = fmt_cnt.get(fmt, 0)
        print(f"  {fmt:5s}: {n:6,d} ({n / total * 100:5.1f}%)")


if __name__ == "__main__":
    main()
