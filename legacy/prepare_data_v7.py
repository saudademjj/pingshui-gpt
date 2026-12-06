"""Prepare v7 poem-level cross-validation data.

Input:
    data/poetry_v6.txt

Outputs:
    data/v7/poems.jsonl
    data/v7/tokenizer_v7.json
    data/v7/splits.json
    data/v7/holdout.txt
    data/v7/fold{n}_train.txt
    data/v7/fold{n}_val.txt

The text format remains the same as v6: BOS + optional format token + poem +
EOS. This keeps the model architecture and tokenizer interface unchanged while
fixing the validation leakage caused by contiguous token slicing.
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

from data_v7 import (
    FORMAT_ORDER,
    count_formats,
    dump_jsonl,
    load_v6_poems,
    stratified_holdout_and_folds,
    subset_by_ids,
    write_stream,
)
from tokenizer import CharTokenizer


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/poetry_v6.txt", help="v6 wrapped corpus")
    ap.add_argument("--out_dir", default="data/v7")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--holdout_ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=2026)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    poems = load_v6_poems(args.input)
    if not poems:
        raise RuntimeError(f"No poems loaded from {args.input}")

    splits = stratified_holdout_and_folds(
        poems,
        k=args.k,
        holdout_ratio=args.holdout_ratio,
        seed=args.seed,
    )

    poems_path = os.path.join(args.out_dir, "poems.jsonl")
    split_path = os.path.join(args.out_dir, "splits.json")
    dump_jsonl(poems_path, poems)

    cv_train = subset_by_ids(poems, splits["cv_ids"])
    holdout = subset_by_ids(poems, splits["holdout_ids"])
    write_stream(os.path.join(args.out_dir, "cv_train.txt"), cv_train)
    write_stream(os.path.join(args.out_dir, "holdout.txt"), holdout)

    fold_summaries = []
    for fold in splits["folds"]:
        train = subset_by_ids(poems, fold["train_ids"])
        val = subset_by_ids(poems, fold["val_ids"])
        write_stream(os.path.join(args.out_dir, f"fold{fold['fold']}_train.txt"), train)
        write_stream(os.path.join(args.out_dir, f"fold{fold['fold']}_val.txt"), val)
        fold_summaries.append({
            "fold": fold["fold"],
            "n_train": len(train),
            "n_val": len(val),
            "train_formats": count_formats(train),
            "val_formats": count_formats(val),
        })

    full_text = "".join(p.wrapped for p in poems)
    cv_text = "".join(p.wrapped for p in cv_train)
    tokenizer = CharTokenizer.from_text(cv_text)
    tok_path = os.path.join(args.out_dir, "tokenizer_v7.json")
    tokenizer.save(tok_path)

    summary = {
        "source": args.input,
        "n_poems": len(poems),
        "n_chars": len(full_text),
        "n_cv_chars": len(cv_text),
        "vocab_size": tokenizer.vocab_size,
        "formats": count_formats(poems),
        "holdout": {
            "n_poems": len(holdout),
            "formats": count_formats(holdout),
        },
        "folds": fold_summaries,
    }
    splits["summary"] = summary

    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[ok] poems: {len(poems):,} -> {poems_path}")
    print(f"[ok] tokenizer: vocab={tokenizer.vocab_size:,} -> {tok_path}")
    print(f"[ok] splits: k={args.k}, holdout={len(holdout):,} -> {split_path}")
    print("\n[format distribution]")
    total_cnt = Counter({k: v for k, v in summary["formats"].items()})
    for fmt in FORMAT_ORDER:
        n = total_cnt.get(fmt, 0)
        print(f"  {fmt:5s}: {n:6,d} ({n / len(poems) * 100:5.1f}%)")
    print("\n[fold val distribution]")
    for item in fold_summaries:
        vals = ", ".join(f"{fmt}={item['val_formats'][fmt]}" for fmt in FORMAT_ORDER)
        print(f"  fold{item['fold']}: n_val={item['n_val']:,} | {vals}")


if __name__ == "__main__":
    main()
