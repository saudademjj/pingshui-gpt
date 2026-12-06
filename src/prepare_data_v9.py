"""Prepare v9 data：平仄谱(tone) + 标题(title) 条件（主线 A + D，本机准备）。

输入（复用 v7/v8，保证与历代公平对比、同一套划分）：
    data/v7/poems.jsonl     —— 诗集
    data/v7/splits.json     —— 诗级别分层划分（同 fold / holdout）
    data/v8/prosody_table.json —— 中华新韵表（沿用 v8 韵部 token）
    data/v9/pingshui_table.json —— 平水韵表（含入声，判平仄谱）
    data/v9/title_map.json  —— 诗题映射（build_title_map.py 生成；可选）

输出：
    data/v9/poems.jsonl         —— 带 韵部 + 平仄谱 + 标题 标注的诗集
    data/v9/tokenizer_v9.json   —— 含 韵部(14)+平仄谱(5)+标题分隔(1) token 的词表
    data/v9/cv_train.txt / holdout.txt
    data/v9/fold{n}_train.txt / fold{n}_val.txt
    data/v9/summary.json

包裹：BOS [FMT][RHYME][TONE] (标题 [TITLE])? 正文 EOS
向后兼容：v5–v8 特殊 token id 不变；缺项自动省略。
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

from data_v7 import FORMAT_ORDER, count_formats, load_jsonl
from data_v9 import (
    annotate_tone_title, count_tones, count_titled,
    dump_jsonl, subset_by_ids_v9, write_stream,
)
from prosody import ProsodyTable
from pingshui import PingshuiTable
from tokenizer import TONE_PATTERN_NAMES, CharTokenizer


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v7_dir", default="data/v7")
    ap.add_argument("--xinyun", default="data/v8/prosody_table.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--title_map", default="data/v9/title_map.json")
    ap.add_argument("--out_dir", default="data/v9")
    ap.add_argument("--no_title", action="store_true", help="禁用标题条件（仅 A 主线）")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    poems_path = os.path.join(args.v7_dir, "poems.jsonl")
    splits_path = os.path.join(args.v7_dir, "splits.json")
    if not os.path.exists(poems_path) or not os.path.exists(splits_path):
        raise RuntimeError(f"Missing v7 artifacts under {args.v7_dir}")

    poems = load_jsonl(poems_path)
    with open(splits_path, encoding="utf-8") as f:
        splits = json.load(f)
    print(f"[load] {len(poems):,} poems, reusing v7 splits (k={splits['k']})")

    xinyun = ProsodyTable.load(args.xinyun)
    pingshui = PingshuiTable.load(args.pingshui)
    print(f"[load] 中华新韵表 {len(xinyun.table):,} 字 | 平水韵表 {len(pingshui.table):,} 字")

    title_map = None
    if not args.no_title and os.path.exists(args.title_map):
        with open(args.title_map, encoding="utf-8") as f:
            tm = json.load(f)
        title_map = tm.get("map", tm)
        print(f"[load] 标题映射 {len(title_map):,} 条")
    else:
        print("[info] 未启用标题条件（无 title_map 或 --no_title）")

    v9_poems = annotate_tone_title(poems, xinyun, pingshui, title_map)
    dump_jsonl(os.path.join(args.out_dir, "poems.jsonl"), v9_poems)

    tone_dist = count_tones(v9_poems)
    n_titled = count_titled(v9_poems)
    # 平仄谱覆盖率：非「自由(5)」即视为已判定主流谱式
    n_tone_judged = sum(v for k, v in tone_dist.items() if k != "5")
    print(f"[ok] 平仄谱标注: {n_tone_judged:,}/{len(v9_poems):,} "
          f"({n_tone_judged/len(v9_poems)*100:.1f}%) 判为主流谱式（非自由）")
    print(f"[ok] 标题覆盖: {n_titled:,}/{len(v9_poems):,} ({n_titled/len(v9_poems)*100:.1f}%)")

    cv_train = subset_by_ids_v9(v9_poems, splits["cv_ids"])
    holdout = subset_by_ids_v9(v9_poems, splits["holdout_ids"])
    write_stream(os.path.join(args.out_dir, "cv_train.txt"), cv_train)
    write_stream(os.path.join(args.out_dir, "holdout.txt"), holdout)

    fold_summaries = []
    for fold in splits["folds"]:
        train = subset_by_ids_v9(v9_poems, fold["train_ids"])
        val = subset_by_ids_v9(v9_poems, fold["val_ids"])
        write_stream(os.path.join(args.out_dir, f"fold{fold['fold']}_train.txt"), train)
        write_stream(os.path.join(args.out_dir, f"fold{fold['fold']}_val.txt"), val)
        fold_summaries.append({
            "fold": fold["fold"], "n_train": len(train), "n_val": len(val),
            "train_formats": count_formats(train), "val_formats": count_formats(val),
            "val_tones": count_tones(val),
        })

    cv_text = "".join(p.wrapped for p in cv_train)
    full_text = "".join(p.wrapped for p in v9_poems)
    tokenizer = CharTokenizer.from_text(cv_text)
    tok_path = os.path.join(args.out_dir, "tokenizer_v9.json")
    tokenizer.save(tok_path)

    summary = {
        "source": poems_path,
        "splits_source": splits_path,
        "scheme": "v9: 格式 + 中华新韵韵部 + 平水韵平仄谱 + 标题主题",
        "n_poems": len(v9_poems),
        "n_chars": len(full_text),
        "n_cv_chars": len(cv_text),
        "vocab_size": tokenizer.vocab_size,
        "tone_pattern_names": TONE_PATTERN_NAMES,
        "tone_distribution": tone_dist,
        "tone_coverage_mainstream": n_tone_judged / len(v9_poems),
        "title_coverage": n_titled / len(v9_poems),
        "formats": count_formats(v9_poems),
        "holdout": {"n_poems": len(holdout), "formats": count_formats(holdout)},
        "folds": fold_summaries,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[ok] tokenizer: vocab={tokenizer.vocab_size:,} -> {tok_path}")
    print(f"[ok] cv_train poems={len(cv_train):,}, holdout poems={len(holdout):,}")
    print("\n[平仄谱分布]")
    for tid in range(1, 6):
        n = tone_dist[str(tid)]
        print(f"  {tid} {TONE_PATTERN_NAMES[tid]:<10}: {n:6,d} ({n/len(v9_poems)*100:5.1f}%)")


if __name__ == "__main__":
    main()
