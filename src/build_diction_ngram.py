"""主线 C：从真实语料统计「雅词」字 n-gram 频次，导出轻量先验表。

用途（V10_PLAN 6.2 雅俗 n-gram 先验）：
- 候选诗按「相邻字组（bigram）是否在真实语料出现」打分；
  未见相邻字组（OOD bigram）越多，越可能是「老长」「君房」式生造/拼贴 → 扣分。
- 等价于极轻量 bigram 语言先验，完全由数据导出，可解释、可复现。

输入：data/v9/poems.jsonl（或任意含 {"text": ...} 的 jsonl；正文为中文诗句）。
输出：data/v10/diction_ngram.json
  {
    "n_poems": ..., "n_bigram_types": ..., "min_count": ...,
    "bigrams": {"春风": 1234, ...},   # 频次 >= min_count 的相邻汉字 bigram
    "trigrams": {...},                  # 可选（默认不存，体积大）
    "unigram_top": {...}                # 高频单字（辅助）
  }

设计：只统计「汉字-汉字」相邻对，跨标点不连（"春风，明月" 不产生 "风明"）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def _is_hanzi(ch: str) -> bool:
    return "一" <= ch <= "鿿"


def _runs(text: str) -> list[str]:
    """把正文按非汉字切成连续汉字段，避免跨标点统计相邻对。"""
    runs, cur = [], []
    for ch in text:
        if _is_hanzi(ch):
            cur.append(ch)
        else:
            if cur:
                runs.append("".join(cur))
                cur = []
    if cur:
        runs.append("".join(cur))
    return runs


def build(poems_path: str, min_count: int, keep_trigram: bool):
    bi = Counter()
    tri = Counter()
    uni = Counter()
    n_poems = 0
    with open(poems_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("text", "")
            if not text:
                continue
            n_poems += 1
            for run in _runs(text):
                for c in run:
                    uni[c] += 1
                for a, b in zip(run, run[1:]):
                    bi[a + b] += 1
                if keep_trigram:
                    for a, b, c in zip(run, run[1:], run[2:]):
                        tri[a + b + c] += 1
    bigrams = {k: v for k, v in bi.items() if v >= min_count}
    trigrams = {k: v for k, v in tri.items() if v >= max(min_count, 2)} if keep_trigram else {}
    uni_top = dict(uni.most_common(2000))
    return {
        "source": os.path.relpath(poems_path, BASE),
        "n_poems": n_poems,
        "min_count": min_count,
        "n_bigram_types_all": len(bi),
        "n_bigram_types_kept": len(bigrams),
        "n_trigram_types_kept": len(trigrams),
        "bigrams": bigrams,
        "trigrams": trigrams,
        "unigram_top": uni_top,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poems", default="data/v9/poems.jsonl")
    ap.add_argument("--out", default="data/v10/diction_ngram.json")
    ap.add_argument("--min_count", type=int, default=2,
                    help="bigram 最小频次（>=2 过滤偶发噪声，保留真实搭配）")
    ap.add_argument("--trigram", action="store_true", help="同时导出 trigram（体积更大）")
    args = ap.parse_args()

    poems_path = os.path.join(BASE, args.poems) if not os.path.isabs(args.poems) else args.poems
    if not os.path.exists(poems_path):
        raise SystemExit(f"语料不存在: {poems_path}")

    payload = build(poems_path, args.min_count, args.trigram)
    out_path = os.path.join(BASE, args.out) if not os.path.isabs(args.out) else args.out
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    print(f"[ok] {payload['n_poems']:,} 首诗 | bigram 类型 {payload['n_bigram_types_all']:,} "
          f"(保留 {payload['n_bigram_types_kept']:,}, min_count={args.min_count})")
    if args.trigram:
        print(f"     trigram 保留 {payload['n_trigram_types_kept']:,}")
    print(f"[ok] -> {out_path}")


if __name__ == "__main__":
    main()
