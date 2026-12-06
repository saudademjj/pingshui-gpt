#!/usr/bin/env python3
"""v11 主线 J：MI300X 万级偏好对合成与 70B 诗学裁判打分管线。

流程：
1. 从语料标题库或默认高频古典诗题采样 N 个 (fmt, tone, title) 任务；
2. 用当前冠军模型（如 checkpoints/v10_sm_hq.safetensors）为每个任务采样 K 候选；
3. 对每条候选计算复合硬规则分 R_rule（格式 + 平水韵严口径 + 句中平仄/孤平/三平调 +
   反合掌 + 低 OOD + 起承转合）；
4. 若提供 `--judge-base-url`（如 MI300X 本机 vLLM 拉起的 Qwen2.5-72B-Instruct），
   并发调用 OpenAI-compatible 接口对候选诗做 4 维诗学打分（意境/贴题/通顺/起承转合），
   融合为 R_total = 0.55 * R_rule + 0.45 * R_judge；
5. 按分差阈值 `--min-margin` 构造高质量「chosen > rejected」诗对写入 JSONL，供万级 DPO 训练。

用法示例（MI300X）：
    python src/build_v11_pref_pairs.py \
      --ckpt checkpoints/v10_sm_hq.safetensors \
      --tokenizer checkpoints/tokenizer_v10.json \
      --n-prompts 4000 --k 8 --out data/v11/pref_pairs.jsonl \
      --judge-base-url http://127.0.0.1:8000/v1 \
      --judge-model Qwen/Qwen2.5-72B-Instruct --judge-workers 32
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from checkpoint import load_checkpoint
from coherence_ranker import MultiDimRanker
from config import ModelConfig, pick_device
from constrained_decode import VocabMasks, constrained_generate
from format_poem import FORMAT_SPEC, validate_format
from model import MiniGPT
from pingshui import PingshuiTable
from prosody_inner import analyze_inner_prosody
import prosody_pingshui as psd
from tokenizer import CharTokenizer


DEFAULT_TITLES = [
    "春风", "明月", "孤舟", "寒山", "山中", "千里", "故乡", "秋夜", "江南", "落花",
    "松风", "烟雨", "长河", "白日", "青云", "暮春", "初雪", "夜泊", "登楼", "送别",
    "梅花", "竹林", "渔父", "边塞", "长安", "潇湘", "秋思", "幽居", "听雨", "访僧",
    "西湖", "晚晴", "残照", "归雁", "古寺", "清溪", "月夜", "寒食", "重阳", "中秋",
]


def load_titles(poems_jsonl: Optional[str], n_prompts: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    pool: list[str] = []
    if poems_jsonl and os.path.isfile(poems_jsonl):
        seen: set[str] = set()
        with open(poems_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                t = str(rec.get("title") or "").strip()
                if 2 <= len(t) <= 6 and t not in seen and all("\u4e00" <= c <= "\u9fff" for c in t):
                    seen.add(t)
                    pool.append(t)
                    if len(pool) >= max(n_prompts * 2, 10000):
                        break
    if not pool:
        pool = list(DEFAULT_TITLES)
    rng.shuffle(pool)
    out = [pool[i % len(pool)] for i in range(n_prompts)]
    return out


def score_poem_rule(
    text: str,
    fmt: str,
    title: str,
    ps: PingshuiTable,
    ranker: MultiDimRanker,
    tone_pattern: Optional[int] = None,
) -> dict:
    """计算可验证的复合硬规则分 R_rule ∈ [0, 1] 及各分项。"""
    fmt_ok = 1.0 if validate_format(text, fmt) else 0.0
    a = psd.analyze_poem({"format": fmt, "text": text}, ps, strict=True)
    strict_ok = 1.0 if (a and a.get("perfect_ge")) else 0.0
    oor = bool(a.get("out_of_rhyme")) if a else True

    inner = analyze_inner_prosody(text, fmt, ps, tone_pattern=tone_pattern)
    inner_score = inner.score if inner is not None else 0.0
    guping = len(inner.guping_lines) if inner is not None else 0
    san_ping = len(inner.san_ping_lines) if inner is not None else 0

    coh = ranker.score_full(text, fmt=fmt, title=title)
    coh_component = max(0.0, min(1.0, coh.qcjh_score - (0.45 if coh.semantic_parallel else 0.0) - (0.40 if coh.has_conflict else 0.0) - (0.25 if coh.abrupt_referent else 0.0)))
    diction_component = max(0.0, min(1.0, 1.0 - min(coh.ood_bigram_rate * 4.0, 1.0)))

    r_rule = (
        0.25 * fmt_ok
        + 0.25 * strict_ok
        + 0.20 * inner_score
        + 0.15 * coh_component
        + 0.15 * diction_component
    )
    return {
        "r_rule": round(r_rule, 4),
        "fmt_ok": bool(fmt_ok),
        "strict_ok": bool(strict_ok),
        "out_of_rhyme": oor,
        "inner_score": inner_score,
        "guping": guping,
        "san_ping": san_ping,
        "semantic_parallel": coh.semantic_parallel,
        "ood_bigram": round(coh.ood_bigram_rate, 4),
        "qcjh": round(coh.qcjh_score, 4),
    }


def query_llm_judge(
    base_url: str,
    model: str,
    api_key: str,
    title: str,
    fmt: str,
    text: str,
    timeout: float = 30.0,
) -> Optional[float]:
    """调用本地 vLLM / OpenAI-compatible 70B 裁判，返回归一化分 [0, 1]。"""
    prompt = (
        f"你是古典诗词评审。请对下面这首以《{title}》为题的 {fmt} 诗打一个 1 到 10 的综合分"
        "（综合考量通顺自然度、意境切题度、对仗工稳度与起承转合；若有生造词或似通非通病句请严厉扣分）。"
        f"\n诗作：{text}\n只输出一个 JSON 对象：{{\"score\": 数字}}"
    )
    payload = json.dumps({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        m = re.search(r"(\d+(?:\.\d+)?)", content)
        if not m:
            return None
        val = max(1.0, min(10.0, float(m.group(1))))
        return (val - 1.0) / 9.0
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Build v11 preference pairs on MI300X")
    ap.add_argument("--ckpt", default="checkpoints/v10_sm_hq.safetensors")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--poems-jsonl", default="data/v10/poems.jsonl")
    ap.add_argument("--synonym-fields", default="data/v10/synonym_fields.json")
    ap.add_argument("--diction-ngram", default="data/v10/diction_ngram.json")
    ap.add_argument("--n-prompts", type=int, default=2000)
    ap.add_argument("--k", type=int, default=8, help="每题候选数")
    ap.add_argument("--min-margin", type=float, default=0.08, help="优劣诗最小分差")
    ap.add_argument("--max-pairs-per-prompt", type=int, default=3)
    ap.add_argument("--enforce-inner-tone", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--judge-base-url", default="", help="可选：70B vLLM OpenAI-compatible 地址")
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-72B-Instruct")
    ap.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY", "EMPTY"))
    ap.add_argument("--judge-workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="data/v11/pref_pairs.jsonl")
    args = ap.parse_args()

    device = pick_device()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    tok = CharTokenizer.load(args.tokenizer)
    ckpt = load_checkpoint(args.ckpt, device=device)
    model = MiniGPT(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ps = PingshuiTable.load(args.pingshui)
    masks = VocabMasks.build(tok, ps, device=device)
    ranker = MultiDimRanker(
        synonym_path=args.synonym_fields if os.path.isfile(args.synonym_fields) else "",
        ngram_path=args.diction_ngram if os.path.isfile(args.diction_ngram) else "",
    )

    titles = load_titles(args.poems_jsonl, args.n_prompts, args.seed)
    formats = list(FORMAT_SPEC.keys())
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_pairs = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for idx, title in enumerate(titles):
            fmt = formats[idx % len(formats)]
            tone = (idx % 4) + 1

            cands: list[dict] = []
            seen_texts: set[str] = set()
            for j in range(args.k):
                # 前一半开约束解码，后一半纯采样，制造清晰的优劣对比与多样样本
                use_inner = args.enforce_inner_tone and (j % 2 == 0)
                text, _ = constrained_generate(
                    model, tok, masks, fmt,
                    rhyme_mode="auto", pingshui=ps,
                    tone_pattern=tone, title=title, prompt="",
                    temperature=args.temperature, top_k=args.top_k,
                    enforce_inner_tone=use_inner,
                    device=device,
                )
                if text in seen_texts:
                    continue
                seen_texts.add(text)
                m = score_poem_rule(text, fmt, title, ps, ranker, tone_pattern=tone)
                m["text"] = text
                m["r_judge"] = None
                m["r_total"] = m["r_rule"]
                cands.append(m)

            if args.judge_base_url and len(cands) >= 2:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.judge_workers) as ex:
                    futs = [
                        ex.submit(
                            query_llm_judge,
                            args.judge_base_url, args.judge_model, args.judge_api_key,
                            title, fmt, c["text"],
                        )
                        for c in cands
                    ]
                    for c, fut in zip(cands, futs):
                        js = fut.result()
                        if js is not None:
                            c["r_judge"] = round(js, 4)
                            c["r_total"] = round(0.55 * c["r_rule"] + 0.45 * js, 4)

            cands.sort(key=lambda x: x["r_total"], reverse=True)
            emitted = 0
            for hi in range(len(cands)):
                for lo in range(len(cands) - 1, hi, -1):
                    margin = cands[hi]["r_total"] - cands[lo]["r_total"]
                    if margin < args.min_margin:
                        continue
                    rec = {
                        "fmt": fmt,
                        "tone": tone,
                        "title": title,
                        "chosen": cands[hi]["text"],
                        "rejected": cands[lo]["text"],
                        "chosen_score": cands[hi]["r_total"],
                        "rejected_score": cands[lo]["r_total"],
                        "margin": round(margin, 4),
                        "chosen_meta": {k: v for k, v in cands[hi].items() if k != "text"},
                        "rejected_meta": {k: v for k, v in cands[lo].items() if k != "text"},
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_pairs += 1
                    emitted += 1
                    if emitted >= args.max_pairs_per_prompt:
                        break
                if emitted >= args.max_pairs_per_prompt:
                    break

            if (idx + 1) % 100 == 0 or (idx + 1) == len(titles):
                print(f"[v11-pairs] {idx + 1}/{len(titles)} prompts -> {n_pairs} pairs", flush=True)

    print(f"[ok] wrote {n_pairs} preference pairs to {out_path}")


if __name__ == "__main__":
    main()
