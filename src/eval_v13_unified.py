#!/usr/bin/env python3
"""Unified Apples-to-Apples Benchmark: v12_modern_100m_grpo vs v13-Frontier evolution.

Matches docs/v9_to_v12_comparison.json protocol:
  1. Unified Holdout PPL on data/v10/holdout.txt (same deterministic seed & batching)
  2. 200-prompt Unconstrained Regulated Verse (5jj/7jj/5lv/7lv x 50 prompts)
  3. 64-prompt Unconstrained Song Ci (all 16 CIPAI_SPECS x 4 titles, max_new=160)
  4. Optional Decode v3 + Multi-Dim Rerank (N=5)
  5. Verbatim showcase samples (Shi + Song Ci including 水调歌头·明月, 浣溪沙·春风, 满江红·秋夜)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from build_v11_pref_pairs import build_prefix_ids, score_poem_rule
from checkpoint import load_checkpoint
from coherence_ranker import MultiDimRanker
from config import ModelConfig, pick_device
from constrained_decode import VocabMasks, constrained_generate, ConstraintStats
from format_poem import FORMAT_SPEC, trim_to_format, validate_format
from model import MiniGPT
from pingshui import PingshuiTable
from prosody_cilin_antithesis import score_ci_cilin_rhyme, score_poem_antithesis
from prosody_inner import CIPAI_SPECS, analyze_inner_prosody, validate_cipai
import prosody_pingshui as psd
from tokenizer import EOS_TOKEN, TITLE_SEP_TOKEN, CharTokenizer


EVAL_TITLES = [
    "春风", "明月", "山中", "白日", "孤舟", "秋夜", "江南", "千里",
    "落花", "寒山", "青云", "故乡", "长河", "烟雨", "松风", "碧水",
    "暮春", "初雪", "夜泊", "登楼", "送别", "梅花", "竹林", "边塞",
    "长安", "潇湘", "秋思", "幽居", "听雨", "访僧", "西湖", "晚晴",
    "残照", "归雁", "古寺", "清溪", "月夜", "寒食", "重阳", "中秋",
    "春雨", "霜叶", "渔歌", "独酌", "江南春", "江雪", "渡口", "早行",
    "怀古", "寄远",
]

CI_TITLES = ["春风", "明月", "秋夜", "江南"]

SHOWCASE_JINTI = [
    ("5jj", 1, "春风"),
    ("7jj", 3, "秋夜"),
    ("5lv", 1, "山中"),
    ("7lv", 3, "登楼"),
    ("7jj", 1, "送别"),
    ("5lv", 3, "孤舟"),
]

SHOWCASE_CI = [
    ("浣溪沙", "春风"),
    ("水调歌头", "明月"),
    ("鹧鸪天", "秋夜"),
    ("满江红", "江雪"),
    ("念奴娇", "怀古"),
    ("蝶恋花", "江南"),
]


@torch.no_grad()
def eval_holdout_ppl(model: MiniGPT, val_ids: torch.Tensor, device: str, n_iters: int = 40, bs: int = 32) -> float:
    model.eval()
    g = torch.Generator()
    g.manual_seed(2026)
    block = min(model.cfg.block_size, 384)
    n = val_ids.size(0) - block - 1
    offsets = torch.arange(block + 1)
    losses = []
    for _ in range(n_iters):
        ix = torch.randint(0, n, (bs,), generator=g)
        idx = val_ids[ix[:, None] + offsets[None, :]].to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            _, loss = model(idx[:, :-1].contiguous(), idx[:, 1:].contiguous(), label_smoothing=0.0)
        losses.append(float(loss.item()))
    return round(math.exp(min(sum(losses) / max(len(losses), 1), 20.0)), 2)


@torch.no_grad()
def gen_single(model: MiniGPT, tok: CharTokenizer, pref: list[int], max_new: int,
               seed: int, device: str, temp: float = 0.9, top_k: int = 20) -> str:
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed(seed)
    eos_id = tok.eos_id if EOS_TOKEN in tok.stoi else None
    x = torch.tensor([pref], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        out = model.generate(
            x, max_new_tokens=max_new, temperature=temp, top_k=top_k,
            repetition_penalty=1.15, eos_id=eos_id, min_new_tokens=16,
        )
    comp = out[0, len(pref):].tolist()
    if eos_id is not None and eos_id in comp:
        comp = comp[:comp.index(eos_id)]
    return tok.decode(comp).strip()


@torch.no_grad()
def gen_batched(model: MiniGPT, tok: CharTokenizer, prefs: list[list[int]], max_new: int,
                seed: int, device: str, temp: float = 0.9, top_k: int = 20) -> list[str]:
    """Zero-padding length-grouped batched generation (~20x faster than batch=1)."""
    from collections import defaultdict
    eos_id = tok.eos_id if EOS_TOKEN in tok.stoi else None
    buckets: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
    for idx_i, p in enumerate(prefs):
        buckets[len(p)].append((idx_i, p))
    results = [""] * len(prefs)
    for plen, items in buckets.items():
        for s0 in range(0, len(items), 64):
            chunk = items[s0:s0 + 64]
            torch.manual_seed(seed + plen * 100 + s0)
            if device == "cuda":
                torch.cuda.manual_seed(seed + plen * 100 + s0)
            x = torch.tensor([c[1] for c in chunk], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                out = model.generate(
                    x, max_new_tokens=max_new, temperature=temp, top_k=top_k,
                    repetition_penalty=1.15, eos_id=eos_id, min_new_tokens=16,
                )
            for bi, (orig_idx, _) in enumerate(chunk):
                comp = out[bi, plen:].tolist()
                if eos_id is not None and eos_id in comp:
                    comp = comp[:comp.index(eos_id)]
                results[orig_idx] = tok.decode(comp).strip()
    return results


def evaluate_model(name: str, ckpt_path: str, tok: CharTokenizer, ps: PingshuiTable,
                   ranker: MultiDimRanker, val_ids: torch.Tensor | None, device: str,
                   run_rerank: bool = False) -> dict:
    t0 = time.time()
    ck = load_checkpoint(ckpt_path, device=device)
    mcfg = ModelConfig(**ck["model_config"])
    model = MiniGPT(mcfg).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    params_m = round(model.num_params() / 1e6, 2)
    ppl = eval_holdout_ppl(model, val_ids, device) if val_ids is not None else None

    # 1. 200-prompt Unconstrained Shi (5jj/7jj/5lv/7lv x 50) — batched!
    shi_rows = []
    shi_texts = []
    fmts = ["5jj", "7jj", "5lv", "7lv"]
    for fi, fmt in enumerate(fmts):
        max_new = 36 if fmt == "5jj" else (48 if fmt == "7jj" else (64 if fmt == "5lv" else 88))
        meta = [(EVAL_TITLES[i % len(EVAL_TITLES)], 1 if (i % 2 == 0) else 3) for i in range(50)]
        prefs = [build_prefix_ids(tok, fmt, t, tone=tn) for t, tn in meta]
        txts = gen_batched(model, tok, prefs, max_new=max_new, seed=2026 + fi * 1000, device=device)
        for (title, tone), txt in zip(meta, txts):
            trimmed = trim_to_format(txt, fmt)
            sc = score_poem_rule(trimmed, fmt, title, ps, ranker, tone_pattern=tone)
            sc["antithesis"] = score_poem_antithesis(trimmed, fmt, ps) if fmt in ("5lv", "7lv") else None
            shi_rows.append(sc)
            shi_texts.append(trimmed)

    n_shi = len(shi_rows)
    lv_ants = [r["antithesis"] for r in shi_rows if r.get("antithesis") is not None]
    baseline = {
        "fmt_rate": round(sum(1 for r in shi_rows if r["fmt_ok"]) / n_shi, 4),
        "strict_ge_rate": round(sum(1 for r in shi_rows if r["strict_ok"]) / n_shi, 4),
        "oor_rate": round(sum(1 for r in shi_rows if r["out_of_rhyme"]) / n_shi, 4),
        "inner_score": round(sum(r["inner_score"] for r in shi_rows) / n_shi, 4),
        "guping_rate": round(sum(1 for r in shi_rows if r["guping"] > 0) / n_shi, 4),
        "san_ping_rate": round(sum(1 for r in shi_rows if r["san_ping"] > 0) / n_shi, 4),
        "hezhang_rate": round(sum(1 for r in shi_rows if r["semantic_parallel"]) / n_shi, 4),
        "avg_antithesis": round(sum(lv_ants) / max(len(lv_ants), 1), 4),
        "avg_ood": round(sum(r["ood_bigram"] for r in shi_rows) / n_shi, 4),
        "avg_qcjh": round(sum(r["qcjh"] for r in shi_rows) / n_shi, 4),
        "avg_r_rule": round(sum(r["r_rule"] for r in shi_rows) / n_shi, 4),
        "unique_rate": round(len(set(shi_texts)) / n_shi, 4),
    }

    # 2. 64-prompt Unconstrained Song Ci (16 cipai x 4 titles, max_new=160) — batched!
    ci_meta = [(cp, t) for cp in CIPAI_SPECS.keys() for t in CI_TITLES]
    ci_prefs = [build_prefix_ids(tok, "ci", t, cipai=cp) for cp, t in ci_meta]
    ci_txts = gen_batched(model, tok, ci_prefs, max_new=160, seed=9000, device=device)
    ci_rows = []
    per_cipai_hits: dict[str, int] = {cp: 0 for cp in CIPAI_SPECS.keys()}
    for (cipai, title), txt in zip(ci_meta, ci_txts):
        res = validate_cipai(txt, cipai)
        coh = ranker.score_full(txt, fmt="", title=title)
        cil = score_ci_cilin_rhyme(txt, cipai, ps)
        if res["exact"]:
            per_cipai_hits[cipai] += 1
        ci_rows.append({
            "exact": bool(res["exact"]), "score": float(res["score"]),
            "cilin": float(cil["cilin_score"]), "ood": coh.ood_bigram_rate,
        })
    ci_texts = ci_txts

    n_ci = len(ci_rows)
    ci_baseline = {
        "ci_exact_rate": round(sum(1 for r in ci_rows if r["exact"]) / n_ci, 4),
        "ci_score": round(sum(r["score"] for r in ci_rows) / n_ci, 4),
        "ci_cilin_score": round(sum(r["cilin"] for r in ci_rows) / n_ci, 4),
        "ci_ood": round(sum(r["ood"] for r in ci_rows) / n_ci, 4),
        "ci_unique_rate": round(len(set(ci_texts)) / n_ci, 4),
        "per_cipai_exact": {cp: f"{h}/{len(CI_TITLES)}" for cp, h in per_cipai_hits.items()},
    }

    # 3. Optional Decode v3 + Multi-Dim Rerank (N=5, 80 prompts: 20 per format)
    rerank_v3 = None
    if run_rerank:
        masks = VocabMasks.build(tok, ps, device=device)
        rr_rows = []
        cstats = ConstraintStats()
        for fi, fmt in enumerate(fmts):
            for i in range(20):
                title = EVAL_TITLES[i % len(EVAL_TITLES)]
                tone = 1 if (i % 2 == 0) else 3
                best_sc = None
                for j in range(5):
                    torch.manual_seed(5000 + fi * 1000 + i * 10 + j)
                    txt, _ = constrained_generate(
                        model, tok, masks, fmt, rhyme_mode="auto", pingshui=ps,
                        tone_pattern=tone, title=title, temperature=0.9, top_k=20,
                        repetition_penalty=1.15, max_new_tokens=120, device=device,
                        stats=cstats, enforce_inner_tone=True,
                    )
                    sc = score_poem_rule(trim_to_format(txt, fmt), fmt, title, ps, ranker, tone_pattern=tone)
                    if best_sc is None or sc["r_rule"] > best_sc["r_rule"]:
                        best_sc = sc
                rr_rows.append(best_sc)
        n_rr = len(rr_rows)
        rerank_v3 = {
            "fmt_rate": round(sum(1 for r in rr_rows if r["fmt_ok"]) / n_rr, 4),
            "strict_ge_rate": round(sum(1 for r in rr_rows if r["strict_ok"]) / n_rr, 4),
            "oor_rate": round(sum(1 for r in rr_rows if r["out_of_rhyme"]) / n_rr, 4),
            "inner_score": round(sum(r["inner_score"] for r in rr_rows) / n_rr, 4),
            "guping_rate": round(sum(1 for r in rr_rows if r["guping"] > 0) / n_rr, 4),
            "san_ping_rate": round(sum(1 for r in rr_rows if r["san_ping"] > 0) / n_rr, 4),
            "avg_ood": round(sum(r["ood_bigram"] for r in rr_rows) / n_rr, 4),
            "avg_r_rule": round(sum(r["r_rule"] for r in rr_rows) / n_rr, 4),
        }

    # 4. Showcase verbatim samples (unconstrained)
    sc_jinti = []
    for si, (fmt, tone, title) in enumerate(SHOWCASE_JINTI):
        max_new = 36 if fmt == "5jj" else (48 if fmt == "7jj" else (64 if fmt == "5lv" else 88))
        pref = build_prefix_ids(tok, fmt, title, tone=tone)
        txt = trim_to_format(gen_single(model, tok, pref, max_new=max_new, seed=7000 + si, device=device), fmt)
        sc = score_poem_rule(txt, fmt, title, ps, ranker, tone_pattern=tone)
        sc_jinti.append({"fmt": fmt, "tone": tone, "title": title, "text": txt,
                         "strict_ok": sc["strict_ok"], "inner_score": sc["inner_score"], "r_rule": sc["r_rule"]})

    sc_ci = []
    for si, (cipai, title) in enumerate(SHOWCASE_CI):
        pref = build_prefix_ids(tok, "ci", title, cipai=cipai)
        txt = gen_single(model, tok, pref, max_new=160, seed=8000 + si, device=device)
        res = validate_cipai(txt, cipai)
        sc_ci.append({"cipai": cipai, "title": title, "text": txt,
                      "exact": bool(res["exact"]), "ci_score": float(res["score"])})

    out = {
        "name": name,
        "ckpt": ckpt_path,
        "params_m": params_m,
        "holdout_ppl": ppl,
        "baseline": baseline,
        "ci_baseline": ci_baseline,
        "rerank_v3": rerank_v3,
        "showcase": {"jinti": sc_jinti, "ci": sc_ci},
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[eval] {name:24s} | {params_m:6.2f}M | PPL={str(ppl):>5s} | "
        f"Shi_strict={baseline['strict_ge_rate']*100:5.1f}% OOR={baseline['oor_rate']*100:4.1f}% "
        f"Inner={baseline['inner_score']*100:5.2f}% R={baseline['avg_r_rule']:.4f} | "
        f"Ci_exact={ci_baseline['ci_exact_rate']*100:5.1f}% Ci_score={ci_baseline['ci_score']:.4f} "
        f"({out['elapsed_s']}s)",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified apples-to-apples v12 vs v13-Frontier benchmark")
    ap.add_argument("--model", action="append", required=True, help="name=ckpt_path (repeatable)")
    ap.add_argument("--rerank-models", default="", help="Comma-separated model names to also run Decode v3 Rerank")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--val-txt", default="data/v10/holdout.txt")
    ap.add_argument("--synonym-fields", default="data/v10/synonym_fields.json")
    ap.add_argument("--diction-ngram", default="data/v10/diction_ngram.json")
    ap.add_argument("--out", default="outputs/v13/v12_vs_v13_comparison.json")
    args = ap.parse_args()

    device = pick_device()
    tok = CharTokenizer.load(args.tokenizer)
    ps = PingshuiTable.load(args.pingshui)
    ranker = MultiDimRanker(
        synonym_path=args.synonym_fields if os.path.isfile(args.synonym_fields) else "",
        ngram_path=args.diction_ngram if os.path.isfile(args.diction_ngram) else "",
    )
    val_ids = None
    if os.path.isfile(args.val_txt):
        val_ids = torch.tensor(tok.encode(Path(args.val_txt).read_text(encoding="utf-8")), dtype=torch.int32)

    rr_set = {x.strip() for x in args.rerank_models.split(",") if x.strip()}
    results = []
    for spec in args.model:
        name, path = spec.split("=", 1)
        if not os.path.isfile(path):
            print(f"[skip] missing checkpoint: {path}", flush=True)
            continue
        results.append(evaluate_model(name, path, tok, ps, ranker, val_ids, device, run_rerank=(name in rr_set)))

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] wrote unified comparison -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
