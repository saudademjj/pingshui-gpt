"""Unified v10 model evaluation（P7）：在 v9 评测基础上加
合掌率 / 雅俗 OOD 率 / 起承转合得分 / 标题相关度，并**默认用平水韵严口径**判出韵。

保留 baseline / constrained / rerank 三模式对比；rerank 用 v10 MultiDimRanker。

新增/变更（相对 eval_v9_models）：
- 出韵/完全合律：psd.analyze_poem(strict=True)（V10_PLAN P0 严口径）。
- 解码：constrained_generate 走 v10 B′（首句约束 + 韵部预定 + 多音字保候选集 + tone_pattern）。
- 重排序：MultiDimRanker.score_full（合掌 + 雅俗OOD + 起承转合 + 标题相关度）。
- 指标新增：semantic_parallelism_rate / avg_ood_bigram / avg_qcjh / avg_title_rel。

用法：
    python src/eval_v10_models.py --ckpt checkpoints/v10/v10_m_final.pt --mode rerank --per_format 100
    python src/eval_v10_models.py --ckpt checkpoints/mini_gpt_v9.pt --tokenizer checkpoints/tokenizer_v9.json --mode rerank
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from checkpoint import load_checkpoint
from config import ModelConfig, TrainConfig, device_info
from coherence_ranker import MultiDimRanker
from constrained_decode import VocabMasks, constrained_generate, ConstraintStats
from format_poem import FORMAT_SPEC, split_phrases, trim_to_format, validate_format
from model import MiniGPT
from pingshui import PingshuiTable
import prosody_pingshui as psd
from tokenizer import (
    EOS_TOKEN, TITLE_SEP_TOKEN, CharTokenizer,
)

DEFAULT_PROMPTS = ["春风", "明月", "山中", "白日", "孤舟", "秋夜", "江南", "千里",
                   "落花", "寒山", "青云", "故乡", "长河", "烟雨", "松风", "碧水"]
DEFAULT_FORMATS = ["5jj", "7jj", "5lv", "7lv"]
DEFAULT_TONES = [1, 3]
DEFAULT_SEEDS = [2026, 2027, 2028, 2029, 2030]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=None)
    ap.add_argument("--ckpt_dir", default=None)
    ap.add_argument("--tokenizer", default="data/v10/tokenizer_v10.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--out", default="outputs/v10_full_report.json")
    ap.add_argument("--samples_out", default="outputs/v10_samples.jsonl")
    ap.add_argument("--best_out", default="outputs/v10_best_samples.txt")
    ap.add_argument("--per_format", type=int, default=50)
    ap.add_argument("--candidates", type=int, default=5)
    ap.add_argument("--mode", choices=["baseline", "constrained", "rerank"], default="rerank")
    ap.add_argument("--rhyme_mode", choices=["auto", "fixed"], default="auto")
    ap.add_argument("--fixed_rhyme", type=int, default=None)
    ap.add_argument("--max_new", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--rep_penalty", type=float, default=1.15)
    return ap.parse_args()


def find_ckpts(args):
    if args.ckpt:
        return args.ckpt
    if args.ckpt_dir:
        found = sorted(
            glob.glob(os.path.join(args.ckpt_dir, "*.safetensors"))
            + glob.glob(os.path.join(args.ckpt_dir, "*.pt"))
        )
        return [p for p in found if not os.path.basename(p).startswith("tokenizer")]
    raise SystemExit("需提供 --ckpt 或 --ckpt_dir")


def load_model(path, tok, device):
    ck = load_checkpoint(path, device=device)
    mcfg = ModelConfig(**ck["model_config"]); mcfg.vocab_size = tok.vocab_size
    m = MiniGPT(mcfg).to(device); m.load_state_dict(ck["model_state"]); m.eval()
    return m, mcfg, ck


def baseline_text(model, tok, device, prompt, fmt, tone, seed, args):
    torch.manual_seed(seed)
    ids = [tok.bos_id]
    fid = tok.fmt_id(fmt)
    if fid is not None:
        ids.append(fid)
    tid = tok.tone_id(tone)
    if tid is not None:
        ids.append(tid)
    has_title_sep = TITLE_SEP_TOKEN in tok.stoi
    if has_title_sep:
        ids += tok.encode(prompt) + [tok.stoi[TITLE_SEP_TOKEN]]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=args.max_new, temperature=args.temperature,
                         top_k=args.top_k, repetition_penalty=args.rep_penalty,
                         eos_id=tok.eos_id if EOS_TOKEN in tok.stoi else None, min_new_tokens=12)
    # 若使用了 [TITLE] 槽，仅解码 [TITLE] 之后生成的正文，避免把标题拼进首句导致首句多字！
    gen_ids = out[0, len(ids):].tolist() if has_title_sep else out[0].tolist()
    return tok.decode(gen_ids)


def constrained_text(model, tok, masks, ps, device, prompt, fmt, tone, seed, args, stats):
    torch.manual_seed(seed)
    use_title = TITLE_SEP_TOKEN in tok.stoi
    text, _ = constrained_generate(
        model, tok, masks, fmt, rhyme_group=args.fixed_rhyme, rhyme_mode=args.rhyme_mode,
        pingshui=ps, tone_pattern=tone,
        title=(prompt if use_title else ""), prompt=("" if use_title else prompt),
        temperature=args.temperature, top_k=args.top_k, repetition_penalty=args.rep_penalty,
        max_new_tokens=args.max_new, device=device, stats=stats)
    return text


def build_row(text, fmt, prompt, tone, ps, ranker):
    trimmed = trim_to_format(text, fmt)
    ge = psd.analyze_poem({"format": fmt, "text": trimmed}, ps, strict=True)
    perfect = bool(ge and ge["perfect_ge"])
    oor = bool(ge and ge["out_of_rhyme"])
    dup = bool(ge and ge["dup_rhyme"])
    tone_main = ps.tone_pattern(split_phrases(trimmed))
    coh = ranker.score_full(trimmed, fmt=fmt, title=prompt)
    fmt_ok = validate_format(trimmed, fmt)
    score = (100 * fmt_ok + 40 * perfect - 30 * oor + 15 * (tone_main == tone)
             + 20 * (0 if coh.semantic_parallel else 1) + 15 * coh.qcjh_score
             - 15 * coh.ood_bigram_rate + 10 * coh.title_relevance
             - (10 if coh.abrupt_referent else 0))
    return {
        "prompt": prompt, "fmt": fmt, "tone_req": tone, "tone_main": tone_main,
        "format_ok": fmt_ok, "perfect_ge": perfect, "out_of_rhyme": oor, "dup_rhyme": dup,
        "semantic_parallel": coh.semantic_parallel, "ood_bigram_rate": coh.ood_bigram_rate,
        "qcjh_score": coh.qcjh_score, "title_relevance": coh.title_relevance,
        "abrupt_referent": coh.abrupt_referent, "coherence_conflict": coh.has_conflict,
        "text": trimmed, "score": round(float(score), 3),
    }


def summarize(rows, formats):
    n = len(rows) or 1
    def rate(k):
        return sum(1 for r in rows if r.get(k)) / n
    def avg(k):
        return sum(r.get(k, 0) for r in rows) / n
    s = {
        "n": len(rows),
        "format_ok_rate": rate("format_ok"),
        "perfect_ge_rate_strict": rate("perfect_ge"),
        "out_of_rhyme_rate_strict": rate("out_of_rhyme"),
        "dup_rhyme_rate": rate("dup_rhyme"),
        "tone_hit_rate": sum(1 for r in rows if r["tone_main"] == r["tone_req"]) / n,
        "semantic_parallelism_rate": rate("semantic_parallel"),
        "avg_ood_bigram": avg("ood_bigram_rate"),
        "avg_qcjh": avg("qcjh_score"),
        "avg_title_relevance": avg("title_relevance"),
        "abrupt_referent_rate": rate("abrupt_referent"),
        "coherence_conflict_rate": rate("coherence_conflict"),
    }
    s["format_breakdown"] = {}
    for fmt in formats:
        fr = [r for r in rows if r["fmt"] == fmt]
        if not fr:
            continue
        m = len(fr)
        s["format_breakdown"][fmt] = {
            "n": m,
            "perfect_ge_rate_strict": sum(1 for r in fr if r["perfect_ge"]) / m,
            "out_of_rhyme_rate_strict": sum(1 for r in fr if r["out_of_rhyme"]) / m,
            "semantic_parallelism_rate": sum(1 for r in fr if r["semantic_parallel"]) / m,
        }
    return s


@torch.no_grad()
def evaluate(model, tok, ps, masks, ranker, device, args):
    selected, all_rows = [], []
    cstats = ConstraintStats()
    for fmt in DEFAULT_FORMATS:
        got = i = 0
        while got < args.per_format:
            prompt = DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)]
            tone = DEFAULT_TONES[i % len(DEFAULT_TONES)]
            seed_base = DEFAULT_SEEDS[i % len(DEFAULT_SEEDS)] + i * 1000
            n_cand = args.candidates if args.mode in ("baseline", "rerank") else 1
            cands = []
            for j in range(n_cand):
                seed = seed_base + j
                if args.mode == "baseline":
                    txt = baseline_text(model, tok, device, prompt, fmt, tone, seed, args)
                else:
                    txt = constrained_text(model, tok, masks, ps, device, prompt, fmt, tone, seed, args, cstats)
                cands.append(build_row(txt, fmt, prompt, tone, ps, ranker))
            if args.mode == "rerank":
                cands.sort(key=lambda r: r["score"], reverse=True)
            else:
                cands.sort(key=lambda r: r["score"], reverse=True)
            best = cands[0]
            selected.append(best); all_rows.extend(cands)
            got += 1; i += 1
    return summarize(selected, DEFAULT_FORMATS), selected, cstats


def main():
    args = parse_args()
    device = TrainConfig().device
    tok = CharTokenizer.load(args.tokenizer)
    ps = PingshuiTable.load(args.pingshui)
    ranker = MultiDimRanker()
    masks = VocabMasks.build(tok, ps, device=device)
    print(f"Device={device_info(device)} | mode={args.mode} | per_format={args.per_format}")

    runs = []
    all_samples = []
    for path in find_ckpts(args):
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"[eval] {path}")
        model, mcfg, ck = load_model(path, tok, device)
        q, samples, cstats = evaluate(model, tok, ps, masks, ranker, device, args)
        for r in samples:
            r["model_name"] = name
        runs.append({"model_name": name, "ckpt": path,
                     "n_params": model.num_params(),
                     "constraint_relax": {"rhyme": cstats.relaxed_rhyme,
                                          "level": cstats.relaxed_level, "fallback": cstats.fell_back},
                     "quality_summary": q})
        all_samples.extend(samples)
        print(f"  fmt={q['format_ok_rate']*100:.1f}% 严合律={q['perfect_ge_rate_strict']*100:.1f}% "
              f"严出韵={q['out_of_rhyme_rate_strict']*100:.1f}% 合掌={q['semantic_parallelism_rate']*100:.1f}% "
              f"OOD={q['avg_ood_bigram']:.3f} 起承转合={q['avg_qcjh']:.2f}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {"settings": {"mode": args.mode, "per_format": args.per_format,
                           "candidates": args.candidates, "strict_rhyme": True,
                           "scheme": "v10 严口径 + 合掌 + 雅俗OOD + 起承转合 + 标题相关"},
              "runs": runs}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    os.makedirs(os.path.dirname(args.samples_out) or ".", exist_ok=True)
    with open(args.samples_out, "w", encoding="utf-8") as f:
        for r in all_samples:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    best = sorted([r for r in all_samples], key=lambda r: r["score"], reverse=True)[:60]
    with open(args.best_out, "w", encoding="utf-8") as f:
        for r in best:
            f.write(f"[{r['model_name']}|{r['fmt']}|{r['prompt']}|score={r['score']:.1f}|"
                    f"严合律={r['perfect_ge']}|合掌={r['semantic_parallel']}]\n{r['text']}\n\n")
    print(f"[ok] -> {args.out}")


if __name__ == "__main__":
    main()
