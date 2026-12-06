"""Unified v9 model evaluation：格式 + 韵部 + 平仄谱 + 平水韵格律 + 连贯，
并对比三种解码：baseline / 约束解码(B) / 约束解码+连贯重排序(B+C)。

在 v7/v8 评测基础上新增（全部以《平水韵》为口径，见 V9 口径校准）：
- perfect_ge_rate     完全合律率（平仄谱全中：韵脚平 + 白脚仄 + 不出韵 + 不重韵）
- out_of_rhyme_rate   出韵率（平水韵 30 平声韵部，多音字可平可仄）
- dup_rhyme_rate      重韵率
- ze_bai_rate         白脚仄收率
- tone_hit_rate       平仄谱命中率（请求 [TONE]=T 时，生成诗判定谱式是否为 T）
- coherence_conflict_rate  连贯矛盾率（天气/季节/昼夜互斥，主线 C 口径）

解码模式（--mode）：
- baseline    ：原始采样（v8 口径，仅 FMT[+RHYME][+TONE] 前缀软条件）
- constrained ：约束解码（主线 B，平水韵硬约束 + auto 锁韵）
- rerank      ：约束解码生成多候选 + 连贯重排序取最优（主线 B + C）

用法：
    python src/eval_v9_models.py --ckpt_dir checkpoints/v9 --per_format 100 --mode rerank
    python src/eval_v9_models.py --ckpt checkpoints/mini_gpt_v9.pt --mode constrained
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict
from typing import Any

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, device_info
from coherence_ranker import CoherenceRanker
from constrained_decode import VocabMasks, constrained_generate, ConstraintStats
from eval_common import quality_summary
from eval_v7_models import (
    estimate_loss_on_path, illegal_char_rate, eos_ended,
    split_name_from_ckpt, val_path_for_fold, mean_std,
)
from eval_quality import repetition_rate
from format_poem import FORMAT_SPEC, _split_sentences, split_phrases, trim_to_format, validate_format
from model import MiniGPT
from prosody import RHYME_GROUP_NAMES, ProsodyTable
from pingshui import PingshuiTable
import prosody_pingshui as psd
from rhyme_eval import ProsodyLoader, RhymeDetector
from tokenizer import (
    BOS_TOKEN, EOS_TOKEN, FMT_TOKEN_MAP, RHYME_TOKEN_MAP,
    TONE_TOKEN_MAP, TONE_PATTERN_NAMES, TITLE_SEP_TOKEN, CharTokenizer,
)


DEFAULT_PROMPTS = [
    "春风", "明月", "山中", "白日", "孤舟", "秋夜", "江南", "千里",
    "落花", "寒山", "青云", "故乡", "长河", "烟雨", "松风", "碧水",
    "归雁", "远树", "清泉", "晚钟",
]
DEFAULT_FORMATS = ["5jj", "7jj", "5lv", "7lv"]
# 评测请求的中华新韵韵部（沿用 v8，作为模型软条件输入）
DEFAULT_RHYMES = [8, 9, 11, 12, 7, 10]
# 评测请求的平仄谱（v9 新增软条件）：平起入韵 / 仄起入韵
DEFAULT_TONES = [1, 3]
DEFAULT_SEEDS = [2026, 2027, 2028, 2029, 2030]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default="checkpoints/v9")
    ap.add_argument("--ckpt", action="append", default=None)
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v9.json")
    ap.add_argument("--prosody", default="data/v8/prosody_table.json", help="中华新韵表（韵部命中/押韵率）")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json", help="平水韵表（格律/平仄谱）")
    ap.add_argument("--data_dir", default="data/v9")
    ap.add_argument("--out", default="outputs/v9_cv_report.json")
    ap.add_argument("--samples_out", default="outputs/v9_samples.jsonl")
    ap.add_argument("--failures_out", default="outputs/v9_failures.jsonl")
    ap.add_argument("--best_out", default="outputs/v9_best_samples.txt")
    ap.add_argument("--per_format", type=int, default=100)
    ap.add_argument("--candidates", type=int, default=4,
                    help="baseline/约束解码每 prompt 候选数；rerank 模式下用于连贯重排序")
    ap.add_argument("--mode", choices=["baseline", "constrained", "rerank"], default="rerank")
    ap.add_argument("--rhyme_mode", choices=["auto", "fixed"], default="auto",
                    help="约束解码韵部模式：auto=模型自选首韵脚后锁定；fixed 需配合 --fixed_rhyme")
    ap.add_argument("--fixed_rhyme", type=int, default=None, help="平水韵平声韵部 1-30（fixed 模式）")
    ap.add_argument("--eval_iters", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--max_new", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--rep_penalty", type=float, default=1.15)
    ap.add_argument("--compile", dest="use_compile", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def find_ckpts(args) -> list[str]:
    if args.ckpt:
        paths = args.ckpt
    else:
        paths = sorted(glob.glob(os.path.join(args.ckpt_dir, "*.pt")))
    return [p for p in paths if not os.path.basename(p).startswith("tokenizer")]


def load_model(ckpt_path: str, tokenizer: CharTokenizer, device: str, use_compile: bool = False):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    mcfg.vocab_size = tokenizer.vocab_size
    model = MiniGPT(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    if use_compile:
        try:
            model = torch.compile(model)
        except Exception as e:
            print(f"[warn] compile failed for {ckpt_path}: {e}")
    model.eval()
    return model, mcfg, ckpt


def _baseline_text(model, tokenizer, device, prompt, fmt, rhyme_req, tone_req, seed, args) -> str:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    ids = [tokenizer.bos_id]
    fid = tokenizer.fmt_id(fmt)
    if fid is not None:
        ids.append(fid)
    rid = tokenizer.rhyme_id(rhyme_req)
    if rid is not None:
        ids.append(rid)
    tid = tokenizer.tone_id(tone_req)
    if tid is not None:
        ids.append(tid)
    # v9 协议：prompt 作为「标题」放入 [TITLE] 槽，再让模型从正文开始生成。
    # 否则模型会把 prompt 当作标题开头继续扩写（如「春风」→「春风二首一何人」），
    # 导致正文错位。仅当词表含 TITLE 分隔符时启用（v9 模型）。
    from tokenizer import TITLE_SEP_TOKEN
    if TITLE_SEP_TOKEN in tokenizer.stoi:
        ids += tokenizer.encode(prompt)
        ids.append(tokenizer.stoi[TITLE_SEP_TOKEN])
    else:
        ids += tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        x, max_new_tokens=args.max_new, temperature=args.temperature, top_k=args.top_k,
        repetition_penalty=args.rep_penalty,
        eos_id=tokenizer.eos_id if EOS_TOKEN in tokenizer.stoi else None, min_new_tokens=12)
    return tokenizer.decode(out[0].tolist())


def _constrained_text(model, tokenizer, masks, pingshui, device, prompt, fmt, seed, args,
                      stats: ConstraintStats) -> str:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # v9 协议：prompt 作为「标题/主题」，正文整体由约束解码新生成（不强行以 prompt 起句）。
    use_title = (TITLE_SEP_TOKEN in tokenizer.stoi)
    text, _ = constrained_generate(
        model, tokenizer, masks, fmt,
        rhyme_group=args.fixed_rhyme, rhyme_mode=args.rhyme_mode, pingshui=pingshui,
        title=(prompt if use_title else ""),
        prompt=("" if use_title else prompt),
        temperature=args.temperature, top_k=args.top_k,
        repetition_penalty=args.rep_penalty, max_new_tokens=args.max_new,
        device=device, stats=stats)
    return text


def build_row(text: str, tokenizer, xinyun: ProsodyTable, pingshui: PingshuiTable,
              ranker: CoherenceRanker, detector: RhymeDetector,
              prompt: str, fmt: str, rhyme_req: int, tone_req: int, seed: int) -> dict[str, Any]:
    """对一首生成诗计算 v9 全量指标（平水韵口径 + 平仄谱 + 连贯）。"""
    trimmed = trim_to_format(text, fmt)
    phrases = split_phrases(trimmed)
    sentences = _split_sentences(trimmed)
    rep = repetition_rate(trimmed)
    compliant = validate_format(trimmed, fmt)
    raw_phrases = split_phrases(text)
    target_phrases = FORMAT_SPEC[fmt][1]
    exact_compliant = compliant and (len(raw_phrases) == target_phrases)
    over_generated = len(raw_phrases) > target_phrases

    # 押韵率（中华新韵 RhymeDetector，沿用 v7/v8 口径以可比）
    rres = detector.detect(trimmed, fmt)
    rhymed = bool(rres.rhymed)
    rhyme_decidable = bool(rres.decidable)

    # 韵部命中（中华新韵软条件，沿用 v8）
    main_rhyme = xinyun.poem_rhyme_group(phrases)
    rhyme_consistency = xinyun.rhyme_consistency(phrases)
    rhyme_cond_hit = (rhyme_req > 0 and main_rhyme == rhyme_req)

    # 平水韵格律（v9 核心口径）
    ge = psd.analyze_poem({"format": fmt, "text": trimmed}, pingshui)
    if ge is not None:
        perfect_ge = ge["perfect_ge"]
        out_of_rhyme = ge["out_of_rhyme"]
        dup_rhyme = ge["dup_rhyme"]
        ze_bai = ge["ze_bai"]
        ping_rhyme = ge["ping_rhyme"]
    else:
        perfect_ge = out_of_rhyme = dup_rhyme = ze_bai = ping_rhyme = False

    # 平仄谱命中（v9 新增）
    tone_main = pingshui.tone_pattern(phrases)
    tone_hit = (tone_req > 0 and tone_main == tone_req)

    # 连贯（主线 C 口径）
    coh = ranker.score(trimmed)

    illegal = illegal_char_rate(trimmed)
    ended = eos_ended(torch.tensor(tokenizer.encode(text)),
                      tokenizer.eos_id if EOS_TOKEN in tokenizer.stoi else None)

    score = (
        (100.0 if compliant else 0.0)
        + (10.0 if exact_compliant else 0.0)
        + (40.0 if perfect_ge else 0.0)
        + (20.0 if rhymed else 0.0)
        + (15.0 if rhyme_cond_hit else 0.0)
        + (15.0 if tone_hit else 0.0)
        + coh.score * 20.0
        + (5.0 if ended else 0.0)
        - rep * 20.0 - illegal * 50.0
        - abs(len(phrases) - target_phrases)
    )
    return {
        "prompt": prompt, "fmt_requested": fmt,
        "rhyme_requested": rhyme_req, "rhyme_main": main_rhyme, "rhyme_cond_hit": rhyme_cond_hit,
        "rhyme_consistency": round(rhyme_consistency, 6),
        "tone_requested": tone_req, "tone_main": tone_main, "tone_hit": tone_hit,
        "perfect_ge": perfect_ge, "out_of_rhyme": out_of_rhyme, "dup_rhyme": dup_rhyme,
        "ze_bai": ze_bai, "ping_rhyme": ping_rhyme,
        "coherence_score": coh.score, "coherence_conflict": coh.has_conflict,
        "coherence_conflicts": coh.conflicts,
        "seed": seed, "text": trimmed, "raw_text": text,
        "n_sentences": len(sentences), "n_phrases": len(phrases),
        "raw_n_phrases": len(raw_phrases),
        "requested_compliant": compliant, "exact_compliant": exact_compliant,
        "over_generated": over_generated,
        "rhymed": rhymed, "rhyme_decidable": rhyme_decidable,
        "rep_rate": round(rep, 6), "illegal_char_rate": round(illegal, 6),
        "eos_ended": ended, "score": round(score, 6),
    }


def v9_summary(selected: list[dict], formats: list[str], *, per_format: int,
               candidate_per_prompt: int) -> dict:
    """在 quality_summary（格式/押韵/重复/EOS + 韵部命中）基础上叠加 v9 平水韵 + 平仄谱 + 连贯。"""
    base = quality_summary(selected, formats, per_format=per_format,
                           candidate_per_prompt=candidate_per_prompt, with_rhyme_cond=True)
    n = len(selected) or 1

    def rate(key):
        return sum(1 for r in selected if r.get(key)) / n

    base["perfect_ge_rate"] = rate("perfect_ge")
    base["out_of_rhyme_rate"] = rate("out_of_rhyme")
    base["dup_rhyme_rate"] = rate("dup_rhyme")
    base["ze_bai_rate"] = rate("ze_bai")
    base["ping_rhyme_rate"] = rate("ping_rhyme")
    base["tone_hit_rate"] = rate("tone_hit")
    base["coherence_conflict_rate"] = rate("coherence_conflict")
    base["avg_coherence_score"] = sum(r.get("coherence_score", 0) for r in selected) / n

    for fmt in formats:
        rows = [r for r in selected if r["fmt_requested"] == fmt]
        if not rows or fmt not in base["format_breakdown"]:
            continue
        m = len(rows)
        blk = base["format_breakdown"][fmt]
        blk["perfect_ge_rate"] = sum(1 for r in rows if r.get("perfect_ge")) / m
        blk["out_of_rhyme_rate"] = sum(1 for r in rows if r.get("out_of_rhyme")) / m
        blk["dup_rhyme_rate"] = sum(1 for r in rows if r.get("dup_rhyme")) / m
        blk["tone_hit_rate"] = sum(1 for r in rows if r.get("tone_hit")) / m
        blk["coherence_conflict_rate"] = sum(1 for r in rows if r.get("coherence_conflict")) / m
    return base


@torch.no_grad()
def evaluate_generation(model, tokenizer, xinyun, pingshui, masks, ranker, detector,
                        device, args) -> tuple[dict, list[dict], list[dict], list[dict], ConstraintStats]:
    selected: list[dict] = []
    all_candidates: list[dict] = []
    failures: list[dict] = []
    best_by_format: list[dict] = []
    cstats = ConstraintStats()

    for fmt in DEFAULT_FORMATS:
        fmt_samples: list[dict] = []
        i = 0
        while len(fmt_samples) < args.per_format:
            prompt = DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)]
            rhyme_req = DEFAULT_RHYMES[i % len(DEFAULT_RHYMES)]
            tone_req = DEFAULT_TONES[i % len(DEFAULT_TONES)]
            seed_base = DEFAULT_SEEDS[i % len(DEFAULT_SEEDS)] + i * 1000

            cand_rows: list[dict] = []
            n_cand = args.candidates if args.mode in ("baseline", "rerank") else 1
            for j in range(n_cand):
                seed = seed_base + j
                if args.mode == "baseline":
                    text = _baseline_text(model, tokenizer, device, prompt, fmt,
                                          rhyme_req, tone_req, seed, args)
                else:
                    text = _constrained_text(model, tokenizer, masks, pingshui, device,
                                             prompt, fmt, seed, args, cstats)
                cand_rows.append(build_row(text, tokenizer, xinyun, pingshui, ranker, detector,
                                           prompt, fmt, rhyme_req, tone_req, seed))

            # 选最优：rerank 用连贯分优先（同分用综合 score）；否则用综合 score
            if args.mode == "rerank":
                cand_rows.sort(key=lambda r: (r["coherence_score"], r["score"]), reverse=True)
            else:
                cand_rows.sort(key=lambda r: r["score"], reverse=True)

            for rank, cand in enumerate(cand_rows):
                c = dict(cand)
                c["candidate_rank"] = rank
                c["is_selected"] = rank == 0
                c["is_failure"] = not (c["requested_compliant"] and c["perfect_ge"])
                all_candidates.append(c)
                if c["is_failure"]:
                    failures.append(c)
            best = dict(cand_rows[0])
            best["candidate_rank"] = 0
            best["is_selected"] = True
            best["is_failure"] = not (best["requested_compliant"] and best["perfect_ge"])
            fmt_samples.append(best)
            i += 1
        fmt_samples.sort(key=lambda r: r["score"], reverse=True)
        best_by_format.extend(fmt_samples[:5])
        selected.extend(fmt_samples)

    summary = v9_summary(selected, DEFAULT_FORMATS,
                         per_format=args.per_format, candidate_per_prompt=args.candidates)
    return summary, all_candidates, failures, best_by_format, cstats


def write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: str) -> list[dict]:
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_best_text(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines = []
    for r in rows:
        rname = RHYME_GROUP_NAMES.get(r.get("rhyme_requested", 0), "?")
        tname = TONE_PATTERN_NAMES.get(r.get("tone_requested", 0), "?")
        lines.append(
            f"[{r['model_name']} | {r['fmt_requested']} | 韵{r['rhyme_requested']}({rname}) | "
            f"谱{r['tone_requested']}({tname}) | {r['prompt']} | score={r['score']:.1f} | "
            f"合律={r['perfect_ge']} | 谱中={r['tone_hit']} | 矛盾={r['coherence_conflict']}]\n{r['text']}\n"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def summarize_by_variant(runs: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        grouped[run["variant"]].append(run)

    def srows(rows):
        if not rows:
            return {"n_runs": 0}
        def q(key):
            return mean_std([r["quality_summary"].get(key) for r in rows])
        return {
            "n_runs": len(rows),
            "val_loss": mean_std([r.get("val_loss") for r in rows]),
            "holdout_loss": mean_std([r.get("holdout_loss") for r in rows]),
            "requested_format_compliance_rate": q("requested_format_compliance_rate"),
            "perfect_ge_rate": q("perfect_ge_rate"),
            "out_of_rhyme_rate": q("out_of_rhyme_rate"),
            "dup_rhyme_rate": q("dup_rhyme_rate"),
            "tone_hit_rate": q("tone_hit_rate"),
            "rhyme_cond_hit_rate": q("rhyme_cond_hit_rate"),
            "coherence_conflict_rate": q("coherence_conflict_rate"),
            "avg_rep_rate": q("avg_rep_rate"),
        }
    out = {}
    for variant, rows in grouped.items():
        cv = [r for r in rows if str(r.get("fold", "")).isdigit()]
        fin = [r for r in rows if str(r.get("fold", "")) == "final"]
        s = srows(rows)
        s["cv_only"] = srows(cv)
        s["final_only"] = srows(fin)
        out[variant] = s
    return out


def write_all_outputs(args, runs, samples, failures, best_rows):
    report = {
        "settings": {
            "ckpt_dir": args.ckpt_dir, "tokenizer": args.tokenizer,
            "pingshui": args.pingshui, "prosody": args.prosody,
            "data_dir": args.data_dir, "mode": args.mode, "rhyme_mode": args.rhyme_mode,
            "per_format": args.per_format, "candidates": args.candidates,
            "prompts": DEFAULT_PROMPTS, "formats": DEFAULT_FORMATS,
            "rhymes": DEFAULT_RHYMES, "tones": DEFAULT_TONES, "seeds": DEFAULT_SEEDS,
            "scheme": "v9 平水韵格律口径 + 平仄谱命中 + 连贯矛盾率",
        },
        "runs": runs,
        "by_variant": summarize_by_variant(runs),
    }
    write_jsonl(args.samples_out, samples)
    write_jsonl(args.failures_out, failures)
    write_best_text(args.best_out, best_rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = f"{args.out}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    os.replace(tmp, args.out)


def load_resume_state(args):
    if not args.resume or not os.path.exists(args.out):
        return [], [], [], set()
    with open(args.out, encoding="utf-8") as f:
        report = json.load(f)
    runs, names = [], set()
    for run in report.get("runs", []):
        q = run.get("quality_summary", {})
        if q.get("per_format") == args.per_format and q.get("candidate_per_prompt") == args.candidates:
            runs.append(run)
            names.add(run["model_name"])
    samples = [r for r in read_jsonl(args.samples_out) if r.get("model_name") in names]
    failures = [r for r in read_jsonl(args.failures_out) if r.get("model_name") in names]
    have = {r.get("model_name") for r in samples}
    stale = names - have
    if stale:
        print(f"[resume] 丢弃明细缺失的 run（重算）: {sorted(stale)}")
        names -= stale
        runs = [r for r in runs if r["model_name"] in names]
        samples = [r for r in samples if r.get("model_name") in names]
        failures = [r for r in failures if r.get("model_name") in names]
    if names:
        print(f"[resume] reuse {len(names)} runs from {args.out}")
    return runs, samples, failures, names


def main() -> None:
    args = parse_args()
    tcfg = TrainConfig()
    device = tcfg.device
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    tokenizer = CharTokenizer.load(args.tokenizer)
    xinyun = ProsodyTable.load(args.prosody)
    pingshui = PingshuiTable.load(args.pingshui)
    detector = RhymeDetector(ProsodyLoader(xinyun))
    ranker = CoherenceRanker()
    masks = VocabMasks.build(tokenizer, pingshui, device=device)

    ckpt_paths = find_ckpts(args)
    if not ckpt_paths:
        raise RuntimeError(f"No checkpoints found in {args.ckpt_dir}")

    print(f"Device: {device_info(device)}")
    print(f"Tokenizer: {args.tokenizer} (vocab={tokenizer.vocab_size})")
    print(f"平水韵: {args.pingshui} ({len(pingshui.table):,} 字) | 中华新韵: {len(xinyun.table):,} 字")
    print(f"Mode: {args.mode} | rhyme_mode: {args.rhyme_mode} | candidates: {args.candidates}")
    print(f"Checkpoints: {len(ckpt_paths)}")

    all_runs, all_samples, all_failures, completed = load_resume_state(args)
    holdout_path = os.path.join(args.data_dir, "holdout.txt")

    for ckpt_path in ckpt_paths:
        name = os.path.splitext(os.path.basename(ckpt_path))[0]
        if name in completed:
            print(f"\n[skip] {ckpt_path}")
            continue
        print(f"\n[eval] {ckpt_path}")
        model, mcfg, ckpt = load_model(ckpt_path, tokenizer, device, use_compile=args.use_compile)
        variant, fold = split_name_from_ckpt(ckpt_path, ckpt)
        batch_size = args.batch_size or min(192, max(16, 24576 // max(1, mcfg.block_size)))
        vpath = val_path_for_fold(args.data_dir, fold)
        val_loss = estimate_loss_on_path(model, mcfg, tokenizer, vpath, device, args.eval_iters, batch_size)
        holdout_loss = estimate_loss_on_path(model, mcfg, tokenizer, holdout_path, device, args.eval_iters, batch_size)

        q, samples, failures, best_rows, cstats = evaluate_generation(
            model, tokenizer, xinyun, pingshui, masks, ranker, detector, device, args)
        for r in samples + failures + best_rows:
            r["model_name"] = name
            r["variant"] = variant
            r["fold"] = fold

        run = {
            "model_name": name, "ckpt": ckpt_path, "variant": variant, "fold": fold,
            "step": ckpt.get("step"), "val_loss": val_loss,
            "val_ppl": math.exp(min(20, val_loss)) if val_loss is not None else None,
            "holdout_loss": holdout_loss,
            "holdout_ppl": math.exp(min(20, holdout_loss)) if holdout_loss is not None else None,
            "n_params": sum(p.numel() for p in (model._orig_mod if hasattr(model, "_orig_mod") else model).parameters()),
            "model_config": ckpt.get("model_config"),
            "constraint_relax": {"rhyme": cstats.relaxed_rhyme, "level": cstats.relaxed_level,
                                 "fallback": cstats.fell_back},
            "quality_summary": q,
        }
        print(
            f"  val={val_loss if val_loss is not None else 'n/a'} "
            f"holdout={holdout_loss if holdout_loss is not None else 'n/a'} "
            f"fmt={q['requested_format_compliance_rate']*100:.1f}% "
            f"合律={q['perfect_ge_rate']*100:.1f}% "
            f"谱中={q['tone_hit_rate']*100:.1f}% "
            f"出韵={q['out_of_rhyme_rate']*100:.1f}% "
            f"矛盾={q['coherence_conflict_rate']*100:.1f}%"
        )
        all_runs.append(run)
        all_samples.extend(samples)
        all_failures.extend(failures)
        all_best = [r for r in all_samples if r.get("is_selected")]
        write_all_outputs(args, all_runs, all_samples, all_failures, all_best[:200])
        print(f"  [partial] wrote {args.out}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_best = [r for r in all_samples if r.get("is_selected")]
    write_all_outputs(args, all_runs, all_samples, all_failures, all_best[:200])
    print(f"\n[ok] report:   {args.out}")
    print(f"[ok] samples:  {args.samples_out}")
    print(f"[ok] best:     {args.best_out}")


if __name__ == "__main__":
    main()
