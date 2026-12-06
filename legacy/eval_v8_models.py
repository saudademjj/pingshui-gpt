"""Unified v8 model evaluation: format + rhyme-conditioned generation.

v8 在 v7 评测基础上新增"韵律"维度：
- rhyme_cond_hit: 请求韵部 R 时，生成诗的主韵部是否确实为 R（韵律条件命中率）。
- rhyme_consistency: 偶数句末字落在同一主韵部的平均比例。
- ping_ze_ratio: 句末平/仄分布（来自韵律表）。

复用 v7 的格式合规 / 重复率 / EOS 等指标，保证可对比。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from typing import Any

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, device_info
from eval_quality import check_rhyme, repetition_rate
from eval_common import quality_summary
from eval_v7_models import (
    estimate_loss_on_path,
    illegal_char_rate,
    eos_ended,
    split_name_from_ckpt,
    val_path_for_fold,
    mean_std,
)
from format_poem import FORMAT_SPEC, _split_sentences, split_phrases, trim_to_format, validate_format
from model import MiniGPT
from prosody import RHYME_GROUP_NAMES, ProsodyTable
from rhyme_eval import ProsodyLoader, RhymeDetector
from tokenizer import BOS_TOKEN, EOS_TOKEN, FMT_TOKEN_MAP, RHYME_TOKEN_MAP, CharTokenizer
from train import load_text


DEFAULT_PROMPTS = [
    "春风", "明月", "山中", "白日", "孤舟", "秋夜", "江南", "千里",
    "落花", "寒山", "青云", "故乡", "长河", "烟雨", "松风", "碧水",
    "归雁", "远树", "清泉", "晚钟",
]
DEFAULT_FORMATS = ["5jj", "7jj", "5lv", "7lv"]
# 评测请求的韵部（覆盖常见的几类）
DEFAULT_RHYMES = [8, 9, 11, 12, 7, 10]
DEFAULT_SEEDS = [2026, 2027, 2028, 2029, 2030]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default="checkpoints/v8")
    ap.add_argument("--ckpt", action="append", default=None, help="specific checkpoint path; may be repeated")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v8.json")
    ap.add_argument("--prosody", default="data/v8/prosody_table.json")
    ap.add_argument("--data_dir", default="data/v8")
    ap.add_argument("--out", default="outputs/v8_cv_report.json")
    ap.add_argument("--samples_out", default="outputs/v8_samples.jsonl")
    ap.add_argument("--failures_out", default="outputs/v8_failures.jsonl")
    ap.add_argument("--best_out", default="outputs/v8_best_samples.txt")
    ap.add_argument("--per_format", type=int, default=100, help="accepted samples per requested format")
    ap.add_argument("--candidates", type=int, default=4, help="candidates per prompt before rejection ranking")
    ap.add_argument("--eval_iters", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--max_new", type=int, default=140)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--top_p", type=float, default=None)
    ap.add_argument("--rep_penalty", type=float, default=1.15)
    ap.add_argument("--compile", dest="use_compile", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--resume", action="store_true", help="reuse completed runs already present in --out")
    ap.add_argument("--batch_candidates", dest="batch_candidates", action=argparse.BooleanOptionalAction, default=True)
    return ap.parse_args()


def find_ckpts(args) -> list[str]:
    if args.ckpt:
        paths = args.ckpt
    else:
        paths = sorted(glob.glob(os.path.join(args.ckpt_dir, "*.pt")))
    return [p for p in paths if os.path.basename(p) != "tokenizer_v8.pt"]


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


def ping_ze_of_ends(prosody: ProsodyTable, phrases: list[str]) -> dict[str, int]:
    """统计偶数句末字的平/仄分布。"""
    counts = {"平": 0, "仄": 0, "未知": 0}
    for i, p in enumerate(phrases):
        if (i + 1) % 2 == 0:
            ch = ProsodyTable._last_hanzi(p)
            level = prosody.level_of(ch) if ch else None
            counts[level if level else "未知"] += 1
    return counts
def row_from_ids(raw_ids: torch.Tensor, tokenizer: CharTokenizer, prosody: ProsodyTable,
                 prompt: str, fmt: str, rhyme_req: int, seed: int, args) -> dict[str, Any]:
    text = tokenizer.decode(raw_ids.tolist())
    trimmed = trim_to_format(text, fmt)
    sentences = _split_sentences(trimmed)
    phrases = split_phrases(trimmed)
    rep = repetition_rate(trimmed)
    compliant = validate_format(trimmed, fmt)
    # #1：未截断口径
    raw_phrases = split_phrases(text)
    target_phrases = FORMAT_SPEC[fmt][1]
    exact_compliant = compliant and (len(raw_phrases) == target_phrases)
    over_generated = len(raw_phrases) > target_phrases
    # #2：押韵率改用 RhymeDetector（中华新韵十四韵，按短句取偶句末字）
    detector = getattr(args, "_rhyme_detector", None)
    if detector is not None:
        rres = detector.detect(trimmed, fmt)
        rhymed = bool(rres.rhymed)
        rhyme_decidable = bool(rres.decidable)
        rhyme_diag = rres.to_diag()
    else:
        rhymed = check_rhyme(sentences)
        rhyme_decidable = False
        rhyme_diag = None
    illegal = illegal_char_rate(trimmed)
    ended = eos_ended(raw_ids, tokenizer.eos_id if EOS_TOKEN in tokenizer.stoi else None)

    # 韵律维度（v8 核心）
    main_rhyme = prosody.poem_rhyme_group(phrases)
    rhyme_consistency = prosody.rhyme_consistency(phrases)
    rhyme_cond_hit = (rhyme_req > 0 and main_rhyme == rhyme_req)
    # #4：命中是否"可判定"——韵脚不足时（如绝句仅 2 个偶句末字且不可投票）标注，
    # 便于报告区分高置信与低置信的命中率。
    rhyme_cond_decidable = main_rhyme > 0
    pz = ping_ze_of_ends(prosody, phrases)

    score = (
        (100.0 if compliant else 0.0)
        + (10.0 if exact_compliant else 0.0)   # #1：奖励原文即规整
        + (20.0 if rhymed else 0.0)
        + (30.0 if rhyme_cond_hit else 0.0)
        + rhyme_consistency * 20.0
        + (5.0 if ended else 0.0)
        - rep * 20.0
        - illegal * 50.0
        - abs(len(phrases) - target_phrases)
    )
    return {
        "prompt": prompt,
        "fmt_requested": fmt,
        "rhyme_requested": rhyme_req,
        "rhyme_main": main_rhyme,
        "rhyme_cond_hit": rhyme_cond_hit,
        "rhyme_cond_decidable": rhyme_cond_decidable,
        "rhyme_consistency": round(rhyme_consistency, 6),
        "ping_ze": pz,
        "seed": seed,
        "text": trimmed,
        "raw_text": text,
        "n_sentences": len(sentences),
        "n_phrases": len(phrases),
        "raw_n_phrases": len(raw_phrases),
        "requested_compliant": compliant,
        "exact_compliant": exact_compliant,
        "over_generated": over_generated,
        "rhymed": rhymed,
        "rhyme_decidable": rhyme_decidable,
        "rhyme_diag": rhyme_diag,
        "rep_rate": round(rep, 6),
        "illegal_char_rate": round(illegal, 6),
        "eos_ended": ended,
        "score": round(score, 6),
    }


def _input_ids(tokenizer: CharTokenizer, fmt: str, rhyme_req: int, prompt: str) -> list[int]:
    ids = [tokenizer.bos_id]
    fmt_tok = FMT_TOKEN_MAP.get(fmt)
    if fmt_tok and fmt_tok in tokenizer.stoi:
        ids.append(tokenizer.stoi[fmt_tok])
    rtok = RHYME_TOKEN_MAP.get(rhyme_req)
    if rtok and rtok in tokenizer.stoi:
        ids.append(tokenizer.stoi[rtok])
    ids += tokenizer.encode(prompt)
    return ids
def sample_batch(model, tokenizer, prosody, device: str, prompt: str, fmt: str,
                 rhyme_req: int, base_seed: int, args) -> list[dict[str, Any]]:
    torch.manual_seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)
    ids = torch.tensor([_input_ids(tokenizer, fmt, rhyme_req, prompt)] * args.candidates,
                       dtype=torch.long, device=device)
    out = model.generate(
        ids,
        max_new_tokens=args.max_new,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.rep_penalty,
        eos_id=tokenizer.eos_id if EOS_TOKEN in tokenizer.stoi else None,
        min_new_tokens=12,
    )
    return [
        row_from_ids(out[i], tokenizer, prosody, prompt, fmt, rhyme_req, base_seed + i, args)
        for i in range(args.candidates)
    ]


def sample_once(model, tokenizer, prosody, device: str, prompt: str, fmt: str,
                rhyme_req: int, seed: int, args) -> dict[str, Any]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    ids = torch.tensor([_input_ids(tokenizer, fmt, rhyme_req, prompt)], dtype=torch.long, device=device)
    out = model.generate(
        ids,
        max_new_tokens=args.max_new,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.rep_penalty,
        eos_id=tokenizer.eos_id if EOS_TOKEN in tokenizer.stoi else None,
        min_new_tokens=12,
    )
    return row_from_ids(out[0], tokenizer, prosody, prompt, fmt, rhyme_req, seed, args)


def rejection_sample(model, tokenizer, prosody, device: str, prompt: str, fmt: str,
                     rhyme_req: int, base_seed: int, args) -> tuple[dict, list[dict]]:
    if args.batch_candidates and args.candidates > 1:
        candidates = sample_batch(model, tokenizer, prosody, device, prompt, fmt, rhyme_req, base_seed, args)
    else:
        candidates = [
            sample_once(model, tokenizer, prosody, device, prompt, fmt, rhyme_req, base_seed + i, args)
            for i in range(args.candidates)
        ]
    candidates.sort(key=lambda r: r["score"], reverse=True)
    return candidates[0], candidates
@torch.no_grad()
def evaluate_generation(model, tokenizer, prosody, device: str, args):
    selected: list[dict] = []
    all_candidates: list[dict] = []
    failures: list[dict] = []
    best_by_format: list[dict] = []

    for fmt in DEFAULT_FORMATS:
        fmt_samples: list[dict] = []
        i = 0
        while len(fmt_samples) < args.per_format:
            prompt = DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)]
            rhyme_req = DEFAULT_RHYMES[i % len(DEFAULT_RHYMES)]
            seed_base = DEFAULT_SEEDS[i % len(DEFAULT_SEEDS)] + i * 1000
            best, candidates = rejection_sample(
                model, tokenizer, prosody, device, prompt, fmt, rhyme_req, seed_base, args)
            for rank, cand in enumerate(candidates):
                cand = dict(cand)
                cand["model_name"] = None
                cand["variant"] = None
                cand["fold"] = None
                cand["candidate_rank"] = rank
                cand["is_selected"] = rank == 0
                cand["is_failure"] = not (cand["requested_compliant"] and cand["rhyme_cond_hit"])
                all_candidates.append(cand)
                if cand["is_failure"]:
                    failures.append(cand)
            best_row = dict(best)
            best_row["candidate_rank"] = 0
            best_row["is_selected"] = True
            best_row["is_failure"] = not (best_row["requested_compliant"] and best_row["rhyme_cond_hit"])
            fmt_samples.append(best_row)
            i += 1
        fmt_samples.sort(key=lambda r: r["score"], reverse=True)
        best_by_format.extend(fmt_samples[:5])
        selected.extend(fmt_samples)

    summary = quality_summary(
        selected, DEFAULT_FORMATS,
        per_format=args.per_format, candidate_per_prompt=args.candidates,
        with_rhyme_cond=True,
    )
    return summary, all_candidates, failures, best_by_format
def summarize_by_variant(runs: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        grouped[run["variant"]].append(run)

    def summarize_rows(rows: list[dict]) -> dict:
        if not rows:
            return {"n_runs": 0}
        return {
            "n_runs": len(rows),
            "val_loss": mean_std([r.get("val_loss") for r in rows]),
            "holdout_loss": mean_std([r.get("holdout_loss") for r in rows]),
            "requested_format_compliance_rate": mean_std([
                r["quality_summary"]["requested_format_compliance_rate"] for r in rows
            ]),
            "rhyme_rate": mean_std([r["quality_summary"]["rhyme_rate"] for r in rows]),
            "rhyme_cond_hit_rate": mean_std([r["quality_summary"]["rhyme_cond_hit_rate"] for r in rows]),
            "avg_rhyme_consistency": mean_std([r["quality_summary"]["avg_rhyme_consistency"] for r in rows]),
            "avg_rep_rate": mean_std([r["quality_summary"]["avg_rep_rate"] for r in rows]),
            "eos_end_rate": mean_std([r["quality_summary"]["eos_end_rate"] for r in rows]),
            "illegal_char_rate": mean_std([r["quality_summary"]["illegal_char_rate"] for r in rows]),
        }

    out: dict[str, dict] = {}
    for variant, rows in grouped.items():
        cv_rows = [r for r in rows if str(r.get("fold", "")).isdigit()]
        final_rows = [r for r in rows if str(r.get("fold", "")) == "final"]
        summary = summarize_rows(rows)
        summary["cv_only"] = summarize_rows(cv_rows)
        summary["final_only"] = summarize_rows(final_rows)
        out[variant] = summary
    return out


def write_jsonl(path: str, rows: list[dict]) -> None:
    """原子写 JSONL（#8）。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: str) -> list[dict]:
    if not path or not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def best_rows_from_samples(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("is_selected"):
            grouped[(str(row.get("model_name")), str(row.get("fmt_requested")))].append(row)
    best: list[dict] = []
    for group_rows in grouped.values():
        group_rows.sort(key=lambda r: r["score"], reverse=True)
        best.extend(group_rows[:5])
    best.sort(key=lambda r: (str(r["model_name"]), str(r["fmt_requested"]), -r["score"]))
    return best


def write_best_text(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines: list[str] = []
    for r in rows:
        rname = RHYME_GROUP_NAMES.get(r.get("rhyme_requested", 0), "?")
        lines.append(
            f"[{r['model_name']} | {r['fmt_requested']} | 韵{r['rhyme_requested']}({rname}) | "
            f"prompt={r['prompt']} | score={r['score']:.2f} | "
            f"hit={r['rhyme_cond_hit']} | rhyme={r['rhymed']}]\n{r['text']}\n"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
def write_all_outputs(args, runs: list[dict], samples: list[dict], failures: list[dict]) -> None:
    report = {
        "settings": {
            "ckpt_dir": args.ckpt_dir,
            "tokenizer": args.tokenizer,
            "prosody": args.prosody,
            "data_dir": args.data_dir,
            "per_format": args.per_format,
            "candidates": args.candidates,
            "batch_candidates": args.batch_candidates,
            "prompts": DEFAULT_PROMPTS,
            "formats": DEFAULT_FORMATS,
            "rhymes": DEFAULT_RHYMES,
            "seeds": DEFAULT_SEEDS,
        },
        "runs": runs,
        "by_variant": summarize_by_variant(runs),
    }
    # #8：先写明细 JSONL，再原子写 report JSON。
    write_jsonl(args.samples_out, samples)
    write_jsonl(args.failures_out, failures)
    write_best_text(args.best_out, best_rows_from_samples(samples))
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
    completed_runs = []
    completed_names = set()
    for run in report.get("runs", []):
        q = run.get("quality_summary", {})
        if q.get("per_format") == args.per_format and q.get("candidate_per_prompt") == args.candidates:
            completed_runs.append(run)
            completed_names.add(run["model_name"])
    samples = [r for r in read_jsonl(args.samples_out) if r.get("model_name") in completed_names]
    failures = [r for r in read_jsonl(args.failures_out) if r.get("model_name") in completed_names]
    # #8：一致性校验——report 标记完成但明细缺失的 run 踢回重算。
    names_with_samples = {r.get("model_name") for r in samples}
    stale = completed_names - names_with_samples
    if stale:
        print(f"[resume] 丢弃 {len(stale)} 个明细缺失的 run（将重算）: {sorted(stale)}")
        completed_names -= stale
        completed_runs = [r for r in completed_runs if r["model_name"] in completed_names]
        samples = [r for r in samples if r.get("model_name") in completed_names]
        failures = [r for r in failures if r.get("model_name") in completed_names]
    if completed_names:
        print(f"[resume] reusing {len(completed_names)} completed runs from {args.out}")
    return completed_runs, samples, failures, completed_names
def main() -> None:
    args = parse_args()
    tcfg = TrainConfig()
    device = tcfg.device
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    tokenizer = CharTokenizer.load(args.tokenizer)
    prosody = ProsodyTable.load(args.prosody)
    # #2：押韵率检测器（与韵律命中率共用同一张中华新韵表）。
    args._rhyme_detector = RhymeDetector(ProsodyLoader(prosody))
    ckpt_paths = find_ckpts(args)
    if not ckpt_paths:
        raise RuntimeError(f"No checkpoints found in {args.ckpt_dir}")

    print(f"Device: {device_info(device)}")
    print(f"Tokenizer: {args.tokenizer} (vocab={tokenizer.vocab_size})")
    print(f"Prosody: {args.prosody} ({len(prosody.table):,} chars)")
    print(f"Checkpoints: {len(ckpt_paths)}")

    all_runs, all_samples, all_failures, completed_names = load_resume_state(args)

    holdout_path = os.path.join(args.data_dir, "holdout.txt")
    for ckpt_path in ckpt_paths:
        name = os.path.splitext(os.path.basename(ckpt_path))[0]
        if name in completed_names:
            print(f"\n[skip] {ckpt_path}")
            continue

        print(f"\n[eval] {ckpt_path}")
        model, mcfg, ckpt = load_model(ckpt_path, tokenizer, device, use_compile=args.use_compile)
        variant, fold = split_name_from_ckpt(ckpt_path, ckpt)
        batch_size = args.batch_size or min(192, max(16, 24576 // max(1, mcfg.block_size)))

        vpath = val_path_for_fold(args.data_dir, fold)
        val_loss = estimate_loss_on_path(model, mcfg, tokenizer, vpath, device, args.eval_iters, batch_size)
        holdout_loss = estimate_loss_on_path(model, mcfg, tokenizer, holdout_path, device, args.eval_iters, batch_size)

        q_summary, samples, failures, best_rows = evaluate_generation(model, tokenizer, prosody, device, args)
        for r in samples:
            r["model_name"] = name
            r["variant"] = variant
            r["fold"] = fold
        for r in failures:
            r["model_name"] = name
            r["variant"] = variant
            r["fold"] = fold

        run = {
            "model_name": name,
            "ckpt": ckpt_path,
            "variant": variant,
            "fold": fold,
            "step": ckpt.get("step"),
            "ckpt_val_loss": ckpt.get("val_loss"),
            "val_loss": val_loss,
            "val_ppl": math.exp(min(20, val_loss)) if val_loss is not None else None,
            "holdout_loss": holdout_loss,
            "holdout_ppl": math.exp(min(20, holdout_loss)) if holdout_loss is not None else None,
            "n_params": sum(p.numel() for p in (model._orig_mod if hasattr(model, "_orig_mod") else model).parameters()),
            "model_config": ckpt.get("model_config"),
            "quality_summary": q_summary,
        }
        print(
            f"  val={val_loss if val_loss is not None else 'n/a'} "
            f"holdout={holdout_loss if holdout_loss is not None else 'n/a'} "
            f"fmt={q_summary['requested_format_compliance_rate']*100:.1f}% "
            f"rhyme={q_summary['rhyme_rate']*100:.1f}% "
            f"rhyme_hit={q_summary['rhyme_cond_hit_rate']*100:.1f}% "
            f"consist={q_summary['avg_rhyme_consistency']*100:.1f}%"
        )
        all_runs.append(run)
        all_samples.extend(samples)
        all_failures.extend(failures)
        write_all_outputs(args, all_runs, all_samples, all_failures)
        print(f"  [partial] wrote {args.out}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_all_outputs(args, all_runs, all_samples, all_failures)
    print(f"\n[ok] report:   {args.out}")
    print(f"[ok] samples:  {args.samples_out}")
    print(f"[ok] failures: {args.failures_out}")
    print(f"[ok] best:     {args.best_out}")


if __name__ == "__main__":
    main()
