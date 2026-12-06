"""Unified v7 model evaluation and cross-validation report.

This script compares checkpoints under checkpoints/v7/ with the same prompt,
format, seed, and sampling settings. It reports loss/PPL on the relevant fold
validation split plus holdout, and generation quality metrics including format
hit rate, rhyme, repetition, EOS ending, and illegal-character rate.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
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
from rhyme_eval import ProsodyLoader, RhymeDetector
from format_poem import FORMAT_SPEC, _split_sentences, split_phrases, trim_to_format, validate_format
from model import MiniGPT
from tokenizer import BOS_TOKEN, EOS_TOKEN, FMT_TOKEN_MAP, CharTokenizer
from train import get_batch, load_text


# 默认韵律表（中华新韵十四韵）。供 v7 押韵率改用 RhymeDetector（#2）。
DEFAULT_PROSODY_PATH = os.path.join(os.path.dirname(_HERE), "data", "v8", "prosody_table.json")


DEFAULT_PROMPTS = [
    "春风", "明月", "山中", "白日", "孤舟", "秋夜", "江南", "千里",
    "落花", "寒山", "青云", "故乡", "长河", "烟雨", "松风", "碧水",
    "归雁", "远树", "清泉", "晚钟",
]
DEFAULT_FORMATS = ["5jj", "7jj", "5lv", "7lv"]
DEFAULT_SEEDS = [2026, 2027, 2028, 2029, 2030]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default="checkpoints/v7")
    ap.add_argument("--ckpt", action="append", default=None, help="specific checkpoint path; may be repeated")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v7.json")
    ap.add_argument("--data_dir", default="data/v7")
    ap.add_argument("--prosody", default=DEFAULT_PROSODY_PATH,
                    help="韵律表 JSON（中华新韵十四韵）；用于押韵率检测，缺失则回退旧粗口径")
    ap.add_argument("--out", default="outputs/v7_cv_report.json")
    ap.add_argument("--samples_out", default="outputs/v7_samples.jsonl")
    ap.add_argument("--failures_out", default="outputs/v7_failures.jsonl")
    ap.add_argument("--best_out", default="outputs/v7_best_samples.txt")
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
    return [p for p in paths if os.path.basename(p) != "tokenizer_v7.pt"]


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


@torch.no_grad()
def estimate_loss_on_path(model, mcfg: ModelConfig, tokenizer: CharTokenizer, path: str,
                          device: str, eval_iters: int, batch_size: int,
                          seed: int = 1234) -> float | None:
    """在给定语料上估计平均交叉熵损失。

    修复（#3 可复现性）：旧实现用 torch.randint 随机取窗口且**不固定 seed**，
    导致同一 checkpoint 多次评测的 loss 抖动可达 ~0.03，足以淹没候选间
    0.01 量级的差异。这里在采样前固定一个**与 checkpoint 无关的确定性 seed**，
    使任意一次评测可复现、候选之间公平可比（同样的窗口集合）。
    评测结束后恢复全局 RNG 状态，避免影响后续生成采样。
    """
    if not path or not os.path.exists(path):
        return None
    data = torch.tensor(tokenizer.encode(load_text(path)), dtype=torch.long)
    if len(data) <= mcfg.block_size + 1:
        return None
    model.eval()
    rng_state = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(data, mcfg.block_size, batch_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        return float(losses.mean())
    finally:
        torch.set_rng_state(rng_state)


# 合法标点白名单（#9）：除常见中英标点外，纳入古诗常见的全角引号、书名号、
# 破折号、省略号与括号等，避免把正常排版字符误判为"非法字符"。
_OK_PUNCT = set(
    "，。！？；、：,.!?;:　 "          # 逗号/句号/叹问/顿号/冒号 + 全角/半角空格
    "“”‘’\"'「」『』"               # 各类引号
    "《》〈〉<>"                      # 书名号/尖括号
    "（）()【】[]｛｝{}"              # 括号
    "—–-…·～~"                       # 破折号/连接号/省略号/间隔号/波浪号
    "\n\r\t"
)


def illegal_char_rate(text: str) -> float:
    """非法字符率：既不是 CJK 基本区汉字、也不在合法标点白名单中的字符占比。

    修复（#9）：旧白名单仅含 6 个标点，会把全角引号/书名号/破折号等正常排版
    字符误判为非法。这里扩展白名单。注意：CJK 扩展区生僻字（如 𣸣）仍计为非法，
    因为它们多为 tokenizer 的 □ 占位或训练噪声，理应在质量分中体现。
    """
    if not text:
        return 0.0
    bad = 0
    for ch in text:
        if "一" <= ch <= "鿿" or ch in _OK_PUNCT:
            continue
        bad += 1
    return bad / len(text)


def split_name_from_ckpt(ckpt_path: str, ckpt: dict) -> tuple[str, str]:
    variant = str(ckpt.get("variant") or "unknown")
    fold = str(ckpt.get("fold") or "")
    if variant != "unknown" and fold:
        return variant, fold
    stem = os.path.splitext(os.path.basename(ckpt_path))[0]
    m = re.match(r"(.+)_fold(.+)$", stem)
    if m:
        return m.group(1), m.group(2)
    if stem.endswith("_final"):
        return stem[:-6], "final"
    return stem, ""


def val_path_for_fold(data_dir: str, fold: str) -> str | None:
    if fold and fold.isdigit():
        return os.path.join(data_dir, f"fold{int(fold)}_val.txt")
    return None


def eos_ended(ids: torch.Tensor, eos_id: int | None) -> bool:
    return eos_id is not None and ids.numel() > 0 and int(ids[-1].item()) == eos_id


def row_from_ids(raw_ids: torch.Tensor, tokenizer: CharTokenizer, prompt: str, fmt: str,
                 seed: int, args) -> dict[str, Any]:
    text = tokenizer.decode(raw_ids.tolist())
    trimmed = trim_to_format(text, fmt)
    sentences = _split_sentences(trimmed)
    rep = repetition_rate(trimmed)
    compliant = validate_format(trimmed, fmt)
    # #1 修复：在"未截断原文"上额外判定，区分"模型自发写出规整诗"与
    # "靠截断前 N 句凑合规"。exact_compliant 要求原文短句数恰等于目标。
    raw_phrases = split_phrases(text)
    target_phrases = FORMAT_SPEC[fmt][1]
    exact_compliant = compliant and (len(raw_phrases) == target_phrases)
    over_generated = len(raw_phrases) > target_phrases
    # #2 修复：押韵率改用 RhymeDetector（中华新韵十四韵，按短句取偶句末字）。
    detector = getattr(args, "_rhyme_detector", None)
    if detector is not None:
        rres = detector.detect(trimmed, fmt)
        rhymed = bool(rres.rhymed)
        rhyme_decidable = bool(rres.decidable)
        rhyme_diag = rres.to_diag()
    else:
        rhymed = check_rhyme(sentences)   # 仅在缺韵律表时回退到旧粗口径
        rhyme_decidable = False
        rhyme_diag = None
    illegal = illegal_char_rate(trimmed)
    ended = eos_ended(raw_ids, tokenizer.eos_id if EOS_TOKEN in tokenizer.stoi else None)
    score = (
        (100.0 if compliant else 0.0)
        + (10.0 if exact_compliant else 0.0)      # 奖励"原文即规整"，抑制过度生成
        + (20.0 if rhymed else 0.0)
        + (5.0 if ended else 0.0)
        - rep * 20.0
        - illegal * 50.0
        - abs(len(split_phrases(trimmed)) - target_phrases)
    )
    return {
        "prompt": prompt,
        "fmt_requested": fmt,
        "seed": seed,
        "text": trimmed,
        "raw_text": text,
        "n_sentences": len(sentences),
        "n_phrases": len(split_phrases(trimmed)),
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


def sample_once(model, tokenizer: CharTokenizer, device: str, prompt: str, fmt: str,
                seed: int, args) -> dict[str, Any]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    input_ids = [tokenizer.bos_id]
    fmt_tok = FMT_TOKEN_MAP.get(fmt)
    if fmt_tok and fmt_tok in tokenizer.stoi:
        input_ids.append(tokenizer.stoi[fmt_tok])
    input_ids += tokenizer.encode(prompt)
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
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
    return row_from_ids(out[0], tokenizer, prompt, fmt, seed, args)


def sample_batch(model, tokenizer: CharTokenizer, device: str, prompt: str, fmt: str,
                 base_seed: int, args) -> list[dict[str, Any]]:
    torch.manual_seed(base_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(base_seed)
    input_ids = [tokenizer.bos_id]
    fmt_tok = FMT_TOKEN_MAP.get(fmt)
    if fmt_tok and fmt_tok in tokenizer.stoi:
        input_ids.append(tokenizer.stoi[fmt_tok])
    input_ids += tokenizer.encode(prompt)
    ids = torch.tensor([input_ids] * args.candidates, dtype=torch.long, device=device)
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
        row_from_ids(out[i], tokenizer, prompt, fmt, base_seed + i, args)
        for i in range(args.candidates)
    ]


def rejection_sample(model, tokenizer, device: str, prompt: str, fmt: str,
                     base_seed: int, args) -> tuple[dict, list[dict]]:
    if args.batch_candidates and args.candidates > 1:
        candidates = sample_batch(model, tokenizer, device, prompt, fmt, base_seed, args)
    else:
        candidates = [
            sample_once(model, tokenizer, device, prompt, fmt, base_seed + i, args)
            for i in range(args.candidates)
        ]
    candidates.sort(key=lambda r: r["score"], reverse=True)
    return candidates[0], candidates


@torch.no_grad()
def evaluate_generation(model, tokenizer: CharTokenizer, device: str, args) -> tuple[dict, list[dict], list[dict], list[dict]]:
    selected: list[dict] = []
    all_candidates: list[dict] = []
    failures: list[dict] = []
    best_by_format: list[dict] = []

    for fmt in DEFAULT_FORMATS:
        fmt_samples: list[dict] = []
        i = 0
        while len(fmt_samples) < args.per_format:
            prompt = DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)]
            seed_base = DEFAULT_SEEDS[i % len(DEFAULT_SEEDS)] + i * 1000
            best, candidates = rejection_sample(model, tokenizer, device, prompt, fmt, seed_base, args)
            for rank, cand in enumerate(candidates):
                cand = dict(cand)
                cand["model_name"] = None
                cand["variant"] = None
                cand["fold"] = None
                cand["candidate_rank"] = rank
                cand["is_selected"] = rank == 0
                cand["is_failure"] = not (cand["requested_compliant"] and cand["rhymed"])
                all_candidates.append(cand)
                if cand["is_failure"]:
                    failures.append(cand)
            best_row = dict(best)
            best_row["candidate_rank"] = 0
            best_row["is_selected"] = True
            best_row["is_failure"] = not (best_row["requested_compliant"] and best_row["rhymed"])
            fmt_samples.append(best_row)
            i += 1
        fmt_samples.sort(key=lambda r: r["score"], reverse=True)
        best_by_format.extend(fmt_samples[:5])
        selected.extend(fmt_samples)

    summary = quality_summary(
        selected, DEFAULT_FORMATS,
        per_format=args.per_format, candidate_per_prompt=args.candidates,
    )
    return summary, all_candidates, failures, best_by_format


def mean_std(values: list[float]) -> dict[str, float | int | None]:
    values = [float(v) for v in values if v is not None]
    if not values:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def summarize_by_variant(runs: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        grouped[run["variant"]].append(run)

    def summarize_rows(rows: list[dict]) -> dict:
        if not rows:
            return {
                "n_runs": 0,
                "val_loss": mean_std([]),
                "holdout_loss": mean_std([]),
                "requested_format_compliance_rate": mean_std([]),
                "rhyme_rate": mean_std([]),
                "avg_rep_rate": mean_std([]),
                "eos_end_rate": mean_std([]),
                "illegal_char_rate": mean_std([]),
            }
        return {
            "n_runs": len(rows),
            "val_loss": mean_std([r.get("val_loss") for r in rows]),
            "holdout_loss": mean_std([r.get("holdout_loss") for r in rows]),
            "requested_format_compliance_rate": mean_std([
                r["quality_summary"]["requested_format_compliance_rate"] for r in rows
            ]),
            "rhyme_rate": mean_std([r["quality_summary"]["rhyme_rate"] for r in rows]),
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
    """原子写 JSONL（#8）：先写临时文件再 os.replace，避免中途崩溃留下
    与 report 不一致的半截文件。"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_best_text(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    lines: list[str] = []
    for r in rows:
        lines.append(
            f"[{r['model_name']} | {r['fmt_requested']} | prompt={r['prompt']} | "
            f"score={r['score']:.2f} | rhyme={r['rhymed']}]\n{r['text']}\n"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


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
    best.sort(key=lambda r: (r["model_name"], r["fmt_requested"], -r["score"]))
    return best


def write_all_outputs(args, runs: list[dict], samples: list[dict], failures: list[dict]) -> None:
    report = {
        "settings": {
            "ckpt_dir": args.ckpt_dir,
            "tokenizer": args.tokenizer,
            "data_dir": args.data_dir,
            "per_format": args.per_format,
            "candidates": args.candidates,
            "batch_candidates": args.batch_candidates,
            "prompts": DEFAULT_PROMPTS,
            "formats": DEFAULT_FORMATS,
            "seeds": DEFAULT_SEEDS,
        },
        "runs": runs,
        "by_variant": summarize_by_variant(runs),
    }

    # #8：先写明细 JSONL，再原子写 report JSON。这样"report 标记某 run 完成"
    # 时其 samples/failures 必已落盘，resume 不会出现"有 run 无明细"的不一致。
    write_jsonl(args.samples_out, samples)
    write_jsonl(args.failures_out, failures)
    write_best_text(args.best_out, best_rows_from_samples(samples))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tmp = f"{args.out}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    os.replace(tmp, args.out)


def load_resume_state(args) -> tuple[list[dict], list[dict], list[dict], set[str]]:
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
    sample_rows = read_jsonl(args.samples_out)
    samples = [r for r in sample_rows if r.get("model_name") in completed_names]
    failures = [
        r for r in read_jsonl(args.failures_out)
        if r.get("model_name") in completed_names
    ]
    # #8：一致性校验——report 标记完成的 run 必须在 samples 里有明细，
    # 否则视为"半截写入"，把该 run 踢回重算，避免汇总与明细对不上。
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
    ckpt_paths = find_ckpts(args)
    if not ckpt_paths:
        raise RuntimeError(f"No checkpoints found in {args.ckpt_dir}")

    # #2：装配押韵检测器（中华新韵十四韵）。缺失则回退旧粗口径并告警。
    args._rhyme_detector = None
    if args.prosody and os.path.isfile(args.prosody):
        try:
            args._rhyme_detector = RhymeDetector(ProsodyLoader.load(args.prosody))
            print(f"Prosody: {args.prosody}")
        except (FileNotFoundError, ValueError) as e:
            print(f"[warn] 韵律表加载失败，押韵率回退旧粗口径: {e}")
    else:
        print(f"[warn] 未找到韵律表 {args.prosody}，押韵率回退旧粗口径")

    print(f"Device: {device_info(device)}")
    print(f"Tokenizer: {args.tokenizer} (vocab={tokenizer.vocab_size})")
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

        q_summary, samples, failures, best_rows = evaluate_generation(model, tokenizer, device, args)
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
            f"rep={q_summary['avg_rep_rate']*100:.1f}%"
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
