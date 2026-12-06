"""Fast batched v8 evaluation —— 充分利用 5090。

与 eval_v8_models.py 的**指标定义与报告结构完全一致**（复用 eval_common.quality_summary
与 row_from_ids），区别仅在生成吞吐：
- 原版每次只并行 4 条候选，GPU 利用率低。
- 本版把"一个格式所需的全部 (prompt, 韵部, seed, 候选)"展平成一个大列表，
  按 --gen_batch（默认 256）整批并行生成；所有输入长度相同（5 token），无需 padding。

**关于可复现性（重要，对应历史问题 #6）**：
本脚本与慢版 eval_v8_models.py **不保证逐条 bit-identical**——因为二者把候选切进
batch 的方式不同，全局随机状态推进顺序不同，单条生成结果会有差异。但：
  1) 本脚本自身是**确定性的**：整轮生成前固定一个 --seed（默认 2026），fast-vs-fast 可复现；
  2) 指标口径与慢版完全相同（共用 eval_common），统计量（押韵率/命中率/合规率等）
     在 100 首/格式的样本量下与慢版**统计一致**，但不应期望 4 位小数逐位相同。
出正式报告时，请以慢版 eval_v8_models.py 为准（V8_NOTES 已如此约定）；本脚本用于
快速迭代/大规模采样。
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import TrainConfig, device_info
from eval_common import quality_summary
from eval_v7_models import estimate_loss_on_path, split_name_from_ckpt, val_path_for_fold
import eval_v8_models as ev8
from eval_v8_models import (
    DEFAULT_FORMATS,
    DEFAULT_PROMPTS,
    DEFAULT_RHYMES,
    DEFAULT_SEEDS,
    _input_ids,
    load_model,
    row_from_ids,
    write_all_outputs,
    load_resume_state,
)
from prosody import ProsodyTable
from rhyme_eval import ProsodyLoader, RhymeDetector
from tokenizer import EOS_TOKEN, CharTokenizer


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default="checkpoints/v8")
    ap.add_argument("--ckpt", action="append", default=None)
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v8.json")
    ap.add_argument("--prosody", default="data/v8/prosody_table.json")
    ap.add_argument("--data_dir", default="data/v8")
    ap.add_argument("--out", default="outputs/v8_full100_report.json")
    ap.add_argument("--samples_out", default="outputs/v8_full100_samples.jsonl")
    ap.add_argument("--failures_out", default="outputs/v8_full100_failures.jsonl")
    ap.add_argument("--best_out", default="outputs/v8_full100_best_samples.txt")
    ap.add_argument("--per_format", type=int, default=100)
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--gen_batch", type=int, default=256, help="sequences generated in parallel")
    ap.add_argument("--seed", type=int, default=2026, help="确定性生成种子（fast 版自身可复现）")
    ap.add_argument("--eval_iters", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--max_new", type=int, default=140)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--top_p", type=float, default=None)
    ap.add_argument("--rep_penalty", type=float, default=1.15)
    ap.add_argument("--compile", dest="use_compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--batch_candidates", dest="batch_candidates", action=argparse.BooleanOptionalAction, default=True)
    return ap.parse_args()
def find_ckpts(args) -> list[str]:
    if args.ckpt:
        paths = args.ckpt
    else:
        paths = sorted(glob.glob(os.path.join(args.ckpt_dir, "*.pt")))
    return [p for p in paths if os.path.basename(p) != "tokenizer_v8.pt"]


@torch.no_grad()
def generate_all(model, tokenizer, device, jobs: list[dict], args) -> list[torch.Tensor]:
    """整批生成所有 job（每个 job 输入长度相同），返回每条的完整 token 序列。

    jobs[i] = {prompt, fmt, rhyme, seed}

    可复现性（#6）：整轮生成前**只固定一次全局 seed**（args.seed），之后顺序成批
    采样。这让 fast 版自身确定性、可复现；但与慢版的逐条结果不要求一致（见模块 docstring）。
    """
    eos_id = tokenizer.eos_id if EOS_TOKEN in tokenizer.stoi else None
    results: list[torch.Tensor] = [None] * len(jobs)
    gb = args.gen_batch
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    for start in range(0, len(jobs), gb):
        chunk = jobs[start:start + gb]
        rows = [_input_ids(tokenizer, j["fmt"], j["rhyme"], j["prompt"]) for j in chunk]
        x = torch.tensor(rows, dtype=torch.long, device=device)
        out = model.generate(
            x,
            max_new_tokens=args.max_new,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.rep_penalty,
            eos_id=eos_id,
            min_new_tokens=12,
        )
        for i in range(len(chunk)):
            results[start + i] = out[i].detach().to("cpu")
    return results


def evaluate_generation_fast(model, tokenizer, prosody, device, args):
    """构造所有 job、整批生成、再做拒绝采样与汇总。"""
    # 1) 构造与 eval_v8_models 完全一致的 (prompt, rhyme, seed_base) 序列
    jobs: list[dict] = []
    meta: list[dict] = []  # 与 jobs 对齐，记录 fmt / group / rank
    for fmt in DEFAULT_FORMATS:
        for slot in range(args.per_format):
            prompt = DEFAULT_PROMPTS[slot % len(DEFAULT_PROMPTS)]
            rhyme = DEFAULT_RHYMES[slot % len(DEFAULT_RHYMES)]
            seed_base = DEFAULT_SEEDS[slot % len(DEFAULT_SEEDS)] + slot * 1000
            for rank in range(args.candidates):
                jobs.append({"prompt": prompt, "fmt": fmt, "rhyme": rhyme, "seed": seed_base + rank})
                meta.append({"fmt": fmt, "slot": slot, "rank": rank, "rhyme": rhyme,
                             "prompt": prompt, "seed": seed_base + rank})

    raw_outs = generate_all(model, tokenizer, device, jobs, args)

    # 2) 转成评分行
    rows = [
        row_from_ids(raw_outs[i], tokenizer, prosody, meta[i]["prompt"], meta[i]["fmt"],
                     meta[i]["rhyme"], meta[i]["seed"], args)
        for i in range(len(jobs))
    ]

    # 3) 按 (fmt, slot) 分组，组内 candidates 拒绝采样取最优
    from collections import defaultdict
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for i, r in enumerate(rows):
        grouped[(meta[i]["fmt"], meta[i]["slot"])].append((meta[i]["rank"], r))

    selected: list[dict] = []
    all_candidates: list[dict] = []
    failures: list[dict] = []
    for fmt in DEFAULT_FORMATS:
        fmt_samples = []
        for slot in range(args.per_format):
            cands = [r for _, r in sorted(grouped[(fmt, slot)], key=lambda t: t[0])]
            cands_sorted = sorted(cands, key=lambda r: r["score"], reverse=True)
            for rank, cand in enumerate(cands_sorted):
                c = dict(cand)
                c["candidate_rank"] = rank
                c["is_selected"] = rank == 0
                c["is_failure"] = not (c["requested_compliant"] and c["rhyme_cond_hit"])
                all_candidates.append(c)
                if c["is_failure"]:
                    failures.append(c)
            best = dict(cands_sorted[0])
            best["candidate_rank"] = 0
            best["is_selected"] = True
            best["is_failure"] = not (best["requested_compliant"] and best["rhyme_cond_hit"])
            fmt_samples.append(best)
        selected.extend(fmt_samples)
    summary = quality_summary(
        selected, DEFAULT_FORMATS,
        per_format=args.per_format, candidate_per_prompt=args.candidates,
        with_rhyme_cond=True,
    )
    return summary, all_candidates, failures


def main() -> None:
    args = parse_args()
    tcfg = TrainConfig()
    device = tcfg.device
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = CharTokenizer.load(args.tokenizer)
    prosody = ProsodyTable.load(args.prosody)
    args._rhyme_detector = RhymeDetector(ProsodyLoader(prosody))
    ckpt_paths = find_ckpts(args)
    if not ckpt_paths:
        raise RuntimeError(f"No checkpoints found in {args.ckpt_dir}")

    print(f"Device: {device_info(device)}")
    print(f"Tokenizer: {args.tokenizer} (vocab={tokenizer.vocab_size})")
    print(f"Prosody: {args.prosody} ({len(prosody.table):,} chars)")
    print(f"Checkpoints: {len(ckpt_paths)} | gen_batch={args.gen_batch}")

    all_runs, all_samples, all_failures, completed_names = load_resume_state(args)

    holdout_path = os.path.join(args.data_dir, "holdout.txt")
    for ckpt_path in ckpt_paths:
        name = os.path.splitext(os.path.basename(ckpt_path))[0]
        if name in completed_names:
            print(f"[skip] {ckpt_path}")
            continue

        print(f"\n[eval] {ckpt_path}")
        import time
        t0 = time.time()
        model, mcfg, ckpt = load_model(ckpt_path, tokenizer, device, use_compile=args.use_compile)
        variant, fold = split_name_from_ckpt(ckpt_path, ckpt)
        batch_size = args.batch_size or min(256, max(16, 49152 // max(1, mcfg.block_size)))

        vpath = val_path_for_fold(args.data_dir, fold)
        val_loss = estimate_loss_on_path(model, mcfg, tokenizer, vpath, device, args.eval_iters, batch_size)
        holdout_loss = estimate_loss_on_path(model, mcfg, tokenizer, holdout_path, device, args.eval_iters, batch_size)

        q_summary, samples, failures = evaluate_generation_fast(model, tokenizer, prosody, device, args)
        q_summary["candidate_per_prompt"] = args.candidates
        for r in samples + failures:
            r["model_name"] = name
            r["variant"] = variant
            r["fold"] = fold

        run = {
            "model_name": name, "ckpt": ckpt_path, "variant": variant, "fold": fold,
            "step": ckpt.get("step"), "ckpt_val_loss": ckpt.get("val_loss"),
            "val_loss": val_loss,
            "val_ppl": math.exp(min(20, val_loss)) if val_loss is not None else None,
            "holdout_loss": holdout_loss,
            "holdout_ppl": math.exp(min(20, holdout_loss)) if holdout_loss is not None else None,
            "n_params": sum(p.numel() for p in (model._orig_mod if hasattr(model, "_orig_mod") else model).parameters()),
            "model_config": ckpt.get("model_config"),
            "quality_summary": q_summary,
        }
        dt = time.time() - t0
        print(
            f"  ({dt:.1f}s) val={val_loss if val_loss is not None else 'n/a'} "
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
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_all_outputs(args, all_runs, all_samples, all_failures)
    print(f"\n[ok] report:   {args.out}")
    print(f"[ok] samples:  {args.samples_out}")
    print(f"[ok] best:     {args.best_out}")


if __name__ == "__main__":
    main()
