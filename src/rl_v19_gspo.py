#!/usr/bin/env python3
"""Pingshui-GPT v19-GSPO: Qwen3 2025 Group Sequence Policy Optimization + Upgraded Classical Verifiers.

Key upgrades over v13–v17 token-level DAPO/GRPO:
  1. Exact Sequence-Level Importance Sampling (Qwen3 2025 GSPO, Zheng et al.):
       log s_i(θ) = (1 / |y_i|) * sum_t (log π_θ(y_{i,t}) - log π_old(y_{i,t}))
       s_i(θ) = exp(log s_i(θ))
     Sequence-level clipping [1 - eps_low, 1 + eps_high] eliminates high-variance token-level clipping
     noise on 100–140 char Song Ci (水调歌头/满江红/念奴娇/永遇乐/沁园春) and stabilizes MoE/mHC updates.
  2. Upgraded Verifiable Classical Rewards:
     - 《词林正韵》14-group + Rush/Oblique Song Ci rhyme verifier (`prosody_cilin_antithesis.py`)
     - 5lv/7lv 颔联/颈联 Couplet Antithesis (对仗) verifier
     - Batch Imagery Novelty bonus (anti-cliche diversity across each rollout group & step)
  3. Adaptive Hard-Cipai & Hard-Format Curriculum:
     - Tracks exponential moving exact-rate per cipai (all 16 CIPAI_SPECS) and per Shi format;
       dynamically concentrates rollouts on lagging hard cipai/formats.
  4. Iterated Self-Play (`--rounds`) + PTX SFT-Anchor (`--ptx-weight`) to keep Holdout PPL ultra-low.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from build_v11_pref_pairs import DEFAULT_TITLES, build_prefix_ids, load_titles
from checkpoint import load_checkpoint, save_safetensors
from coherence_ranker import MultiDimRanker
from config import ModelConfig, pick_device
from data_v10 import load_jsonl
from format_poem import FORMAT_SPEC, validate_format
from model import MiniGPT
from pingshui import PingshuiTable
from prosody_cilin_antithesis import score_ci_cilin_rhyme, score_poem_antithesis
from prosody_inner import CIPAI_SPECS, analyze_inner_prosody, validate_cipai
import prosody_pingshui as psd
from rl_v13_dapo import (
    _phrase_repeat_penalty,
    apply_group_diversity_penalty,
    compute_dr_grpo_advantages,
    sample_ptx_batch,
    sequence_logprobs,
)
from tokenizer import EOS_TOKEN, CharTokenizer


_OVERUSED_CLICHES = {
    "清风", "明月", "万里", "千里", "不知", "何处", "无限", "如今",
    "一片", "春风", "秋风", "人间", "天涯", "相思", "无情", "多少",
}


def _hanzi(s: str) -> str:
    return "".join(c for c in s if "\u4e00" <= c <= "\u9fff")


def _imagery_novelty_bonus(text: str, step_bigram_counts: Counter) -> float:
    """Reward non-cliche, step-novel classical bigrams (bounded in [-0.04, +0.06])."""
    hz = _hanzi(text)
    if len(hz) < 8:
        return 0.0
    bgs = [hz[i:i + 2] for i in range(len(hz) - 1)]
    cliche_hits = sum(1 for bg in bgs if bg in _OVERUSED_CLICHES)
    cliche_ratio = cliche_hits / max(len(bgs), 1)
    # Rare bigrams across the current step's rollouts indicate rich, non-collapsed imagery
    rare_ratio = sum(1 for bg in bgs if step_bigram_counts.get(bg, 0) <= 2) / max(len(bgs), 1)
    return round(max(-0.04, min(0.06, 0.06 * rare_ratio - 0.12 * max(0.0, cliche_ratio - 0.08))), 4)


def score_v19_reward(
    text: str,
    fmt: str,
    title: str,
    ps: PingshuiTable,
    ranker: MultiDimRanker,
    step_bg_counts: Counter,
    tone_pattern: int | None = None,
    cipai: str = "",
) -> dict:
    """Upgraded v19 verifiable reward: Cilin + Antithesis + Strict Inner Prosody + Imagery Novelty."""
    coh = ranker.score_full(text, fmt=("" if fmt == "ci" else fmt), title=title)
    diction = max(0.0, min(1.0, 1.0 - min(coh.ood_bigram_rate * 4.0, 1.0)))
    rep_pen = _phrase_repeat_penalty(text)
    novelty = _imagery_novelty_bonus(text, step_bg_counts)

    if fmt == "ci":
        ci_res = validate_cipai(text, cipai)
        ci_score = float(ci_res["score"])
        exact = 1.0 if ci_res["exact"] else 0.0
        cilin = score_ci_cilin_rhyme(text, cipai, ps)
        cilin_s = float(cilin["cilin_score"])
        dup_r = int(cilin["dup_rhyme_chars"])
        r = (
            0.34 * ci_score
            + 0.30 * exact
            + 0.18 * cilin_s
            + 0.10 * diction
            + 0.08 * coh.diversity
            + novelty
            - rep_pen
            - 0.08 * dup_r
        )
        return {
            "reward": round(max(0.0, min(1.10, r)), 4),
            "exact": bool(ci_res["exact"]),
            "ci_score": ci_score,
            "cilin": cilin_s,
            "strict_ok": bool(ci_res["exact"]),
        }

    fmt_ok = 1.0 if validate_format(text, fmt) else 0.0
    a = psd.analyze_poem({"format": fmt, "text": text}, ps, strict=True)
    strict_ok = 1.0 if (a and a.get("perfect_ge")) else 0.0
    oor = bool(a.get("out_of_rhyme")) if a else True
    dup_rhyme = bool(a.get("dup_rhyme")) if a else False

    inner = analyze_inner_prosody(text, fmt, ps, tone_pattern=tone_pattern)
    inner_score = inner.score if inner is not None else 0.0
    guping = len(inner.guping_lines) if inner is not None else 0
    san_ping = len(inner.san_ping_lines) if inner is not None else 0

    coh_comp = max(
        0.0,
        min(
            1.0,
            coh.qcjh_score
            - (0.45 if coh.semantic_parallel else 0.0)
            - (0.40 if coh.has_conflict else 0.0)
            - (0.25 if coh.abrupt_referent else 0.0),
        ),
    )
    anti = score_poem_antithesis(text, fmt, ps) if fmt in ("5lv", "7lv") else 1.0
    anti_bonus = 0.09 * anti if fmt in ("5lv", "7lv") else 0.0
    perfect_bonus = (
        0.12
        if (
            fmt_ok > 0 and strict_ok > 0 and not oor and not dup_rhyme
            and inner_score >= 0.99 and guping == 0 and san_ping == 0 and not coh.semantic_parallel
        )
        else 0.0
    )
    r = (
        0.20 * fmt_ok
        + 0.32 * strict_ok
        + 0.20 * inner_score
        + 0.12 * coh_comp
        + 0.09 * diction
        + 0.07 * coh.diversity
        + anti_bonus
        + perfect_bonus
        + novelty
        - (0.22 if oor else 0.0)
        - (0.12 if dup_rhyme else 0.0)
        - 0.14 * guping
        - 0.16 * san_ping
        - rep_pen
    )
    return {
        "reward": round(max(0.0, min(1.15, r)), 4),
        "exact": bool(strict_ok > 0 and fmt_ok > 0 and not oor and guping == 0 and san_ping == 0),
        "strict_ok": bool(strict_ok > 0),
        "antithesis": anti,
    }


def _sample_adaptive(keys: list[str], ema_acc: dict[str, float], rng: random.Random, power: float = 1.2) -> str:
    """Bounded adaptive curriculum: boosts lagging formats/cipai up to ~3x without starving solved ones."""
    weights = [max(0.28, min(0.90, 1.05 - ema_acc.get(k, 0.5))) ** power for k in keys]
    return rng.choices(keys, weights=weights, k=1)[0]


def run_gspo_rl(args: argparse.Namespace) -> None:
    device = pick_device()
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)

    tok = CharTokenizer.load(args.tokenizer)
    ps = PingshuiTable.load(args.pingshui)
    ranker = MultiDimRanker(
        synonym_path=args.synonym_fields if os.path.isfile(args.synonym_fields) else "",
        ngram_path=args.diction_ngram if os.path.isfile(args.diction_ngram) else "",
    )
    ck = load_checkpoint(args.ckpt, device=device)
    mcfg = ModelConfig(**ck["model_config"])
    policy = MiniGPT(mcfg).to(device)
    policy.load_state_dict(ck["model_state"])
    policy.eval()
    if getattr(mcfg, "use_mhc", False):
        policy.cfg.grad_checkpoint = True

    # Load PTX SFT-anchor stream (HQ Shi + Song Ci + full corpus -> protects Holdout PPL)
    ptx_stream = None
    if args.ptx_weight > 0 and os.path.isfile(args.hq_jsonl):
        poems = load_jsonl(args.hq_jsonl)
        chunks: list[int] = []
        for p in poems[:40000]:
            chunks.extend(tok.encode(p.wrapped))
        if os.path.isfile(args.train_txt):
            raw_txt = Path(args.train_txt).read_text(encoding="utf-8")[:1_500_000]
            chunks.extend(tok.encode(raw_txt))
        ptx_stream = torch.tensor(chunks, dtype=torch.int32)
        print(f"[gspo] PTX anchor stream: {ptx_stream.numel()/1e6:.2f}M tok (w={args.ptx_weight})", flush=True)

    eos_id = tok.eos_id if EOS_TOKEN in tok.stoi else None
    amp = args.bf16 and device == "cuda"

    total_prompts = max(args.rounds * args.steps_per_round * args.prompts_per_step * 2, len(DEFAULT_TITLES))
    titles, _ = load_titles(args.poems_jsonl, total_prompts, args.seed + 199)
    jinti_fmts = list(FORMAT_SPEC.keys())
    cipai_list = list(CIPAI_SPECS.keys())

    # Adaptive moving accuracy trackers
    fmt_ema: dict[str, float] = {f: 0.75 for f in jinti_fmts}
    cipai_ema: dict[str, float] = {cp: 0.55 for cp in cipai_list}
    # Boost known-hard long cipai initial priority
    for hard_cp in ("满江红", "念奴娇", "永遇乐", "沁园春", "水调歌头", "苏幕遮", "渔家傲"):
        if hard_cp in cipai_ema:
            cipai_ema[hard_cp] = 0.25

    t0 = time.time()
    cursor = 0
    ci_pattern = [
        ((i * int(round(args.ci_ratio * 100))) // 100) != (((i - 1) * int(round(args.ci_ratio * 100))) // 100)
        for i in range(1, 101)
    ]

    for rnd in range(1, args.rounds + 1):
        ref_model = copy.deepcopy(policy).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        round_lr = args.lr * (0.70 ** (rnd - 1))
        optimizer = torch.optim.AdamW(policy.parameters(), lr=round_lr, weight_decay=0.01, fused=(device == "cuda"))
        shi_ex_hist, ci_ex_hist = [], []

        print(
            f"=== v19-GSPO Round {rnd}/{args.rounds} (steps={args.steps_per_round}, P={args.prompts_per_step}, "
            f"G={args.group_size}, mu={args.ppo_epochs}, seq_clip=[{args.clip_low},{args.clip_high}], "
            f"ci_ratio={args.ci_ratio}, lr={round_lr:.2e}) ===",
            flush=True,
        )

        for step in range(1, args.steps_per_round + 1):
            if step <= 15:
                lr_cur = round_lr * (step / 15.0)
            else:
                prog = (step - 15) / max(args.steps_per_round - 15, 1)
                lr_cur = round_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_cur

            is_ci = ci_pattern[(step - 1) % len(ci_pattern)]
            fmt = "ci" if is_ci else _sample_adaptive(jinti_fmts, fmt_ema, rng, power=1.4)
            max_new = 160 if fmt == "ci" else (36 if fmt == "5jj" else (48 if fmt == "7jj" else (64 if fmt == "5lv" else 88)))

            policy.eval()
            len_groups: dict[int, list[dict]] = defaultdict(list)
            for k in range(args.prompts_per_step):
                title = titles[cursor % len(titles)]
                cursor += 1
                tone = None if fmt == "ci" else (((step + k) % 4) + 1)
                cipai = _sample_adaptive(cipai_list, cipai_ema, rng, power=1.1) if fmt == "ci" else ""
                pref = build_prefix_ids(tok, fmt, title, tone=tone, cipai=cipai)
                len_groups[len(pref)].append({"title": title, "tone": tone, "cipai": cipai, "pref": pref})

            # Pass 1: generate all rollouts and gather step-wide bigram counts for imagery novelty
            raw_batches = []
            step_bg_counts: Counter = Counter()
            for plen, grp_tasks in len_groups.items():
                rows = []
                for tk in grp_tasks:
                    rows.extend([tk["pref"]] * args.group_size)
                idx = torch.tensor(rows, dtype=torch.long, device=device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    gen_all = policy.generate(
                        idx, max_new_tokens=max_new, temperature=args.temperature,
                        top_k=args.top_k, repetition_penalty=1.12,
                        eos_id=eos_id, min_new_tokens=16,
                    )
                gen_all = gen_all[:, :mcfg.block_size]
                if gen_all.size(1) <= plen:
                    continue
                decoded_sub = []
                for b in range(gen_all.size(0)):
                    comp = gen_all[b, plen:].tolist()
                    if eos_id is not None and eos_id in comp:
                        stop = comp.index(eos_id)
                        vlen = stop + 1
                        p_ids = comp[:stop]
                    else:
                        vlen = len(comp)
                        p_ids = comp
                    txt = tok.decode(p_ids).strip()
                    decoded_sub.append((txt, vlen))
                    hz = _hanzi(txt)
                    for i in range(len(hz) - 1):
                        step_bg_counts[hz[i:i + 2]] += 1
                raw_batches.append((plen, grp_tasks, gen_all, decoded_sub))

            # Pass 2: score with upgraded v19 verifier + construct active GSPO rollout tensors
            rollouts = []
            step_rewards, step_exacts = [], []
            for plen, grp_tasks, gen_all, decoded_sub in raw_batches:
                gen_len = gen_all.size(1) - plen
                active_slices = []
                for ti, tk in enumerate(grp_tasks):
                    s0 = ti * args.group_size
                    gen_sub = gen_all[s0:s0 + args.group_size]
                    texts, raw_r, masks, tk_ex = [], [], [], []
                    for b in range(args.group_size):
                        txt, vlen = decoded_sub[s0 + b]
                        texts.append(txt)
                        sc = score_v19_reward(
                            txt, fmt, tk["title"], ps, ranker, step_bg_counts,
                            tone_pattern=tk["tone"], cipai=tk["cipai"],
                        )
                        raw_r.append(sc["reward"])
                        ex_f = 1.0 if sc["exact"] else 0.0
                        step_exacts.append(ex_f)
                        tk_ex.append(ex_f)
                        m = torch.zeros(gen_len, dtype=torch.float32, device=device)
                        m[:vlen] = 1.0
                        masks.append(m)

                    ex_mean = sum(tk_ex) / max(len(tk_ex), 1)
                    if is_ci:
                        cipai_ema[tk["cipai"]] = 0.85 * cipai_ema.get(tk["cipai"], 0.5) + 0.15 * ex_mean
                    else:
                        fmt_ema[fmt] = 0.85 * fmt_ema.get(fmt, 0.7) + 0.15 * ex_mean

                    rewards = apply_group_diversity_penalty(texts, raw_r, penalty=0.18)
                    step_rewards.extend(rewards)
                    advs = compute_dr_grpo_advantages(rewards, min_std=0.07)
                    if all(abs(a) < 1e-8 for a in advs):
                        continue
                    active_slices.append((
                        gen_sub,
                        torch.stack(masks, dim=0),
                        torch.tensor(advs, dtype=torch.float32, device=device),  # (G,)
                    ))

                if not active_slices:
                    continue
                cat_ids = torch.cat([s[0] for s in active_slices], dim=0)
                cat_mask = torch.cat([s[1] for s in active_slices], dim=0)
                cat_adv = torch.cat([s[2] for s in active_slices], dim=0)  # (N_seq,)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    old_lp = sequence_logprobs(policy, cat_ids, plen).float()
                    ref_lp = sequence_logprobs(ref_model, cat_ids, plen).float()
                rollouts.append({
                    "gen_ids": cat_ids, "plen": plen,
                    "mask": cat_mask, "adv": cat_adv,
                    "old_lp": old_lp, "ref_lp": ref_lp,
                })

            mean_r = sum(step_rewards) / max(len(step_rewards), 1)
            exact_rate = sum(step_exacts) / max(len(step_exacts), 1)
            if is_ci:
                ci_ex_hist.append(exact_rate)
            else:
                shi_ex_hist.append(exact_rate)

            last_loss, last_kl, last_ptx, last_clip = 0.0, 0.0, 0.0, 0.0
            if rollouts:
                total_seqs = max(sum(ro["adv"].numel() for ro in rollouts), 1)
                total_toks = max(sum(float(ro["mask"].sum().item()) for ro in rollouts), 1.0)
                for _ in range(max(1, args.ppo_epochs)):
                    optimizer.zero_grad(set_to_none=True)
                    loss_acc, kl_acc, clip_hits, seq_cnt = 0.0, 0.0, 0.0, 0
                    for ro in rollouts:
                        mb = 16 if getattr(mcfg, "use_mhc", False) else ro["gen_ids"].size(0)
                        for s0 in range(0, ro["gen_ids"].size(0), mb):
                            g_ids = ro["gen_ids"][s0:s0 + mb]
                            mask = ro["mask"][s0:s0 + mb]
                            adv = ro["adv"][s0:s0 + mb]
                            o_lp = ro["old_lp"][s0:s0 + mb]
                            r_lp = ro["ref_lp"][s0:s0 + mb]
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                                new_lp = sequence_logprobs(policy, g_ids, ro["plen"]).float()
                            seq_lens = mask.sum(dim=1).clamp(min=1.0)

                            # Qwen3 2025 GSPO: sequence-level length-normalized importance ratio s_i(θ)
                            tok_log_diff = (new_lp - o_lp).clamp(-10.0, 10.0)
                            seq_log_ratio = ((tok_log_diff * mask).sum(dim=1) / seq_lens).clamp(-4.0, 4.0)
                            s_i = torch.exp(seq_log_ratio)

                            s_clip = torch.clamp(s_i, 1.0 - args.clip_low, 1.0 + args.clip_high)
                            surr1 = s_i * adv
                            surr2 = s_clip * adv
                            gspo_pg = -torch.min(surr1, surr2).sum() / total_seqs

                            clipped = ((s_i < 1.0 - args.clip_low) & (adv < 0)) | ((s_i > 1.0 + args.clip_high) & (adv > 0))
                            clip_hits += float(clipped.float().sum().item())
                            seq_cnt += adv.numel()

                            ref_diff = (r_lp - new_lp).clamp(-10.0, 10.0)
                            kl_tok = torch.exp(ref_diff) - ref_diff - 1.0
                            kl_loss = (kl_tok * mask).sum() / total_toks

                            ro_loss = gspo_pg + args.kl_beta * kl_loss
                            ro_loss.backward()
                            loss_acc += float(ro_loss.detach())
                            kl_acc += float(kl_loss.detach())

                    if ptx_stream is not None and args.ptx_weight > 0:
                        px, py = sample_ptx_batch(ptx_stream, mcfg.block_size, args.ptx_bs, device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                            _, ptx_loss = policy(px, py, label_smoothing=0.0)
                        (args.ptx_weight * ptx_loss).backward()
                        last_ptx = float(ptx_loss.detach())

                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    optimizer.step()
                    last_loss = loss_acc
                    last_kl = kl_acc
                    last_clip = clip_hits / max(seq_cnt, 1)

            if step % 10 == 0 or step == 1 or step == args.steps_per_round:
                shi_avg = sum(shi_ex_hist[-20:]) / max(len(shi_ex_hist[-20:]), 1)
                ci_avg = sum(ci_ex_hist[-20:]) / max(len(ci_ex_hist[-20:]), 1)
                worst_cp = sorted(cipai_ema.items(), key=lambda kv: kv[1])[:3]
                worst_str = ",".join(f"{k}:{v:.2f}" for k, v in worst_cp)
                print(
                    f"[gspo r{rnd}] step={step:3d}/{args.steps_per_round} fmt={fmt:3s} r={mean_r:.4f} ex={exact_rate:.2f} | "
                    f"shi20={shi_avg:.3f} ci20={ci_avg:.3f} | kl={last_kl:.5f} clip={last_clip:.2f} ptx={last_ptx:.3f} | "
                    f"hard=[{worst_str}] lr={lr_cur:.2e} t={time.time()-t0:.1f}s",
                    flush=True,
                )

        if rnd < args.rounds:
            rnd_out = str(Path(args.out).with_name(f"{Path(args.out).stem}_r{rnd}.safetensors"))
            save_safetensors(
                policy.state_dict(),
                rnd_out,
                metadata={
                    "model_config": json.dumps({**asdict(mcfg), "grad_checkpoint": False}, ensure_ascii=False, separators=(",", ":")),
                    "variant": Path(rnd_out).stem,
                    "round": str(rnd),
                    "stage": "v19_gspo_round",
                },
            )
            print(f"[gspo] saved Round {rnd} checkpoint -> {rnd_out}", flush=True)

    save_safetensors(
        policy.state_dict(),
        args.out,
        metadata={
            "model_config": json.dumps({**asdict(mcfg), "grad_checkpoint": False}, ensure_ascii=False, separators=(",", ":")),
            "variant": Path(args.out).stem,
            "rounds": str(args.rounds),
            "stage": "v19_gspo_final",
        },
    )
    print(f"[ok] saved v19 GSPO flagship ckpt -> {args.out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pingshui-GPT v19-GSPO Sequence-Level Self-Play RL")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--poems-jsonl", default="data/v10/poems.jsonl")
    ap.add_argument("--hq-jsonl", default="data/v10/hq_subset.jsonl")
    ap.add_argument("--train-txt", default="data/v10/cv_train.txt")
    ap.add_argument("--synonym-fields", default="data/v10/synonym_fields.json")
    ap.add_argument("--diction-ngram", default="data/v10/diction_ngram.json")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--steps-per-round", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=16)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--ci-ratio", type=float, default=0.38)
    ap.add_argument("--lr", type=float, default=6e-6)
    ap.add_argument("--kl-beta", type=float, default=0.025)
    ap.add_argument("--clip-low", type=float, default=0.012)
    ap.add_argument("--clip-high", type=float, default=0.018)
    ap.add_argument("--ptx-weight", type=float, default=0.04)
    ap.add_argument("--ptx-bs", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.92)
    ap.add_argument("--top-k", type=int, default=28)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=2029)
    ap.add_argument("--out", default="checkpoints/v19/v19_gspo.safetensors")
    args = ap.parse_args()
    run_gspo_rl(args)


if __name__ == "__main__":
    main()
