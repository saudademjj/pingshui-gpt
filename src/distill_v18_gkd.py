#!/usr/bin/env python3
"""Pingshui-GPT v18-GKD: Multi-Architecture Ensemble Rejection Sampling + On-Policy GKD.

Distills the collective strengths of genuinely distinct architectures (e.g., v14-Diff + v15-MoE +
v16-mHC-Engram + v17-Plan) into ONE sleek student checkpoint:
  1. `harvest`: Multi-teacher batched rejection sampling across 4 Shi formats + all 16 Song Ci cipai;
     keeps ONLY 100% strict-perfect Shi (zero OOR, zero guping, zero sanping, high antithesis/qcjh)
     and 100% exact Song Ci (exact cipai + high Cilin rhyme + low OOD).
  2. `gkd`: True Generalized Knowledge Distillation (Agarwal et al., ICLR 2024):
     - Computes exact full-vocab probability ensemble across M diverse-architecture teachers:
         p_ens(·|x_<t) = (1/M) * sum_m softmax(z^(m)_t / T)
     - Mixes:
       * On-Policy Reverse-KL (mode-seeking on student rollouts: KL(p_student || p_ens))
       * Off-Policy Forward-KL (mode-covering on harvested Golden Multi-Teacher Corpus: KL(p_ens || p_student))
       * PTX Real-Corpus Anchor (preserves & improves unseen Holdout PPL!)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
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
from format_poem import FORMAT_SPEC, trim_to_format, validate_format
from model import MiniGPT
from pingshui import PingshuiTable
from prosody_cilin_antithesis import score_ci_cilin_rhyme, score_poem_antithesis
from prosody_inner import CIPAI_SPECS, analyze_inner_prosody, validate_cipai
import prosody_pingshui as psd
from tokenizer import EOS_TOKEN, CharTokenizer


def _load_model(ckpt_path: str, device: str) -> tuple[MiniGPT, ModelConfig]:
    ck = load_checkpoint(ckpt_path, device=device)
    mcfg = ModelConfig(**ck["model_config"])
    m = MiniGPT(mcfg).to(device)
    m.load_state_dict(ck["model_state"])
    return m, mcfg


@torch.no_grad()
def harvest_golden_ensemble(args: argparse.Namespace) -> None:
    """Multi-architecture rejection sampling: retain ONLY strictly verified top poems & exact Ci."""
    device = pick_device()
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed(args.seed)
    rng = random.Random(args.seed)

    tok = CharTokenizer.load(args.tokenizer)
    ps = PingshuiTable.load(args.pingshui)
    ranker = MultiDimRanker(
        synonym_path=args.synonym_fields if os.path.isfile(args.synonym_fields) else "",
        ngram_path=args.diction_ngram if os.path.isfile(args.diction_ngram) else "",
    )
    eos_id = tok.eos_id
    amp = args.bf16 and device == "cuda"

    titles, _ = load_titles(args.poems_jsonl, max(args.n_prompts * 2, 4000), args.seed + 18)
    jinti_fmts = list(FORMAT_SPEC.keys())
    cipai_list = list(CIPAI_SPECS.keys())
    hard_cp = {"满江红", "念奴娇", "永遇乐", "沁园春", "水调歌头", "苏幕遮", "渔家傲", "江城子"}

    # Build balanced prompt pool (60% Shi, 40% Song Ci with 2.5x weight on hard cipai)
    tasks = []
    cp_weights = [2.5 if cp in hard_cp else 1.0 for cp in cipai_list]
    for i in range(args.n_prompts):
        title = titles[i % len(titles)]
        if i % 5 < 2:
            cp = rng.choices(cipai_list, weights=cp_weights, k=1)[0]
            tasks.append({"fmt": "ci", "title": title, "cipai": cp, "tone": None, "pref": build_prefix_ids(tok, "ci", title, cipai=cp)})
        else:
            fmt = jinti_fmts[i % len(jinti_fmts)]
            tone = (i % 4) + 1
            tasks.append({"fmt": fmt, "title": title, "cipai": "", "tone": tone, "pref": build_prefix_ids(tok, fmt, title, tone=tone)})

    best_per_task: dict[int, dict] = {}
    t0 = time.time()

    for t_idx, t_path in enumerate(args.teacher):
        if not os.path.isfile(t_path):
            print(f"[harvest] skip missing teacher: {t_path}", flush=True)
            continue
        teacher, mcfg = _load_model(t_path, device)
        teacher.eval()
        t_name = Path(t_path).stem
        hits = 0

        # Group tasks by (is_ci, len(pref)) for fast zero-pad batched generation
        buckets: dict[tuple[bool, int], list[tuple[int, dict]]] = defaultdict(list)
        for idx_i, tk in enumerate(tasks):
            buckets[(tk["fmt"] == "ci", len(tk["pref"]))].append((idx_i, tk))

        for (is_ci, plen), items in buckets.items():
            max_new = 160 if is_ci else 88
            chunk_sz = max(1, 96 // args.k_per_teacher)
            for s0 in range(0, len(items), chunk_sz):
                chunk = items[s0:s0 + chunk_sz]
                rows = []
                for _, tk in chunk:
                    rows.extend([tk["pref"]] * args.k_per_teacher)
                idx_t = torch.tensor(rows, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    gen = teacher.generate(
                        idx_t, max_new_tokens=max_new, temperature=0.92,
                        top_k=28, repetition_penalty=1.14, eos_id=eos_id, min_new_tokens=16,
                    )
                for ci_i, (task_id, tk) in enumerate(chunk):
                    for k in range(args.k_per_teacher):
                        comp = gen[ci_i * args.k_per_teacher + k, plen:].tolist()
                        if eos_id in comp:
                            comp = comp[:comp.index(eos_id)]
                        txt = tok.decode(comp).strip()
                        if not txt:
                            continue
                        if is_ci:
                            res = validate_cipai(txt, tk["cipai"])
                            if not res["exact"]:
                                continue
                            cil = score_ci_cilin_rhyme(txt, tk["cipai"], ps)["cilin_score"]
                            coh = ranker.score_full(txt, fmt="", title=tk["title"])
                            if coh.ood_bigram_rate > 0.16 or cil < 0.60:
                                continue
                            qscore = 0.50 * cil + 0.30 * (1.0 - coh.ood_bigram_rate) + 0.20 * coh.diversity
                        else:
                            txt = trim_to_format(txt, tk["fmt"])
                            if not validate_format(txt, tk["fmt"]):
                                continue
                            a = psd.analyze_poem({"format": tk["fmt"], "text": txt}, ps, strict=True)
                            if not a or not a.get("perfect_ge") or a.get("out_of_rhyme") or a.get("dup_rhyme"):
                                continue
                            inner = analyze_inner_prosody(txt, tk["fmt"], ps, tone_pattern=tk["tone"])
                            if inner is None or inner.guping_lines or inner.san_ping_lines or inner.score < 0.98:
                                continue
                            coh = ranker.score_full(txt, fmt=tk["fmt"], title=tk["title"])
                            if coh.semantic_parallel or coh.ood_bigram_rate > 0.15:
                                continue
                            anti = score_poem_antithesis(txt, tk["fmt"], ps) if tk["fmt"] in ("5lv", "7lv") else 0.85
                            qscore = 0.40 * coh.qcjh_score + 0.25 * anti + 0.20 * (1.0 - coh.ood_bigram_rate) + 0.15 * coh.diversity

                        prev = best_per_task.get(task_id)
                        if prev is None or qscore > prev["qscore"]:
                            best_per_task[task_id] = {
                                "fmt": tk["fmt"], "title": tk["title"], "cipai": tk["cipai"],
                                "tone": tk["tone"], "text": txt, "qscore": round(qscore, 4),
                                "teacher": t_name, "pref": tk["pref"],
                            }
                            hits += 1

        print(f"[harvest] teacher={t_name} improved={hits} total_golden={len(best_per_task)}/{len(tasks)} t={time.time()-t0:.1f}s", flush=True)
        del teacher
        torch.cuda.empty_cache()

    out_p = Path(args.golden_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    by_fmt = Counter()
    by_teacher = Counter()
    with out_p.open("w", encoding="utf-8") as f:
        for row in best_per_task.values():
            by_fmt[row["fmt"] if row["fmt"] != "ci" else f"ci:{row['cipai']}"] += 1
            by_teacher[row["teacher"]] += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[ok] harvested {len(best_per_task)} verified golden poems -> {out_p}", flush=True)
    print(f"[ok] teacher share: {dict(by_teacher)}", flush=True)


def run_gkd(args: argparse.Namespace) -> None:
    """True Multi-Architecture Ensemble On-Policy Reverse-KL + Off-Policy Forward-KL + PTX GKD."""
    device = pick_device()
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)

    tok = CharTokenizer.load(args.tokenizer)
    eos_id = tok.eos_id
    amp = args.bf16 and device == "cuda"

    student, mcfg = _load_model(args.student_ckpt, device)
    student.train()
    if getattr(mcfg, "use_mhc", False):
        student.cfg.grad_checkpoint = True
    block_size = mcfg.block_size

    teachers: list[MiniGPT] = []
    for t_path in args.teacher:
        if os.path.isfile(t_path):
            tm, _ = _load_model(t_path, device)
            tm.eval()
            for p in tm.parameters():
                p.requires_grad_(False)
            teachers.append(tm)
            print(f"[gkd] loaded teacher: {Path(t_path).name} ({tm.num_params()/1e6:.1f}M)", flush=True)
    assert teachers, "Need at least one valid --teacher checkpoint!"

    golden = [json.loads(line) for line in Path(args.golden_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    train_ids = torch.tensor(tok.encode(Path(args.train_txt).read_text(encoding="utf-8")), dtype=torch.int32)
    val_ids = torch.tensor(tok.encode(Path(args.val_txt).read_text(encoding="utf-8")), dtype=torch.int32)
    print(f"[gkd] golden={len(golden)} teachers={len(teachers)} steps={args.steps} T={args.temp}", flush=True)

    @torch.no_grad()
    def _eval_val() -> float:
        student.eval()
        g = torch.Generator(); g.manual_seed(2026)
        n = val_ids.size(0) - block_size - 1
        offs = torch.arange(block_size + 1)
        ls = []
        for _ in range(30):
            ix = torch.randint(0, n, (32,), generator=g)
            idx = val_ids[ix[:, None] + offs[None, :]].to(device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                _, l = student(idx[:, :-1].contiguous(), idx[:, 1:].contiguous(), label_smoothing=0.0)
            ls.append(float(l.item()))
        student.train()
        return sum(ls) / max(len(ls), 1)

    @torch.no_grad()
    def _ensemble_probs(x: torch.Tensor, temp: float) -> torch.Tensor:
        """Compute exact multi-architecture probability ensemble p_ens = (1/M) sum_m softmax(z_m / T)."""
        p_sum = None
        for tm in teachers:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                z, _ = tm(x)
            p = F.softmax(z.float() / temp, dim=-1)
            p_sum = p if p_sum is None else (p_sum + p)
        return (p_sum / len(teachers)).clamp(min=1e-8)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.03, betas=(0.9, 0.95), fused=(device == "cuda"))
    init_val = _eval_val()
    print(f"[gkd] init student holdout val={init_val:.4f} (ppl={math.exp(init_val):.2f})", flush=True)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    t0 = time.time()
    n_gold = len(golden)
    inv_t = 1.0 / args.temp

    for step in range(1, args.steps + 1):
        if step <= 30:
            lr_cur = args.lr * (step / 30.0)
        else:
            prog = (step - 30) / max(args.steps - 30, 1)
            lr_cur = args.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur

        optimizer.zero_grad(set_to_none=True)

        # 1) Off-Policy Forward-KL + CE on Golden Multi-Teacher Corpus
        batch = [golden[rng.randrange(n_gold)] for _ in range(args.batch_size)]
        seqs = [(b["pref"] + tok.encode(b["text"]) + [eos_id], len(b["pref"])) for b in batch]
        max_len = min(block_size, max(len(s) for s, _ in seqs))
        x_off = torch.full((args.batch_size, max_len - 1), eos_id, dtype=torch.long, device=device)
        y_off = torch.full((args.batch_size, max_len - 1), -100, dtype=torch.long, device=device)
        m_off = torch.zeros((args.batch_size, max_len - 1), dtype=torch.float32, device=device)
        for bi, (seq, plen) in enumerate(seqs):
            seq_t = seq[:max_len]
            L = len(seq_t)
            if L <= plen + 1:
                continue
            x_off[bi, :L - 1] = torch.tensor(seq_t[:-1], dtype=torch.long, device=device)
            tgt = torch.tensor(seq_t[1:], dtype=torch.long, device=device)
            tgt[:max(0, plen - 1)] = -100
            y_off[bi, :L - 1] = tgt
            m_off[bi, max(0, plen - 1):L - 1] = 1.0

        p_ens_off = _ensemble_probs(x_off, args.temp)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z_s_off, _ = student(x_off)
        log_p_s_off = F.log_softmax(z_s_off.float() * inv_t, dim=-1)
        # Forward KL: sum_v p_ens * (log p_ens - log p_s) -> -sum p_ens * log p_s (const shift)
        fkl_tok = (p_ens_off * (p_ens_off.log() - log_p_s_off)).sum(dim=-1)
        fkl_loss = (fkl_tok * m_off).sum() / m_off.sum().clamp(min=1.0)
        ce_gold = F.cross_entropy(z_s_off.float().reshape(-1, z_s_off.size(-1)), y_off.reshape(-1), ignore_index=-100)
        loss_off = (0.45 * fkl_loss * (args.temp ** 2) + 0.20 * ce_gold)
        loss_off.backward()

        # 2) On-Policy Reverse-KL every 3 steps with homogeneous prefix-length batching (3x faster zero-pad rollout!)
        rkl_val = 0.0
        if step % 3 == 0:
            seed_it = golden[rng.randrange(n_gold)]
            target_plen = len(seed_it["pref"])
            target_is_ci = (seed_it["fmt"] == "ci")
            same_len_pool = [g for g in golden if len(g["pref"]) == target_plen and (g["fmt"] == "ci") == target_is_ci]
            n_on = max(4, args.batch_size // 2)
            grp = [same_len_pool[rng.randrange(len(same_len_pool))] for _ in range(n_on)] if same_len_pool else [seed_it]
            student.eval()
            rkl_parts = []
            max_new = 128 if target_is_ci else 68
            idx_p = torch.tensor([g["pref"] for g in grp], dtype=torch.long, device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                gen = student.generate(
                    idx_p, max_new_tokens=max_new, temperature=0.95, top_k=30,
                    repetition_penalty=1.12, eos_id=eos_id, min_new_tokens=16,
                )[:, :block_size]
            if gen.size(1) > target_plen + 1:
                x_on = gen[:, :-1].contiguous()
                m_on = torch.zeros_like(x_on, dtype=torch.float32)
                for bi in range(gen.size(0)):
                    comp = gen[bi, target_plen:].tolist()
                    vlen = (comp.index(eos_id) + 1) if eos_id in comp else len(comp)
                    m_on[bi, max(0, target_plen - 1):min(x_on.size(1), target_plen - 1 + vlen)] = 1.0
                rkl_parts.append((x_on, m_on))
            student.train()
            if rkl_parts:
                for x_on, m_on in rkl_parts:
                    p_ens_on = _ensemble_probs(x_on, args.temp)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                        z_s_on, _ = student(x_on)
                    log_p_s_on = F.log_softmax(z_s_on.float() * inv_t, dim=-1)
                    p_s_on = log_p_s_on.exp()
                    # Reverse KL: sum_v p_s * (log p_s - log p_ens) -> locks onto sharp ensemble modes!
                    rkl_tok = (p_s_on * (log_p_s_on - p_ens_on.log())).sum(dim=-1)
                    rkl_loss = (rkl_tok * m_on).sum() / m_on.sum().clamp(min=1.0)
                    ((0.35 / len(rkl_parts)) * rkl_loss * (args.temp ** 2)).backward()
                    rkl_val += float(rkl_loss.detach()) / len(rkl_parts)

        # 3) PTX Full-Corpus Ensemble-Anchored Distillation (drives Holdout PPL below any single model!)
        n_tr = train_ids.size(0) - block_size - 1
        ix = torch.randint(0, n_tr, (max(8, args.batch_size // 2),))
        offs = torch.arange(block_size + 1)
        pidx = train_ids[ix[:, None] + offs[None, :]].to(device=device, dtype=torch.long)
        px, py = pidx[:, :-1].contiguous(), pidx[:, 1:].contiguous()
        p_ens_ptx = _ensemble_probs(px, args.temp)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            z_ptx, ptx_ce = student(px, py, label_smoothing=0.0)
        log_p_ptx = F.log_softmax(z_ptx.float() * inv_t, dim=-1)
        ptx_fkl = (p_ens_ptx * (p_ens_ptx.log() - log_p_ptx)).sum(dim=-1).mean()
        (args.ptx_weight * (0.55 * ptx_ce + 0.45 * ptx_fkl * (args.temp ** 2))).backward()

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        if step % 50 == 0 or step == 1 or step == args.steps:
            val_l = _eval_val()
            improved = (step >= min(100, args.steps // 3)) and (val_l < best_val)
            if improved:
                best_val = val_l
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            print(
                f"[gkd] step={step:4d}/{args.steps} fkl={float(fkl_loss.detach()):.4f} rkl={rkl_val:.4f} "
                f"ptx_ce={float(ptx_ce.detach()):.4f} val={val_l:.4f}(ppl={math.exp(val_l):.2f})"
                f"{' *BEST*' if improved else ''} lr={lr_cur:.2e} t={time.time()-t0:.1f}s",
                flush=True,
            )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    final_path = str(Path(args.out).with_name(f"{Path(args.out).stem}_final.safetensors"))
    save_safetensors(
        student.state_dict(),
        final_path,
        metadata={
            "model_config": json.dumps({**asdict(mcfg), "grad_checkpoint": False}, ensure_ascii=False, separators=(",", ":")),
            "variant": Path(final_path).stem,
            "val_loss": f"{val_l:.6f}",
            "stage": "v18_gkd_ensemble_final",
        },
    )
    save_safetensors(
        best_state,
        args.out,
        metadata={
            "model_config": json.dumps({**asdict(mcfg), "grad_checkpoint": False}, ensure_ascii=False, separators=(",", ":")),
            "variant": Path(args.out).stem,
            "val_loss": f"{best_val:.6f}",
            "stage": "v18_gkd_ensemble",
        },
    )
    print(f"[ok] saved v18-GKD student (best_ppl={math.exp(best_val):.2f}, final_ppl={math.exp(val_l):.2f}) -> {args.out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pingshui-GPT v18-GKD Multi-Architecture Distillation")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_h = sub.add_parser("harvest")
    sp_h.add_argument("--teacher", action="append", required=True)
    sp_h.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    sp_h.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    sp_h.add_argument("--poems-jsonl", default="data/v10/poems.jsonl")
    sp_h.add_argument("--synonym-fields", default="data/v10/synonym_fields.json")
    sp_h.add_argument("--diction-ngram", default="data/v10/diction_ngram.json")
    sp_h.add_argument("--n-prompts", type=int, default=3000)
    sp_h.add_argument("--k-per-teacher", type=int, default=6)
    sp_h.add_argument("--bf16", action="store_true")
    sp_h.add_argument("--seed", type=int, default=2028)
    sp_h.add_argument("--golden-out", default="data/v18/golden_ensemble.jsonl")

    sp_g = sub.add_parser("gkd")
    sp_g.add_argument("--student-ckpt", required=True)
    sp_g.add_argument("--teacher", action="append", required=True)
    sp_g.add_argument("--golden-jsonl", default="data/v18/golden_ensemble.jsonl")
    sp_g.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    sp_g.add_argument("--train-txt", default="data/v10/cv_train.txt")
    sp_g.add_argument("--val-txt", default="data/v10/holdout.txt")
    sp_g.add_argument("--steps", type=int, default=450)
    sp_g.add_argument("--batch-size", type=int, default=16)
    sp_g.add_argument("--lr", type=float, default=2.5e-5)
    sp_g.add_argument("--temp", type=float, default=1.25)
    sp_g.add_argument("--ptx-weight", type=float, default=0.45)
    sp_g.add_argument("--bf16", action="store_true")
    sp_g.add_argument("--seed", type=int, default=2028)
    sp_g.add_argument("--out", default="checkpoints/v18/v18_gkd_student.safetensors")

    args = ap.parse_args()
    if args.cmd == "harvest":
        harvest_golden_ensemble(args)
    else:
        run_gkd(args)


if __name__ == "__main__":
    main()
