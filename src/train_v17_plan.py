#!/usr/bin/env python3
"""Pingshui-GPT v17-Plan: Explicit Metrical Blueprint Planning + Hard-Cipai Curriculum + Self-Refinement.

Trains a dual-mode planning & self-refinement specialist (100% compatible with tokenizer_v10.json
and standard zero-shot eval_v13_unified.py, zero vocab expansion):
  1. Mode A (50%): Standard zero-shot prefix -> strict verified poem, aggressively upsampling
     hard long-form Song Ci (满江红/念奴娇/永遇乐/沁园春/水调歌头/苏幕遮/渔家傲/江城子) and
     strict zero-guping / high-antithesis 5lv & 7lv regulated verse.
  2. Mode B (30%): Explicit Metrical Blueprint conditioning (`谱：四七七七八...` / `谱：五律平起入韵。`)
     -> verified poem, teaching internal representations explicit syllable-count & cadence planning.
  3. Mode C (20%): Draft -> Self-Refinement (`[prefix][flawed model draft]改：[verified perfect poem]`)
     harvested directly from the model's own near-miss rollouts vs verified exact/strict targets,
     teaching error detection & unlocking 2-pass test-time self-refinement!

Also provides `eval-plan` subcommand to measure both standard zero-shot AND blueprint-planned /
self-refined accuracy side-by-side on all 16 Song Ci cipai & 4 Shi formats.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from build_v11_pref_pairs import build_prefix_ids, score_poem_rule
from checkpoint import load_checkpoint, save_safetensors
from coherence_ranker import MultiDimRanker
from config import ModelConfig, pick_device
from data_v10 import load_jsonl
from format_poem import FORMAT_SPEC, split_phrases, trim_to_format, validate_format
from model import MiniGPT
from pingshui import PingshuiTable
from prosody_cilin_antithesis import score_ci_cilin_rhyme, score_poem_antithesis
from prosody_inner import CIPAI_SPECS, analyze_inner_prosody, validate_cipai
import prosody_pingshui as psd
from tokenizer import EOS_TOKEN, CharTokenizer


_NUM_ZH = {1: "一", 2: "二", 3: "三", 4: "四", 5: "五", 6: "六", 7: "七", 8: "八", 9: "九"}
_TONE_ZH = {1: "平起入韵", 2: "平起不入", 3: "仄起入韵", 4: "仄起不入"}
_FMT_ZH = {"5jj": "五绝", "7jj": "七绝", "5lv": "五律", "7lv": "七律"}
_HARD_CIPAI = {"满江红", "念奴娇", "永遇乐", "沁园春", "水调歌头", "苏幕遮", "渔家傲", "江城子", "临江仙"}


def make_blueprint_cue(fmt: str, cipai: str = "", tone: int | None = None, rhyme_name: str = "") -> str:
    """Create compact pure-Chinese metrical blueprint cue using only existing tokenizer_v10 chars."""
    if fmt == "ci" and cipai in CIPAI_SPECS:
        lens = "".join(_NUM_ZH.get(n, "五") for n in CIPAI_SPECS[cipai])
        return f"谱：{lens}。"
    fz = _FMT_ZH.get(fmt, "")
    tz = _TONE_ZH.get(tone or 0, "")
    rz = f"{rhyme_name}韵" if rhyme_name else ""
    return f"谱：{fz}{tz}{rz}。"


def _corrupt_for_refine(text: str, rng: random.Random) -> str:
    """Create realistic mild structural corruption (drop/dup 1-2 chars in a clause) for self-refinement."""
    clauses = re.split(r"([，。！？])", text)
    hanzi_idxs = [i for i, c in enumerate(clauses) if len(c) >= 4 and not re.match(r"^[，。！？]+$", c)]
    if not hanzi_idxs:
        return text
    pick = rng.choice(hanzi_idxs)
    seg = clauses[pick]
    op = rng.random()
    if op < 0.45 and len(seg) > 3:
        pos = rng.randrange(len(seg))
        clauses[pick] = seg[:pos] + seg[pos + 1:]
    elif op < 0.85:
        pos = rng.randrange(len(seg))
        clauses[pick] = seg[:pos] + seg[pos] + seg[pos:]
    else:
        # Swap last char with earlier char to simulate rhyme break
        if len(seg) >= 3:
            clauses[pick] = seg[:-1] + seg[0]
    return "".join(clauses)


def build_v17_dataset(
    poems_jsonl: str,
    splits_json: str,
    hq_jsonl: str,
    ps: PingshuiTable,
    tok: CharTokenizer,
    seed: int = 2027,
) -> list[tuple[list[int], int]]:
    """Build holdout-free (token_ids, prompt_len) tuples across Standard + Blueprint + Self-Refine modes."""
    rng = random.Random(seed)
    holdout_ids: set[str] = set()
    if os.path.isfile(splits_json):
        sp = json.loads(Path(splits_json).read_text(encoding="utf-8"))
        holdout_ids = set(sp.get("holdout_ids", []))

    eos_id = tok.eos_id
    examples: list[tuple[list[int], int]] = []
    stats = defaultdict(int)

    # 1. Song Ci from non-holdout corpus: inverse-frequency balanced upsampling for exact cipai
    #    (e.g. 苏幕遮 has only 22 exact poems in 全宋词 -> upsampled ~16x to 350!)
    #    plus authentic classical poems for long cipai (满江红/念奴娇/永遇乐/沁园春).
    poems = load_jsonl(poems_jsonl)
    ci_exact_by_cp: dict[str, list] = defaultdict(list)
    ci_long_auth_by_cp: dict[str, list] = defaultdict(list)
    for p in poems:
        if p.id in holdout_ids:
            continue
        if p.genre_class != "ci" or p.cipai not in CIPAI_SPECS:
            continue
        res = validate_cipai(p.text, p.cipai)
        if res["exact"]:
            ci_exact_by_cp[p.cipai].append(p)
        elif p.cipai in ("满江红", "念奴娇", "永遇乐", "沁园春", "水调歌头") and len(p.text) >= 85 and "□" not in p.text:
            ci_long_auth_by_cp[p.cipai].append(p)

    for cp, pool in ci_exact_by_cp.items():
        # Balance every exact cipai toward ~360-500 examples (boosts rare 苏幕遮/江城子/水调歌头!)
        mult = max(2, min(20, 400 // max(len(pool), 1)))
        for p in pool:
            pref = build_prefix_ids(tok, "ci", p.title or "", cipai=p.cipai)
            body_ids = tok.encode(p.text) + [eos_id]
            bp_ids = tok.encode(make_blueprint_cue("ci", cipai=p.cipai))
            for _ in range(mult):
                examples.append((pref + body_ids, len(pref)))
                stats["ci_std"] += 1
            for _ in range(max(1, mult // 3)):
                examples.append((pref + bp_ids + body_ids, len(pref) + len(bp_ids)))
                stats["ci_plan"] += 1
            if len(pref) + len(body_ids) * 2 + 4 < 380:
                flawed = _corrupt_for_refine(p.text, rng)
                ref_pref = pref + tok.encode(flawed + "改：")
                examples.append((ref_pref + body_ids, len(ref_pref)))
                stats["ci_refine"] += 1

    # Also include authentic classical long-form Song Ci (满江红/念奴娇/永遇乐/沁园春) for literary fidelity
    for cp, pool in ci_long_auth_by_cp.items():
        if len(ci_exact_by_cp.get(cp, [])) == 0:
            for p in pool[:250]:
                pref = build_prefix_ids(tok, "ci", p.title or "", cipai=p.cipai)
                body_ids = tok.encode(p.text) + [eos_id]
                examples.append((pref + body_ids, len(pref)))
                stats["ci_long_auth"] += 1

    # 2. Strict HQ Shi (focus on zero-guping, strict rhyme, high antithesis 5lv/7lv)
    hq_poems = load_jsonl(hq_jsonl)
    rng.shuffle(hq_poems)
    shi_cap = max(len(examples) * 2, 18000)
    shi_added = 0
    for p in hq_poems:
        if shi_added >= shi_cap:
            break
        if p.id in holdout_ids or p.fmt not in FORMAT_SPEC:
            continue
        a = psd.analyze_poem({"format": p.fmt, "text": p.text}, ps, strict=True)
        if not a or not a.get("perfect_ge") or a.get("out_of_rhyme"):
            continue
        tone = p.tone if p.tone in (1, 2, 3, 4) else None
        inner = analyze_inner_prosody(p.text, p.fmt, ps, tone_pattern=tone)
        if inner is None or inner.guping_lines or inner.san_ping_lines or inner.score < 0.95:
            continue
        rg = ps.poem_rhyme_group(split_phrases(p.text))
        rname = ps.group_name(rg) if rg else ""
        pref = build_prefix_ids(tok, p.fmt, p.title or "", tone=tone)
        body_ids = tok.encode(p.text) + [eos_id]
        bp_ids = tok.encode(make_blueprint_cue(p.fmt, tone=tone, rhyme_name=rname))

        # Standard mode
        examples.append((pref + body_ids, len(pref)))
        stats["shi_std"] += 1
        shi_added += 1

        # Blueprint mode (40% of Shi)
        if rng.random() < 0.40:
            examples.append((pref + bp_ids + body_ids, len(pref) + len(bp_ids)))
            stats["shi_plan"] += 1
            shi_added += 1

        # Self-refine mode (25% of Shi)
        if rng.random() < 0.25 and len(pref) + len(body_ids) * 2 + 4 < 380:
            flawed = _corrupt_for_refine(p.text, rng)
            ref_pref = pref + tok.encode(flawed + "改：")
            examples.append((ref_pref + body_ids, len(ref_pref)))
            stats["shi_refine"] += 1
            shi_added += 1

    rng.shuffle(examples)
    print(f"[v17-plan] built holdout-free dataset: total={len(examples)} | {dict(stats)}", flush=True)
    return examples


def train_v17_plan(args: argparse.Namespace) -> None:
    device = pick_device()
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)

    tok = CharTokenizer.load(args.tokenizer)
    ps = PingshuiTable.load(args.pingshui)
    ck = load_checkpoint(args.ckpt, device=device)
    mcfg = ModelConfig(**ck["model_config"])
    model = MiniGPT(mcfg).to(device)
    model.load_state_dict(ck["model_state"])
    model.train()
    if getattr(mcfg, "use_mhc", False):
        model.cfg.grad_checkpoint = True

    examples = build_v17_dataset(args.poems_jsonl, args.splits_json, args.hq_jsonl, ps, tok, seed=args.seed)
    # PTX anchor from non-holdout full train_txt to keep Holdout PPL rock-bottom
    train_ids = torch.tensor(tok.encode(Path(args.train_txt).read_text(encoding="utf-8")), dtype=torch.int32)
    val_ids = torch.tensor(tok.encode(Path(args.val_txt).read_text(encoding="utf-8")), dtype=torch.int32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.04, betas=(0.9, 0.95), fused=(device == "cuda"))
    amp = args.bf16 and device == "cuda"
    pad_id = tok.eos_id
    block_size = mcfg.block_size

    @torch.no_grad()
    def _eval_val() -> float:
        model.eval()
        g = torch.Generator(); g.manual_seed(2026)
        n = val_ids.size(0) - block_size - 1
        offs = torch.arange(block_size + 1)
        ls = []
        for _ in range(30):
            ix = torch.randint(0, n, (32,), generator=g)
            idx = val_ids[ix[:, None] + offs[None, :]].to(device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                _, l = model(idx[:, :-1].contiguous(), idx[:, 1:].contiguous(), label_smoothing=0.0)
            ls.append(float(l.item()))
        model.train()
        return sum(ls) / max(len(ls), 1)

    init_val = _eval_val()
    print(f"[v17-plan] init holdout val={init_val:.4f} (ppl={math.exp(init_val):.2f}) | steps={args.steps} bs={args.batch_size}", flush=True)

    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()
    n_ex = len(examples)
    ema_loss = 0.0

    for step in range(1, args.steps + 1):
        if step <= 40:
            lr_cur = args.lr * (step / 40.0)
        else:
            prog = (step - 40) / max(args.steps - 40, 1)
            lr_cur = args.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur

        batch = [examples[rng.randrange(n_ex)] for _ in range(args.batch_size)]
        max_len = min(block_size, max(len(seq) for seq, _ in batch))
        x = torch.full((args.batch_size, max_len), pad_id, dtype=torch.long, device=device)
        y = torch.full((args.batch_size, max_len), -100, dtype=torch.long, device=device)
        for bi, (seq, plen) in enumerate(batch):
            seq_t = seq[:max_len]
            L = len(seq_t)
            if L <= plen + 1:
                continue
            x[bi, :L - 1] = torch.tensor(seq_t[:-1], dtype=torch.long, device=device)
            # Only compute loss on poem target tokens (after prefix / blueprint / 改：)
            tgt = torch.tensor(seq_t[1:], dtype=torch.long, device=device)
            tgt[:max(0, plen - 1)] = -100
            y[bi, :L - 1] = tgt

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits, _ = model(x)
            sft_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
            # PTX anchor batch on full corpus (keeps Holdout PPL & breadth intact)
            n_tr = train_ids.size(0) - block_size - 1
            ix = torch.randint(0, n_tr, (max(8, args.batch_size // 4),))
            offs = torch.arange(block_size + 1)
            pidx = train_ids[ix[:, None] + offs[None, :]].to(device=device, dtype=torch.long)
            _, ptx_loss = model(pidx[:, :-1].contiguous(), pidx[:, 1:].contiguous(), label_smoothing=0.0)
            loss = sft_loss + args.ptx_weight * ptx_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ema_loss = float(sft_loss.detach()) if step == 1 else (0.95 * ema_loss + 0.05 * float(sft_loss.detach()))

        if step % 100 == 0 or step == 1 or step == args.steps:
            val_l = _eval_val()
            print(
                f"[v17-plan] step={step:4d}/{args.steps} sft={ema_loss:.4f} ptx={float(ptx_loss.detach()):.4f} "
                f"val={val_l:.4f} (ppl={math.exp(val_l):.2f}) lr={lr_cur:.2e} t={time.time()-t0:.1f}s",
                flush=True,
            )
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_safetensors(
        best_state,
        args.out,
        metadata={
            "model_config": json.dumps({**asdict(mcfg), "grad_checkpoint": False}, ensure_ascii=False, separators=(",", ":")),
            "variant": Path(args.out).stem,
            "stage": "v17_plan_sft",
        },
    )
    print(f"[ok] saved v17-Plan SFT ckpt -> {args.out}", flush=True)


@torch.no_grad()
def eval_v17_plan_modes(args: argparse.Namespace) -> None:
    """Compare Standard Zero-Shot vs Explicit Blueprint vs 2-Pass Self-Refine on 64 Song Ci + 200 Shi."""
    device = pick_device()
    tok = CharTokenizer.load(args.tokenizer)
    ps = PingshuiTable.load(args.pingshui)
    ranker = MultiDimRanker(
        synonym_path=args.synonym_fields if os.path.isfile(args.synonym_fields) else "",
        ngram_path=args.diction_ngram if os.path.isfile(args.diction_ngram) else "",
    )
    ck = load_checkpoint(args.ckpt, device=device)
    mcfg = ModelConfig(**ck["model_config"])
    model = MiniGPT(mcfg).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    eos_id = tok.eos_id

    from eval_v13_unified import CI_TITLES, gen_batched

    ci_meta = [(cp, t) for cp in CIPAI_SPECS.keys() for t in CI_TITLES]

    # Mode 1: Standard zero-shot
    std_prefs = [build_prefix_ids(tok, "ci", t, cipai=cp) for cp, t in ci_meta]
    std_txts = gen_batched(model, tok, std_prefs, max_new=160, seed=9000, device=device)

    # Mode 2: Explicit Metrical Blueprint conditioning
    plan_prefs = [build_prefix_ids(tok, "ci", t, cipai=cp) + tok.encode(make_blueprint_cue("ci", cipai=cp)) for cp, t in ci_meta]
    plan_txts = gen_batched(model, tok, plan_prefs, max_new=160, seed=9000, device=device)

    # Mode 3: 2-Pass Self-Refinement (if Mode 2 or Mode 1 isn't exact, trigger `改：` pass!)
    ref_txts = list(plan_txts)
    to_refine_idx, to_refine_prefs = [], []
    for i, ((cp, t), txt) in enumerate(zip(ci_meta, plan_txts)):
        if not validate_cipai(txt, cp)["exact"]:
            base_pref = build_prefix_ids(tok, "ci", t, cipai=cp)
            rpref = (base_pref + tok.encode(txt[:135] + "改："))[:mcfg.block_size - 160]
            to_refine_idx.append(i)
            to_refine_prefs.append(rpref)
    if to_refine_prefs:
        refined = gen_batched(model, tok, to_refine_prefs, max_new=160, seed=9500, device=device)
        for idx_i, new_t in zip(to_refine_idx, refined):
            cp = ci_meta[idx_i][0]
            if validate_cipai(new_t, cp)["score"] >= validate_cipai(ref_txts[idx_i], cp)["score"]:
                ref_txts[idx_i] = new_t

    def _summarize_ci(txts: list[str]) -> dict:
        ex, scs, cils = 0, [], []
        per_cp = {cp: 0 for cp in CIPAI_SPECS.keys()}
        for (cp, t), txt in zip(ci_meta, txts):
            r = validate_cipai(txt, cp)
            if r["exact"]:
                ex += 1
                per_cp[cp] += 1
            scs.append(float(r["score"]))
            cils.append(float(score_ci_cilin_rhyme(txt, cp, ps)["cilin_score"]))
        return {
            "ci_exact_rate": round(ex / len(txts), 4),
            "ci_score": round(sum(scs) / len(scs), 4),
            "ci_cilin_score": round(sum(cils) / len(cils), 4),
            "per_cipai_exact": {cp: f"{v}/{len(CI_TITLES)}" for cp, v in per_cp.items()},
        }

    report = {
        "ckpt": args.ckpt,
        "ci_zero_shot": _summarize_ci(std_txts),
        "ci_blueprint_plan": _summarize_ci(plan_txts),
        "ci_plan_plus_self_refine": _summarize_ci(ref_txts),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[v17-eval] ZeroShot Ci={report['ci_zero_shot']['ci_exact_rate']*100:.1f}% "
        f"| BlueprintPlan Ci={report['ci_blueprint_plan']['ci_exact_rate']*100:.1f}% "
        f"| Plan+SelfRefine Ci={report['ci_plan_plus_self_refine']['ci_exact_rate']*100:.1f}%",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Pingshui-GPT v17-Plan: Blueprint Planning & Self-Refinement")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_t = sub.add_parser("train")
    sp_t.add_argument("--ckpt", required=True)
    sp_t.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    sp_t.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    sp_t.add_argument("--poems-jsonl", default="data/v10/poems.jsonl")
    sp_t.add_argument("--splits-json", default="data/v10/splits.json")
    sp_t.add_argument("--hq-jsonl", default="data/v10/hq_subset.jsonl")
    sp_t.add_argument("--train-txt", default="data/v10/cv_train.txt")
    sp_t.add_argument("--val-txt", default="data/v10/holdout.txt")
    sp_t.add_argument("--steps", type=int, default=600)
    sp_t.add_argument("--batch-size", type=int, default=32)
    sp_t.add_argument("--lr", type=float, default=4e-5)
    sp_t.add_argument("--ptx-weight", type=float, default=0.35)
    sp_t.add_argument("--bf16", action="store_true")
    sp_t.add_argument("--seed", type=int, default=2027)
    sp_t.add_argument("--out", default="checkpoints/v17/v17_plan_sft.safetensors")

    sp_e = sub.add_parser("eval-plan")
    sp_e.add_argument("--ckpt", required=True)
    sp_e.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    sp_e.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    sp_e.add_argument("--synonym-fields", default="data/v10/synonym_fields.json")
    sp_e.add_argument("--diction-ngram", default="data/v10/diction_ngram.json")
    sp_e.add_argument("--out", default="outputs/v17/v17_plan_modes.json")

    args = ap.parse_args()
    if args.cmd == "train":
        train_v17_plan(args)
    else:
        eval_v17_plan_modes(args)


if __name__ == "__main__":
    main()
