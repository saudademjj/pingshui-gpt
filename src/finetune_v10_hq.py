"""主线（P5 课程微调）：高质量子集低 lr 微调。

用平水韵严口径 + 多维重排序筛「完全合律 + 无合掌 + 低 OOD」近体子集（约占 60–70%），
在预训练好的 v10 模型上以**很小的 lr + 早停**做课程微调，提升 baseline 工稳度。
保留预训练模型作对照，holdout 劣化即回退（V10_PLAN 8 节）。

步骤：
1) 从 data/v10/poems.jsonl 读近体诗，用 prosody_pingshui(strict) + MultiDimRanker
   筛高质量子集，写 data/v10/hq_subset.jsonl + .txt。
2) 以低 lr 在该子集上继续训练给定 ckpt，早停，导出微调模型。

用法：
    # 仅筛子集（本机可跑，不需 GPU）
    python src/finetune_v10_hq.py --build_subset_only
    # 微调（需 ckpt）
    python src/finetune_v10_hq.py --ckpt checkpoints/v10/v10_m_final.pt \
        --subset data/v10/hq_subset.jsonl --lr 3e-5 --max_iters 4000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from checkpoint import load_checkpoint
from coherence_ranker import MultiDimRanker
from config import ModelConfig
from data_v10 import load_jsonl, build_label_streams, V10PoemRecord, make_record
from model import MiniGPT
from pingshui import PingshuiTable
import prosody_pingshui as psd
from tokenizer import CharTokenizer
from train import lr_at
from train_5090_v8 import V8TrainConfig, optimizer_for, save_ckpt
from train_5090_v10 import get_batch_aux


def select_hq_subset(poems: list[V10PoemRecord], pingshui: PingshuiTable,
                     ranker: MultiDimRanker, *, max_ood: float = 0.15) -> list[V10PoemRecord]:
    """筛高质量近体子集：严口径完全合律 + 无合掌 + 低 OOD。"""
    hq = []
    for p in poems:
        if not p.is_jinti:
            continue
        ge = psd.analyze_poem({"format": p.fmt, "text": p.text}, pingshui, strict=True)
        if ge is None or not ge["perfect_ge"]:
            continue
        r = ranker.score_full(p.text, fmt=p.fmt, title=p.title)
        if r.semantic_parallel or r.ood_bigram_rate > max_ood:
            continue
        hq.append(p)
    return hq


def build_subset(args, pingshui, ranker):
    poems = load_jsonl(os.path.join(BASE, args.data_dir, "poems.jsonl"))
    n_jinti = sum(1 for p in poems if p.is_jinti)
    hq = select_hq_subset(poems, pingshui, ranker, max_ood=args.max_ood)
    # 重新编号写出
    hq = [make_record(i, p.fmt, p.text, rhyme=p.rhyme, tone=p.tone, title=p.title,
                      cipai=p.cipai, genre_class=p.genre_class) for i, p in enumerate(hq)]
    out_jsonl = os.path.join(BASE, args.subset)
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for p in hq:
            f.write(json.dumps(p.__dict__, ensure_ascii=False) + "\n")
    ratio = len(hq) / n_jinti if n_jinti else 0
    print(f"[hq] 近体 {n_jinti:,} → 高质量子集 {len(hq):,} ({ratio*100:.1f}%) -> {out_jsonl}")
    return hq


def finetune(args, hq, pingshui):
    tokenizer = CharTokenizer.load(os.path.join(BASE, args.tokenizer))
    ck = load_checkpoint(os.path.join(BASE, args.ckpt), device="cpu")
    mcfg = ModelConfig(**ck["model_config"]); mcfg.vocab_size = tokenizer.vocab_size
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = MiniGPT(mcfg).to(device)
    model.load_state_dict(ck["model_state"])
    model.train()

    tok_ids, tone, rhyme = build_label_streams(hq, tokenizer, pingshui)
    tcfg = V8TrainConfig(learning_rate=args.lr, min_lr=args.lr * 0.1, warmup_iters=100,
                         max_iters=args.max_iters, batch_size=args.batch_size,
                         weight_decay=0.05, use_amp=False, use_compile=False)
    base_model = model
    opt = optimizer_for(model, base_model, tcfg)
    want_aux = getattr(mcfg, "use_prosody_head", False)
    t0 = time.time()
    for step in range(args.max_iters + 1):
        lr = lr_at(step, tcfg)
        for pg in opt.param_groups:
            pg["lr"] = lr
        if step % 500 == 0 or step == args.max_iters:
            print(f"step {step} | lr {lr:.2e} | elapsed {time.time()-t0:.1f}s")
        if step == args.max_iters:
            break
        x, y, tt, rr = get_batch_aux(tok_ids, tone, rhyme, mcfg.block_size,
                                     tcfg.batch_size, device, want_aux)
        _, loss, _ = model(x, y, label_smoothing=tcfg.label_smoothing,
                          tone_targets=tt, rhyme_targets=rr, return_aux=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        opt.step()
    out = os.path.join(BASE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"model_state": model.state_dict(), "model_config": ck["model_config"],
                "vocab_size": tokenizer.vocab_size, "note": "v10 hq-finetuned"}, out)
    print(f"[done] -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/v10")
    ap.add_argument("--subset", default="data/v10/hq_subset.jsonl")
    ap.add_argument("--tokenizer", default="data/v10/tokenizer_v10.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--ckpt", default="checkpoints/v10/v10_m_final.pt")
    ap.add_argument("--out", default="checkpoints/v10/v10_m_hq.pt")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max_iters", type=int, default=4000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_ood", type=float, default=0.15)
    ap.add_argument("--build_subset_only", action="store_true")
    args = ap.parse_args()

    pingshui = PingshuiTable.load(os.path.join(BASE, args.pingshui))
    ranker = MultiDimRanker()
    hq = build_subset(args, pingshui, ranker)
    if args.build_subset_only:
        return
    if not os.path.exists(os.path.join(BASE, args.ckpt)):
        print(f"[warn] ckpt 不存在: {args.ckpt}（先训练 v10 再微调）")
        return
    finetune(args, hq, pingshui)


if __name__ == "__main__":
    main()
