"""mini-GPT v10 training entry（容量梯度 H + 格律辅助损失 A）。

v10 = v9（格式+韵部+平仄谱+标题）+ 语料扩容（多体裁）+ 容量随数据升级 + 可选格律辅助损失。
- 架构（model.py）主干不变；A 主线仅追加可选「句末平仄/韵部」辅助投影头（use_prosody_head）。
- 数据来自 prepare_data_v10.py 产出的 data/v10/*；辅助标签由 data_v10.build_label_streams 生成。
- 工程设施沿用 v9：AdamW + warmup + 余弦 + 早停 + bf16 AMP + torch.compile + 完整日志。

容量梯度（V10_PLAN 3，数据上千万字后用 CV 选优）：
    v10_s  8/8/384  block192   ~18M   下限对照
    v10_m 12/12/512 block256   ~40M   主力候选
    v10_l 16/16/640 block320   ~80M   上限探索（防过拟合观察）

示例：
    python src/train_5090_v10.py --variant v10_m --fold 0 --aux_loss
    python src/train_5090_v10.py --variant v10_m --fold final --max_iters 30000 --aux_loss
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, replace
from typing import Any

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, device_info, ensure_dirs
from format_poem import pretty
from model import MiniGPT
from pingshui import PingshuiTable
from tokenizer import (
    BOS_TOKEN, EOS_TOKEN, FMT_ALL_TOKEN_MAP, RHYME_TOKEN_MAP, TONE_TOKEN_MAP,
    CharTokenizer,
)
from train import lr_at, plot_losses
from train_5090_v8 import (
    V8TrainConfig as V10TrainConfig,
    append_log, optimizer_for, save_ckpt,
)
from data_v10 import load_jsonl, build_label_streams


# 容量梯度候选（H 主线）。block/层/头/维 按「数据喂得饱更大模型」逐档放大；
# batch 调大以吃满 RTX Pro 6000 96GB（bf16 + AdamW + torch.compile），单 job 目标 60–85GB；
# 以 holdout 为准选优，劣化即回退 v10_m/v10_s。tokens/param 见 V10_NOTES。
# 注：n_embd 必须能被 n_head 整除且 head_dim 为偶数（RoPE 要求）。
# max_iters 按「CV 折 train≈1609 万 token」反推：目标约 15 epoch 量 + 早停（patience=12），
# 避免几十 epoch 过拟合且浪费时间（eval_interval≈每 1 epoch 评一次）。
VARIANTS: dict[str, dict[str, Any]] = {
    "v10_s": {
        "model": dict(block_size=192, n_layer=8, n_head=8, n_embd=384, dropout=0.12,
                      use_swiglu=True, use_qk_norm=True, coh_pool="last"),
        "train": dict(batch_size=1024, learning_rate=8e-4, min_lr=8e-5,
                      weight_decay=0.10, label_smoothing=0.05, max_iters=1500,
                      warmup_iters=150, eval_interval=100, eval_iters=40),
        "note": "下限对照（~18.5M SwiGLU+QKNorm，tok/param≈1.21）",
    },
    "v10_sm": {
        "model": dict(block_size=256, n_layer=10, n_head=8, n_embd=448, dropout=0.12,
                      use_swiglu=True, use_qk_norm=True, coh_pool="last"),
        "train": dict(batch_size=768, learning_rate=7e-4, min_lr=7e-5,
                      weight_decay=0.10, label_smoothing=0.05, max_iters=1400,
                      warmup_iters=140, eval_interval=100, eval_iters=40),
        "note": "甜蜜点候选（~28M SwiGLU+QKNorm，block256，tok/param≈0.80）",
    },
    "v10_m": {
        "model": dict(block_size=384, n_layer=12, n_head=12, n_embd=528, dropout=0.12,
                      use_swiglu=True, use_qk_norm=True, coh_pool="last"),
        "train": dict(batch_size=768, learning_rate=6e-4, min_lr=6e-5,
                      weight_decay=0.10, label_smoothing=0.05, max_iters=1300,
                      warmup_iters=130, eval_interval=80, eval_iters=40),
        "note": "主力候选（~46M SwiGLU+QKNorm / block384 覆盖长调词）",
    },
    "v10_l": {
        "model": dict(block_size=384, n_layer=16, n_head=16, n_embd=640, dropout=0.12,
                      use_swiglu=True, use_qk_norm=True, coh_pool="last"),
        "train": dict(batch_size=512, learning_rate=5e-4, min_lr=5e-5,
                      weight_decay=0.12, label_smoothing=0.05, max_iters=1500,
                      warmup_iters=150, eval_interval=100, eval_iters=40),
        "note": "上限探索（~86M SwiGLU+QKNorm，防过拟合观察）",
    },
    "v10_xl": {
        "model": dict(block_size=384, n_layer=20, n_head=20, n_embd=800, dropout=0.15,
                      use_swiglu=True, use_qk_norm=True, coh_pool="last"),
        "train": dict(batch_size=384, learning_rate=4e-4, min_lr=4e-5,
                      weight_decay=0.15, label_smoothing=0.05, max_iters=2000,
                      warmup_iters=200, eval_interval=120, eval_iters=40),
        "note": "过拟合上限对照（~163M SwiGLU+QKNorm，预期 holdout 劣化）",
    },
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="v10_m")
    ap.add_argument("--fold", default="0", help="0-4 for CV folds, or final")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_iters", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--eval_interval", type=int, default=None)
    ap.add_argument("--eval_iters", type=int, default=None)
    ap.add_argument("--data_dir", default="data/v10")
    ap.add_argument("--tokenizer", default="data/v10/tokenizer_v10.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--out_dir", default="checkpoints/v10")
    ap.add_argument("--metrics_dir", default="outputs/v10")
    ap.add_argument("--figures_dir", default="outputs/v10/curves")
    # A 主线：格律辅助损失
    ap.add_argument("--aux_loss", action="store_true", help="启用句末平仄/韵部辅助损失头")
    ap.add_argument("--lambda_tone", type=float, default=0.1)
    ap.add_argument("--lambda_rhyme", type=float, default=0.1)
    ap.add_argument("--grad_checkpoint", dest="grad_checkpoint",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="梯度检查点（算力换显存）；默认大模型 v10_xl 自动开启")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no_early_stop", action="store_true")
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--compile", dest="use_compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--amp", dest="use_amp", action=argparse.BooleanOptionalAction, default=True)
    return ap.parse_args()


def run_name(variant: str, fold: str) -> str:
    return f"{variant}_fold{fold}" if fold != "final" else f"{variant}_final"


def build_configs(args) -> tuple[ModelConfig, V10TrainConfig, dict[str, str]]:
    spec = VARIANTS[args.variant]
    mcfg = ModelConfig(**{**asdict(ModelConfig()), **spec["model"]})
    if args.aux_loss:
        mcfg.use_prosody_head = True
    # 梯度检查点：显式指定优先；否则大模型(v10_l/xl)默认开启以稳吃 96GB 不 OOM
    if args.grad_checkpoint is not None:
        mcfg.grad_checkpoint = args.grad_checkpoint
    else:
        mcfg.grad_checkpoint = args.variant in ("v10_l", "v10_xl")
    tcfg = V10TrainConfig()
    for key, value in spec["train"].items():
        tcfg = replace(tcfg, **{key: value})
    tcfg = replace(
        tcfg, seed=args.seed, use_amp=args.use_amp, use_compile=args.use_compile,
        early_stop_patience=(10**9 if args.no_early_stop or args.fold == "final"
                             else tcfg.early_stop_patience),
    )
    for attr in ("max_iters", "batch_size", "eval_interval", "eval_iters"):
        v = getattr(args, attr)
        if v is not None:
            tcfg = replace(tcfg, **{attr: v})

    name = run_name(args.variant, args.fold)
    if args.fold == "final":
        train_jsonl = os.path.join(args.data_dir, "poems.jsonl")  # final 用全 cv（见下，按 split 过滤）
        val_path = None
    else:
        val_path = os.path.join(args.data_dir, f"fold{int(args.fold)}_val.txt")
    paths = {
        "name": name,
        "val_path": val_path or "",
        "tokenizer_path": args.tokenizer,
        "ckpt_path": os.path.join(args.out_dir, f"{name}.pt"),
        "metrics_path": os.path.join(args.metrics_dir, f"{name}_metrics.json"),
        "config_path": os.path.join(args.metrics_dir, "configs", f"{name}_config.json"),
        "log_path": os.path.join(args.metrics_dir, "logs", f"{name}.jsonl"),
        "loss_curve_path": os.path.join(args.figures_dir, f"loss_curve_{name}.png"),
        "samples_path": os.path.join(args.metrics_dir, "samples", f"{name}.txt"),
    }
    tcfg = replace(
        tcfg, val_path=val_path,
        ckpt_path=paths["ckpt_path"], metrics_path=paths["metrics_path"],
        log_path=paths["log_path"], loss_curve_path=paths["loss_curve_path"],
        samples_path=paths["samples_path"],
    )
    return mcfg, tcfg, paths


def _split_poems_for(args, fold: str):
    """按 splits.json 返回 (train_poems, val_poems)。fold=final 用全部 cv_ids。"""
    poems = load_jsonl(os.path.join(args.data_dir, "poems.jsonl"))
    by_id = {p.id: p for p in poems}
    with open(os.path.join(args.data_dir, "splits.json"), encoding="utf-8") as f:
        splits = json.load(f)
    if fold == "final":
        train_ids = splits["cv_ids"]
        val_ids = []
    else:
        f = next(x for x in splits["folds"] if x["fold"] == int(fold))
        train_ids, val_ids = f["train_ids"], f["val_ids"]
    tr = [by_id[i] for i in train_ids if i in by_id]
    va = [by_id[i] for i in val_ids if i in by_id]
    return tr, va


def get_batch_aux(tok_ids, tone, rhyme, block_size, batch_size, device, want_aux):
    high = len(tok_ids) - block_size - 1
    if high <= 0:
        raise ValueError(f"语料过短 len={len(tok_ids)} block={block_size}")
    ix = torch.randint(0, high, (batch_size,))
    x = torch.stack([tok_ids[i:i + block_size] for i in ix]).to(device)
    y = torch.stack([tok_ids[i + 1:i + 1 + block_size] for i in ix]).to(device)
    if not want_aux:
        return x, y, None, None
    # 辅助标签对齐到「目标位置 y」：预测下一字时，下一字若是句末则带标签
    tt = torch.stack([tone[i + 1:i + 1 + block_size] for i in ix]).to(device)
    rr = torch.stack([rhyme[i + 1:i + 1 + block_size] for i in ix]).to(device)
    return x, y, tt, rr


@torch.no_grad()
def estimate_val(model, val_tok, mcfg, tcfg):
    if val_tok is None or len(val_tok) <= mcfg.block_size + 1:
        return None
    model.eval()
    losses = []
    for _ in range(tcfg.eval_iters):
        x, y, _, _ = get_batch_aux(val_tok, None, None, mcfg.block_size,
                                   tcfg.batch_size, tcfg.device, False)
        _, loss = model(x, y)
        losses.append(float(loss))
    model.train()
    return sum(losses) / len(losses)


def main():
    args = parse_args()
    mcfg, tcfg, paths = build_configs(args)

    torch.set_num_threads(tcfg.num_threads)
    torch.manual_seed(tcfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tcfg.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    ensure_dirs(tcfg.ckpt_path, tcfg.metrics_path, tcfg.log_path, tcfg.loss_curve_path, tcfg.samples_path)
    os.makedirs(os.path.dirname(paths["config_path"]), exist_ok=True)

    tokenizer = CharTokenizer.load(paths["tokenizer_path"])
    mcfg.vocab_size = tokenizer.vocab_size
    os.makedirs(os.path.dirname(tcfg.ckpt_path), exist_ok=True)
    shutil.copyfile(paths["tokenizer_path"], os.path.join("checkpoints", "tokenizer_v10.json"))

    pingshui = PingshuiTable.load(args.pingshui)
    tr_poems, va_poems = _split_poems_for(args, args.fold)
    print(f"[data] train poems={len(tr_poems):,} val poems={len(va_poems):,}")
    tok_ids, tone, rhyme = build_label_streams(tr_poems, tokenizer, pingshui)
    val_tok = None
    if va_poems:
        val_tok, _, _ = build_label_streams(va_poems, tokenizer, pingshui)

    print("=" * 70)
    print(f"v10 run: {paths['name']} | {VARIANTS[args.variant]['note']}")
    print(f"Device: {device_info(tcfg.device)} | aux_loss={args.aux_loss} | "
          f"prosody_head={mcfg.use_prosody_head} | grad_ckpt={mcfg.grad_checkpoint}")
    print(f"Train tokens: {len(tok_ids):,}" + (f" | Val tokens: {len(val_tok):,}" if val_tok is not None else ""))
    print("=" * 70)

    model = MiniGPT(mcfg).to(tcfg.device)
    n_params = model.num_params()
    print(f"Model params: {n_params/1e6:.2f}M | vocab={tokenizer.vocab_size:,}")

    if tcfg.use_compile:
        try:
            model = torch.compile(model)
            print("[ok] torch.compile applied")
        except Exception as e:
            print(f"[warn] compile failed: {e}")
    base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    optimizer = optimizer_for(model, base_model, tcfg)

    config_snapshot = {
        "variant": args.variant, "fold": args.fold, "model": asdict(mcfg),
        "train": {k: v for k, v in asdict(tcfg).items() if not k.startswith("_")},
        "aux_loss": args.aux_loss, "lambda_tone": args.lambda_tone,
        "lambda_rhyme": args.lambda_rhyme, "n_params": n_params,
    }
    with open(paths["config_path"], "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, ensure_ascii=False, indent=2)

    metrics = {"config": config_snapshot, "train_loss_step": [], "train_loss_value": [],
               "aux_tone_loss": [], "aux_rhyme_loss": [], "grad_norm": [], "iter_time_ms": [],
               "eval_step": [], "eval_val_loss": [], "lr_step": [], "lr_value": [],
               "best_val_loss": None}

    best_val = None
    no_improve = 0
    t_start = time.time()
    amp_dtype = torch.bfloat16 if tcfg.use_amp and tcfg.device == "cuda" else torch.float32

    for step in range(tcfg.max_iters + 1):
        lr = lr_at(step, tcfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        metrics["lr_step"].append(step)
        metrics["lr_value"].append(lr)

        if step % tcfg.eval_interval == 0 or step == tcfg.max_iters:
            val_loss = estimate_val(model, val_tok, mcfg, tcfg)
            metrics["eval_step"].append(step)
            if val_loss is not None:
                metrics["eval_val_loss"].append(val_loss)
            elapsed = time.time() - t_start
            print(f"step {step:5d} | lr {lr:.2e}"
                  + (f" | val {val_loss:.4f} | ppl {math.exp(min(20,val_loss)):.1f}" if val_loss is not None else "")
                  + f" | elapsed {elapsed:.1f}s")
            append_log(tcfg.log_path, {"step": step, "lr": lr, "val": val_loss, "elapsed_s": elapsed})

            should_save = val_loss is None or best_val is None or val_loss < best_val
            if val_loss is not None and (best_val is None or val_loss < best_val):
                best_val = val_loss
                metrics["best_val_loss"] = best_val
                no_improve = 0
            elif val_loss is not None:
                no_improve += 1
            if should_save:
                save_ckpt(tcfg.ckpt_path, model, optimizer, mcfg, tcfg, tokenizer,
                          step, best_val, args.variant, args.fold, paths)
            if val_loss is not None and no_improve >= tcfg.early_stop_patience:
                print(f"[early-stop] {no_improve} evals no improve")
                break

        if step == tcfg.max_iters:
            break

        t_step = time.time()
        x, y, tt, rr = get_batch_aux(tok_ids, tone, rhyme, mcfg.block_size,
                                     tcfg.batch_size, tcfg.device, args.aux_loss)
        if tcfg.use_amp and tcfg.device == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                _, loss, aux = model(x, y, label_smoothing=tcfg.label_smoothing,
                                     tone_targets=tt, rhyme_targets=rr,
                                     lambda_tone=args.lambda_tone, lambda_rhyme=args.lambda_rhyme,
                                     return_aux=True)
        else:
            _, loss, aux = model(x, y, label_smoothing=tcfg.label_smoothing,
                                 tone_targets=tt, rhyme_targets=rr,
                                 lambda_tone=args.lambda_tone, lambda_rhyme=args.lambda_rhyme,
                                 return_aux=True)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

        metrics["train_loss_step"].append(step)
        metrics["train_loss_value"].append(float(loss.detach()))
        if "tone_loss" in aux:
            metrics["aux_tone_loss"].append(float(aux["tone_loss"].detach()))
        if "rhyme_loss" in aux:
            metrics["aux_rhyme_loss"].append(float(aux["rhyme_loss"].detach()))
        metrics["grad_norm"].append(float(gnorm))
        metrics["iter_time_ms"].append((time.time() - t_step) * 1000.0)

    metrics["total_time_s"] = time.time() - t_start
    if args.fold == "final":
        save_ckpt(tcfg.ckpt_path, model, optimizer, mcfg, tcfg, tokenizer,
                  min(step, tcfg.max_iters), best_val, args.variant, args.fold, paths)
    with open(tcfg.metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    if metrics["eval_val_loss"]:
        plot_losses(metrics["eval_step"][:len(metrics["eval_val_loss"])],
                    metrics["eval_val_loss"], metrics["eval_val_loss"], tcfg.loss_curve_path)
    print(f"\n[done] best_val={best_val} ckpt={tcfg.ckpt_path}")


if __name__ == "__main__":
    main()
