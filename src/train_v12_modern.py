#!/usr/bin/env python3
"""Pingshui-GPT v12-Modern: From-scratch ~100M Modern Transformer Pretraining + WSD HQ Annealing.

Modern architecture & training stack (100% compatible with MiniGPT / SafeTensors / DPO / GRPO):
  - RoPE + RMSNorm + SwiGLU + QK-Norm + Grouped-Query Attention (GQA 16Q:4KV)
  - Hybrid Muon (Newton-Schulz 5-step orthogonalized momentum on 2D hidden matrices) + AdamW
  - PaLM/Gemma Logit Z-Loss (1e-4) + Label Smoothing (0.05) + Strong Regularization (dropout=0.16)
  - Two-phase WSD (Warmup-Stable-Decay) curriculum:
      Phase 1: Full 320k poetry corpus (Tang/Song Shi + Song Ci + Gushi) with best-holdout guard
      Phase 2: Smooth cosine annealing on 70% strict-prosody HQ subset + 30% full corpus (keeps Ci)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from checkpoint import save_safetensors
from config import ModelConfig, pick_device
from data_v10 import load_jsonl
from model import MiniGPT
from tokenizer import CharTokenizer


PRESETS: dict[str, dict] = {
    "v12_modern_100m": dict(
        block_size=384, n_layer=18, n_head=16, n_kv_head=4, n_embd=704,
        dropout=0.16, bias=False, use_rope=True, use_rmsnorm=True,
        use_swiglu=True, use_qk_norm=True, coh_pool="last",
    ),
    "v12_modern_60m": dict(
        block_size=384, n_layer=14, n_head=12, n_kv_head=4, n_embd=576,
        dropout=0.14, bias=False, use_rope=True, use_rmsnorm=True,
        use_swiglu=True, use_qk_norm=True, coh_pool="last",
    ),
}


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization in bf16.

    Adapted from KellerJordan/Muon (MIT License, Copyright (c) 2024 Keller Jordan;
    https://github.com/KellerJordan/Muon). See THIRD_PARTY_NOTICES.md.
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon optimizer for 2D hidden Transformer weight matrices."""

    def __init__(self, params, lr: float = 0.015, momentum: float = 0.95,
                 weight_decay: float = 0.05, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(beta).add_(g)
                # Nesterov lookahead
                g_nesterov = g.add(buf, alpha=beta)
                u = zeropower_via_newtonschulz5(g_nesterov, steps=ns_steps)
                # Aspect-ratio scaling (Moonlight / Kimi-K2 convention)
                scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr * scale)
        return loss


def encode_file_to_tensor(path: str, tok: CharTokenizer) -> torch.Tensor:
    text = Path(path).read_text(encoding="utf-8")
    ids = tok.encode(text)
    return torch.tensor(ids, dtype=torch.int32)


def encode_hq_jsonl_to_tensor(path: str, tok: CharTokenizer) -> torch.Tensor:
    poems = load_jsonl(path)
    chunks: list[int] = []
    for p in poems:
        chunks.extend(tok.encode(p.wrapped))
    return torch.tensor(chunks, dtype=torch.int32)


def sample_batch(stream: torch.Tensor, block_size: int, batch_size: int, device: str):
    n = stream.size(0) - block_size - 1
    ix = torch.randint(0, n, (batch_size,))
    offsets = torch.arange(block_size + 1)
    idx = stream[ix[:, None] + offsets[None, :]].to(device=device, dtype=torch.long, non_blocking=True)
    return idx[:, :-1].contiguous(), idx[:, 1:].contiguous()


@torch.no_grad()
def eval_holdout(model: MiniGPT, val_stream: torch.Tensor, block_size: int,
                 batch_size: int, eval_iters: int, device: str, use_bf16: bool) -> float:
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = sample_batch(val_stream, block_size, batch_size, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device == "cuda"):
            _, loss = model(x, y, label_smoothing=0.0)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def wsd_lr_mult(step: int, total_steps: int, warmup_steps: int, decay_ratio: float = 0.25,
                min_mult: float = 0.08) -> float:
    if step < warmup_steps:
        return max(1e-3, (step + 1) / max(warmup_steps, 1))
    decay_start = int(total_steps * (1.0 - decay_ratio))
    if step < decay_start:
        return 1.0
    prog = (step - decay_start) / max(total_steps - decay_start, 1)
    prog = min(max(prog, 0.0), 1.0)
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * prog))


def build_hybrid_optimizers(model: MiniGPT, muon_lr: float, adam_lr: float,
                            muon_wd: float, adam_wd: float):
    muon_params, adam_decay, adam_nodecay = [], [], []
    seen_ids = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if p.ndim == 2 and name.startswith("blocks."):
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)
    opt_muon = Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=muon_wd)
    opt_adam = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": adam_wd},
            {"params": adam_nodecay, "weight_decay": 0.0},
        ],
        lr=adam_lr, betas=(0.9, 0.95), fused=torch.cuda.is_available(),
    )
    return opt_muon, opt_adam


def main() -> None:
    ap = argparse.ArgumentParser(description="Pingshui-GPT v12-Modern Pretraining + WSD Annealing")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="v12_modern_100m")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    ap.add_argument("--train-txt", default="data/v10/cv_train.txt")
    ap.add_argument("--val-txt", default="data/v10/holdout.txt")
    ap.add_argument("--hq-jsonl", default="data/v10/hq_subset.jsonl")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--pretrain-steps", type=int, default=1200)
    ap.add_argument("--anneal-steps", type=int, default=400)
    ap.add_argument("--eval-interval", type=int, default=100)
    ap.add_argument("--eval-iters", type=int, default=32)
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--adam-lr", type=float, default=6e-4)
    ap.add_argument("--z-loss", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--out-dir", default="checkpoints/v12")
    ap.add_argument("--metrics-out", default="outputs/v12/v12_pretrain_metrics.json")
    args = ap.parse_args()

    device = pick_device()
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")

    tok = CharTokenizer.load(args.tokenizer)
    mcfg = ModelConfig(**{**asdict(ModelConfig()), **PRESETS[args.preset], "vocab_size": tok.vocab_size})
    raw_model = MiniGPT(mcfg).to(device)
    n_params = raw_model.num_params()
    print(f"[v12] preset={args.preset} params={n_params/1e6:.2f}M config={asdict(mcfg)}", flush=True)

    t_data = time.time()
    train_stream = encode_file_to_tensor(args.train_txt, tok)
    val_stream = encode_file_to_tensor(args.val_txt, tok)
    hq_stream = encode_hq_jsonl_to_tensor(args.hq_jsonl, tok) if os.path.isfile(args.hq_jsonl) else None
    print(
        f"[v12] loaded streams in {time.time()-t_data:.1f}s: "
        f"train={train_stream.numel()/1e6:.2f}M tok, val={val_stream.numel()/1e6:.2f}M tok, "
        f"hq={(hq_stream.numel()/1e6 if hq_stream is not None else 0):.2f}M tok",
        flush=True,
    )

    model = torch.compile(raw_model) if (args.compile and device == "cuda") else raw_model
    opt_muon, opt_adam = build_hybrid_optimizers(raw_model, args.muon_lr, args.adam_lr, muon_wd=0.05, adam_wd=0.12)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    base_out = os.path.join(args.out_dir, f"{args.preset}_base.safetensors")
    hq_out = os.path.join(args.out_dir, f"{args.preset}_hq.safetensors")

    use_bf16 = device == "cuda"
    best_val = float("inf")
    best_state = None
    history = []
    t0 = time.time()

    # ---------- Phase 1: Full-corpus WSD Pretraining ----------
    warmup = min(100, args.pretrain_steps // 10)
    print(f"=== Phase 1: Full-corpus WSD Pretraining ({args.pretrain_steps} steps, bs={args.batch_size}, block={mcfg.block_size}) ===", flush=True)
    model.train()
    for step in range(1, args.pretrain_steps + 1):
        mult = wsd_lr_mult(step - 1, args.pretrain_steps, warmup_steps=warmup, decay_ratio=0.25, min_mult=0.10)
        for pg in opt_muon.param_groups:
            pg["lr"] = args.muon_lr * mult
        for pg in opt_adam.param_groups:
            pg["lr"] = args.adam_lr * mult

        x, y = sample_batch(train_stream, mcfg.block_size, args.batch_size, device)
        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits, ce_loss = model(x, y, label_smoothing=args.label_smoothing)
            if args.z_loss > 0:
                z = torch.logsumexp(logits.float(), dim=-1).square().mean()
                loss = ce_loss + args.z_loss * z
            else:
                loss = ce_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt_muon.step()
        opt_adam.step()

        if step % args.eval_interval == 0 or step == args.pretrain_steps:
            val_loss = eval_holdout(model, val_stream, mcfg.block_size, args.batch_size // 2, args.eval_iters, device, use_bf16)
            val_ppl = math.exp(min(val_loss, 20.0))
            improved = val_loss < best_val
            if improved:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
            tok_seen = step * args.batch_size * mcfg.block_size
            print(
                f"[p1] step {step:4d}/{args.pretrain_steps} | train={ce_loss.item():.4f} | "
                f"val={val_loss:.4f} (ppl={val_ppl:.2f}){' *BEST*' if improved else ''} | "
                f"lr_m={mult:.2f} | tok={tok_seen/1e6:.1f}M | t={time.time()-t0:.1f}s",
                flush=True,
            )
            history.append({"phase": 1, "step": step, "train_loss": round(float(ce_loss.item()), 4), "val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 2)})

    if best_state is not None:
        raw_model.load_state_dict(best_state)
    save_safetensors(
        raw_model.state_dict(),
        base_out,
        metadata={
            "model_config": json.dumps(asdict(mcfg), ensure_ascii=False),
            "vocab_size": str(tok.vocab_size),
            "val_loss": f"{best_val:.6f}",
            "stage": "v12_pretrain",
        },
    )
    print(f"[p1] saved best base ckpt (val={best_val:.4f}, ppl={math.exp(best_val):.2f}) -> {base_out}", flush=True)

    # ---------- Phase 2: HQ + Song-Ci Mixed Cosine Annealing + Weight EMA ----------
    best_hq_val = best_val
    best_hq_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    if hq_stream is not None and args.anneal_steps > 0:
        print(f"=== Phase 2: HQ + Full-Corpus Mixed Cosine Annealing + EMA ({args.anneal_steps} steps, 70% HQ / 30% Full) ===", flush=True)
        opt_muon2, opt_adam2 = build_hybrid_optimizers(raw_model, args.muon_lr * 0.25, args.adam_lr * 0.25, muon_wd=0.05, adam_wd=0.10)
        ema_state = {k: v.detach().float().clone() for k, v in raw_model.state_dict().items()}
        ema_decay = 0.99
        hq_bs = int(args.batch_size * 0.7)
        full_bs = args.batch_size - hq_bs
        model.train()
        for step in range(1, args.anneal_steps + 1):
            prog = (step - 1) / max(args.anneal_steps, 1)
            mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_muon2.param_groups:
                pg["lr"] = args.muon_lr * 0.25 * mult
            for pg in opt_adam2.param_groups:
                pg["lr"] = args.adam_lr * 0.25 * mult

            xh, yh = sample_batch(hq_stream, mcfg.block_size, hq_bs, device)
            xf, yf = sample_batch(train_stream, mcfg.block_size, full_bs, device)
            x = torch.cat([xh, xf], dim=0)
            y = torch.cat([yh, yf], dim=0)

            opt_muon2.zero_grad(set_to_none=True)
            opt_adam2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, ce_loss = model(x, y, label_smoothing=0.02)
                loss = ce_loss + (args.z_loss * torch.logsumexp(logits.float(), dim=-1).square().mean() if args.z_loss > 0 else 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt_muon2.step()
            opt_adam2.step()

            with torch.no_grad():
                for k, v in raw_model.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].mul_(ema_decay).add_(v.detach().float(), alpha=1.0 - ema_decay)
                    else:
                        ema_state[k].copy_(v.detach())

            if step % max(50, args.eval_interval // 2) == 0 or step == args.anneal_steps:
                val_loss = eval_holdout(model, val_stream, mcfg.block_size, args.batch_size // 2, args.eval_iters, device, use_bf16)
                val_ppl = math.exp(min(val_loss, 20.0))
                improved = val_loss <= best_hq_val + 0.02
                if val_loss < best_hq_val:
                    best_hq_val = val_loss
                if improved:
                    best_hq_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                print(
                    f"[p2] step {step:4d}/{args.anneal_steps} | train={ce_loss.item():.4f} | "
                    f"val={val_loss:.4f} (ppl={val_ppl:.2f}) | lr_m={mult:.2f} | t={time.time()-t0:.1f}s",
                    flush=True,
                )
                history.append({"phase": 2, "step": step, "train_loss": round(float(ce_loss.item()), 4), "val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 2)})

        # Compare EMA weights vs best raw annealed weights on holdout.txt and pick the winner
        raw_model.load_state_dict({k: v.to(dtype=raw_model.state_dict()[k].dtype) for k, v in ema_state.items()})
        ema_val = eval_holdout(model, val_stream, mcfg.block_size, args.batch_size // 2, args.eval_iters, device, use_bf16)
        print(f"[p2] EMA holdout val={ema_val:.4f} (ppl={math.exp(min(ema_val, 20.0)):.2f}) vs best_raw={best_hq_val:.4f}", flush=True)
        if ema_val <= best_hq_val + 0.02:
            best_hq_val = min(best_hq_val, ema_val)
            best_hq_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        raw_model.load_state_dict(best_hq_state)

    save_safetensors(
        raw_model.state_dict(),
        hq_out,
        metadata={
            "model_config": json.dumps(asdict(mcfg), ensure_ascii=False),
            "vocab_size": str(tok.vocab_size),
            "base_val_loss": f"{best_val:.6f}",
            "hq_val_loss": f"{best_hq_val:.6f}",
            "stage": "v12_hq",
        },
    )
    summary = {
        "preset": args.preset,
        "params": n_params,
        "base_val_loss": round(best_val, 4),
        "base_val_ppl": round(math.exp(min(best_val, 20.0)), 2),
        "hq_val_loss": round(best_hq_val, 4),
        "hq_val_ppl": round(math.exp(min(best_hq_val, 20.0)), 2),
        "elapsed_sec": round(time.time() - t0, 1),
        "base_ckpt": base_out,
        "hq_ckpt": hq_out,
        "history": history,
    }
    Path(args.metrics_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] v12-Modern complete -> {hq_out} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
