#!/usr/bin/env python3
"""Pingshui-GPT v13-Frontier: From-scratch ~120M Frontier Transformer Pretraining + 3-Way WSD Annealing.

Upgrades over v12-Modern (100% pure PyTorch from scratch, compatible with MiniGPT & SafeTensors):
  1. Frontier Architecture (~120M backbone, 20L / 16Q:4KV GQA / 704D / ctx 384):
     - Gated-GQA (NeurIPS 2025 Best Paper, Qwen3-Next): element-wise sigmoid gate after SDPA
     - Value Residual Learning (ResFormer / modded-nanogpt): per-KV-head mix with Layer-0 V
     - Token-Identity x0 Residual Stream (modded-nanogpt): learnable per-layer (resid_λ, x0_λ)
     - Sandwich Pre+Post RMSNorm (Gemma-3 / DeepSeek-V3) + QK-Norm + Logit Soft-Capping (30.0)
     - DeepSeek-V3 Multi-Token Prediction (MTP depth=2 -> t+1, t+2, t+3 planning; stripped at inference)
     - Dense Pingshui Prosody Auxiliary Head (character tone + clause-end 30-rhyme supervision on GPU)
  2. Frontier Optimization:
     - Hybrid Cautious Muon (5-step Newton-Schulz + Moonlight scaling + Cautious Weight Decay) + Fused AdamW
     - Logit Z-Loss (5e-5) + Label Smoothing (0.04) + Weight EMA (0.992)
  3. Balanced Shi + Song Ci Curriculum:
     - Phase 1: Full 320k corpus (88%) + upsampled Song Ci (12%) -> prevents Ci starvation
     - Phase 2: 3-Way WSD Cosine Annealing (50% Strict HQ Shi + 25% Strict HQ Ci + 25% Full Corpus) + EMA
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
from pingshui import PingshuiTable
from prosody_inner import CIPAI_SPECS, validate_cipai
from tokenizer import CharTokenizer


PRESETS: dict[str, dict] = {
    "v13_frontier_120m": dict(
        block_size=384, n_layer=20, n_head=16, n_kv_head=4, n_embd=704,
        dropout=0.14, bias=False,
        use_rope=True, use_rmsnorm=True, use_swiglu=True, use_qk_norm=True,
        use_gated_attn=True, use_value_residual=True, use_x0_residual=True,
        use_post_norm=True, logit_softcap=30.0,
        mtp_depth=2, use_prosody_head=True, coh_pool="last",
    ),
    "v13_frontier_100m": dict(
        block_size=384, n_layer=18, n_head=16, n_kv_head=4, n_embd=704,
        dropout=0.14, bias=False,
        use_rope=True, use_rmsnorm=True, use_swiglu=True, use_qk_norm=True,
        use_gated_attn=True, use_value_residual=True, use_x0_residual=True,
        use_post_norm=True, logit_softcap=30.0,
        mtp_depth=2, use_prosody_head=True, coh_pool="last",
    ),
    "v14_diff_130m": dict(
        block_size=384, n_layer=18, n_head=12, n_kv_head=4, n_embd=768,
        dropout=0.18, drop_path=0.08, bias=False,
        use_rope=True, use_rmsnorm=True, use_swiglu=True, use_qk_norm=True,
        use_diff_attn=True, use_gated_attn=True, use_value_residual=True,
        use_x0_residual=True, use_post_norm=True, logit_softcap=30.0,
        mtp_depth=2, use_prosody_head=True, coh_pool="last",
    ),
    "v15_moe_200m": dict(
        block_size=384, n_layer=16, n_head=10, n_kv_head=2, n_embd=640,
        dropout=0.18, drop_path=0.08, bias=False,
        use_rope=True, use_rmsnorm=True, use_swiglu=True, use_qk_norm=True,
        use_gated_attn=True, use_value_residual=True, use_x0_residual=True,
        use_post_norm=True, logit_softcap=30.0,
        use_moe=True, n_shared_experts=2, n_routed_experts=8, moe_top_k=2,
        moe_expert_dim=448, moe_bias_lr=0.001,
        mtp_depth=2, use_prosody_head=True, coh_pool="last",
    ),
    "v16_mhc_engram_140m": dict(
        block_size=384, n_layer=18, n_head=12, n_kv_head=4, n_embd=768,
        dropout=0.18, drop_path=0.08, bias=False,
        use_rope=True, use_rmsnorm=True, use_swiglu=True, use_qk_norm=True,
        use_diff_attn=True, use_gated_attn=True, use_value_residual=True,
        use_x0_residual=True, use_post_norm=True, logit_softcap=30.0,
        use_mhc=True, mhc_streams=4,
        use_engram=True, engram_buckets=32768, engram_dim=128,
        mtp_depth=2, use_prosody_head=True, coh_pool="last",
        grad_checkpoint=True,
    ),
    "v20_apex_200m": dict(
        block_size=384, n_layer=16, n_head=10, n_kv_head=2, n_embd=640,
        dropout=0.18, drop_path=0.08, bias=False,
        use_rope=True, use_rmsnorm=True, use_swiglu=True, use_qk_norm=True,
        use_diff_attn=True, use_gated_attn=True, use_value_residual=True,
        use_x0_residual=True, use_post_norm=True, logit_softcap=30.0,
        use_moe=True, n_shared_experts=2, n_routed_experts=8, moe_top_k=2,
        moe_expert_dim=448, moe_bias_lr=0.001,
        use_engram=True, engram_buckets=32768, engram_dim=128,
        mtp_depth=2, use_prosody_head=True, coh_pool="last",
    ),
    "v20_apex_ultra": dict(
        block_size=384, n_layer=16, n_head=10, n_kv_head=2, n_embd=640,
        dropout=0.18, drop_path=0.08, bias=False,
        use_rope=True, use_rmsnorm=True, use_swiglu=True, use_qk_norm=True,
        use_diff_attn=True, use_gated_attn=True, use_value_residual=True,
        use_x0_residual=True, use_post_norm=True, logit_softcap=30.0,
        use_moe=True, n_shared_experts=2, n_routed_experts=8, moe_top_k=2,
        moe_expert_dim=448, moe_bias_lr=0.001,
        use_mhc=True, mhc_streams=4,
        use_engram=True, engram_buckets=32768, engram_dim=128,
        mtp_depth=2, use_prosody_head=True, coh_pool="last",
        grad_checkpoint=True,
    ),
}


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization in bf16 (KellerJordan/Muon)."""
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


class CautiousMuon(torch.optim.Optimizer):
    """Muon with Nesterov orthogonalized updates, Moonlight scaling, and Cautious Weight Decay."""

    def __init__(self, params, lr: float = 0.018, momentum: float = 0.95,
                 weight_decay: float = 0.05, ns_steps: int = 5, cautious_wd: bool = True):
        defaults = dict(
            lr=lr, momentum=momentum, weight_decay=weight_decay,
            ns_steps=ns_steps, cautious_wd=cautious_wd,
        )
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
            cautious_wd = group["cautious_wd"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(beta).add_(g)
                g_nesterov = g.add(buf, alpha=beta)
                if p.ndim == 3:
                    # Per-expert 2D Newton-Schulz orthogonalization for 3D MoE tensors (E, M, N)
                    u = torch.stack([zeropower_via_newtonschulz5(g_nesterov[e], steps=ns_steps) for e in range(p.size(0))], dim=0)
                    scale = math.sqrt(max(1.0, p.size(1) / p.size(2)))
                else:
                    u = zeropower_via_newtonschulz5(g_nesterov, steps=ns_steps)
                    scale = math.sqrt(max(1.0, p.size(0) / p.size(1)))
                if wd > 0:
                    if cautious_wd:
                        # Cautious Weight Decay: only decay where update & weight share sign
                        mask = (u * p >= 0).to(p.dtype)
                        p.add_(p * mask, alpha=-lr * wd)
                    else:
                        p.mul_(1.0 - lr * wd)
                p.add_(u, alpha=-lr * scale)
        return loss


def build_prosody_luts(tok: CharTokenizer, ps: PingshuiTable, device: str):
    """Precompute GPU lookup tables for instant dense Pingshui prosody supervision."""
    V = tok.vocab_size
    tone_lut = torch.full((V,), -100, dtype=torch.long)
    rhyme_lut = torch.full((V,), -100, dtype=torch.long)
    punct_lut = torch.zeros((V,), dtype=torch.bool)

    for ch in ("，", "。", "！", "？", "；", ",", ".", "!", "?"):
        if ch in tok.stoi:
            punct_lut[tok.stoi[ch]] = True

    for ch, tid in tok.stoi.items():
        if len(ch) != 1 or not ("\u4e00" <= ch <= "\u9fff"):
            continue
        levels = ps.levels_of(ch)
        if levels:
            s = set(levels)
            if s == {"平"}:
                tone_lut[tid] = 0
            elif s == {"仄"}:
                tone_lut[tid] = 1
        pgs = ps.ping_groups_of(ch)
        if len(pgs) == 1 and 1 <= pgs[0] <= 30:
            rhyme_lut[tid] = pgs[0]

    n_tone = int((tone_lut >= 0).sum().item())
    n_rhyme = int((rhyme_lut >= 1).sum().item())
    print(f"[v13] GPU prosody LUTs ready: tone_chars={n_tone}, unique_ping_rhyme_chars={n_rhyme}", flush=True)
    return tone_lut.to(device), rhyme_lut.to(device), punct_lut.to(device)


def compute_batch_prosody_targets(y: torch.Tensor, tone_lut: torch.Tensor,
                                  rhyme_lut: torch.Tensor, punct_lut: torch.Tensor):
    """Compute (tone_targets, rhyme_targets) for a (B, T) target batch on GPU in <0.1ms."""
    tone_t = tone_lut[y]
    # Supervise rhyme group specifically at clause-ending positions (where y[t+1] is punctuation)
    rhyme_t = torch.full_like(y, -100)
    is_next_punct = punct_lut[y[:, 1:]]
    cand_rhyme = rhyme_lut[y[:, :-1]]
    rhyme_t[:, :-1] = torch.where(is_next_punct, cand_rhyme, rhyme_t[:, :-1])
    return tone_t, rhyme_t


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


def build_ci_streams_from_poems(poems_jsonl: str, splits_json: str, tok: CharTokenizer):
    """Extract non-holdout Song Ci streams: all_ci_stream (for Phase 1) and strict_hq_ci_stream (for Phase 2).
    Strictly excludes holdout poems to guarantee ZERO data leakage!
    """
    holdout_ids: set[int] = set()
    if os.path.isfile(splits_json):
        sp = json.loads(Path(splits_json).read_text(encoding="utf-8"))
        holdout_ids = set(sp.get("holdout_ids", sp.get("holdout", [])))

    all_ci: list[int] = []
    hq_ci: list[int] = []
    exact_by_cp: dict[str, list[list[int]]] = {}
    n_all_ci = 0
    n_hq_ci = 0
    poems = load_jsonl(poems_jsonl)
    for idx, p in enumerate(poems):
        if idx in holdout_ids:
            continue
        if p.fmt != "ci" and p.genre_class != "ci":
            continue
        enc = tok.encode(p.wrapped)
        all_ci.extend(enc)
        n_all_ci += 1
        # Strict HQ Ci: known 16 benchmark cipai with high structural fidelity (>=0.88 or exact)
        # OR clean well-formed Song Ci with >= 24 chars
        cp = (p.cipai or "").strip()
        if cp in CIPAI_SPECS:
            res = validate_cipai(p.text, cp)
            if res["exact"]:
                exact_by_cp.setdefault(cp, []).append(enc)
                n_hq_ci += 1
            elif res["score"] >= 0.88:
                hq_ci.extend(enc)
                n_hq_ci += 1
        elif len(p.text) >= 24 and "□" not in p.text:
            hq_ci.extend(enc)
            n_hq_ci += 1

    # Inverse-frequency balancing for exact benchmark cipai (clamped [2x, 10x], target ~160 copies/cipai)
    for cp, encs in exact_by_cp.items():
        rep = max(2, min(10, int(round(160.0 / max(len(encs), 1)))))
        for _ in range(rep):
            for e in encs:
                hq_ci.extend(e)
        if rep >= 4:
            # Also gently lift rare cipai inside Phase 1 all_ci (max 3x extra)
            for _ in range(min(3, rep // 3)):
                for e in encs:
                    all_ci.extend(e)

    all_t = torch.tensor(all_ci, dtype=torch.int32) if len(all_ci) > 512 else None
    hq_t = torch.tensor(hq_ci, dtype=torch.int32) if len(hq_ci) > 512 else None
    rare_summary = {cp: len(v) for cp, v in sorted(exact_by_cp.items(), key=lambda kv: len(kv[1]))[:5]}
    print(f"[v13] non-holdout Song Ci streams: all_ci={n_all_ci} ({len(all_ci)/1e6:.2f}M tok), "
          f"hq_ci={n_hq_ci} ({len(hq_ci)/1e6:.2f}M tok), rarest_exact={rare_summary}", flush=True)
    return all_t, hq_t


def sample_batch(stream: torch.Tensor, block_size: int, batch_size: int, device: str):
    n = stream.size(0) - block_size - 1
    ix = torch.randint(0, n, (batch_size,))
    offsets = torch.arange(block_size + 1)
    idx = stream[ix[:, None] + offsets[None, :]].to(device=device, dtype=torch.long, non_blocking=True)
    return idx[:, :-1].contiguous(), idx[:, 1:].contiguous()


@torch.no_grad()
def eval_holdout(model: MiniGPT, val_stream: torch.Tensor, block_size: int,
                 batch_size: int, eval_iters: int, device: str, use_bf16: bool, seed: int = 4242) -> float:
    """Deterministic holdout evaluation (pure next-token LM cross-entropy, no MTP/aux/smoothing)."""
    model.eval()
    g = torch.Generator()
    g.manual_seed(seed)
    n = val_stream.size(0) - block_size - 1
    offsets = torch.arange(block_size + 1)
    losses = []
    for _ in range(eval_iters):
        ix = torch.randint(0, n, (batch_size,), generator=g)
        idx = val_stream[ix[:, None] + offsets[None, :]].to(device=device, dtype=torch.long)
        x, y = idx[:, :-1].contiguous(), idx[:, 1:].contiguous()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device == "cuda"):
            _, loss = model(x, y, label_smoothing=0.0, lambda_mtp=0.0)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(len(losses), 1)


def wsd_lr_mult(step: int, total_steps: int, warmup_steps: int, decay_ratio: float = 0.20,
                min_mult: float = 0.10) -> float:
    if step < warmup_steps:
        return max(1e-3, (step + 1) / max(warmup_steps, 1))
    decay_start = int(total_steps * (1.0 - decay_ratio))
    if step < decay_start:
        return 1.0
    prog = min(max((step - decay_start) / max(total_steps - decay_start, 1), 0.0), 1.0)
    return min_mult + 0.5 * (1.0 - min_mult) * (1.0 + math.cos(math.pi * prog))


def build_hybrid_optimizers(model: MiniGPT, muon_lr: float, adam_lr: float,
                            muon_wd: float, adam_wd: float):
    muon_params, adam_decay, adam_nodecay = [], [], []
    seen_ids = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        # Apply Muon to 2D/3D hidden Transformer matrices (backbone blocks, MoE experts, MTP blocks)
        if (p.ndim == 2 or p.ndim == 3) and (name.startswith("blocks.") or name.startswith("mtp_modules.")) and ("router" not in name):
            muon_params.append(p)
        elif p.ndim >= 2 and not name.endswith(".b_res"):
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)
    opt_muon = CautiousMuon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=muon_wd, cautious_wd=True)
    opt_adam = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": adam_wd},
            {"params": adam_nodecay, "weight_decay": 0.0},
        ],
        lr=adam_lr, betas=(0.9, 0.95), fused=torch.cuda.is_available(),
    )
    return opt_muon, opt_adam


def export_clean_inference_state(state: dict[str, torch.Tensor], mcfg: ModelConfig) -> tuple[dict, ModelConfig]:
    """Strip MTP training modules for zero-overhead inference/RL deployment."""
    clean_state = {k: v for k, v in state.items() if not k.startswith("mtp_modules.")}
    clean_cfg = ModelConfig(**{**asdict(mcfg), "mtp_depth": 0, "grad_checkpoint": False})
    return clean_state, clean_cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="Pingshui-GPT v13-Frontier Pretraining + 3-Way WSD Annealing")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="v13_frontier_120m")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--train-txt", default="data/v10/cv_train.txt")
    ap.add_argument("--val-txt", default="data/v10/holdout.txt")
    ap.add_argument("--poems-jsonl", default="data/v10/poems.jsonl")
    ap.add_argument("--splits-json", default="data/v10/splits.json")
    ap.add_argument("--hq-jsonl", default="data/v10/hq_subset.jsonl")
    ap.add_argument("--batch-size", type=int, default=128, help="Micro-batch size per forward")
    ap.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (eff bs = bs * accum)")
    ap.add_argument("--pretrain-steps", type=int, default=2000)
    ap.add_argument("--anneal-steps", type=int, default=500)
    ap.add_argument("--eval-interval", type=int, default=100)
    ap.add_argument("--eval-iters", type=int, default=32)
    ap.add_argument("--muon-lr", type=float, default=0.016)
    ap.add_argument("--adam-lr", type=float, default=6e-4)
    ap.add_argument("--muon-wd", type=float, default=0.05)
    ap.add_argument("--adam-wd", type=float, default=0.12)
    ap.add_argument("--decay-ratio", type=float, default=0.20)
    ap.add_argument("--z-loss", type=float, default=5e-5)
    ap.add_argument("--label-smoothing", type=float, default=0.04)
    ap.add_argument("--lambda-mtp", type=float, default=0.25)
    ap.add_argument("--lambda-prosody", type=float, default=0.08)
    ap.add_argument("--ci-p1-ratio", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--compile", action="store_true", default=True)
    ap.add_argument("--no-compile", dest="compile", action="store_false")
    ap.add_argument("--out-dir", default="checkpoints/v13")
    ap.add_argument("--metrics-out", default="outputs/v13/v13_pretrain_metrics.json")
    args = ap.parse_args()

    device = pick_device()
    torch.manual_seed(args.seed)
    if device == "cuda":
        torch.cuda.manual_seed(args.seed)
        torch.set_float32_matmul_precision("high")

    tok = CharTokenizer.load(args.tokenizer)
    ps = PingshuiTable.load(args.pingshui)
    mcfg = ModelConfig(**{**asdict(ModelConfig()), **PRESETS[args.preset], "vocab_size": tok.vocab_size})
    raw_model = MiniGPT(mcfg).to(device)
    total_params = raw_model.num_params()
    mtp_params = sum(p.numel() for n, p in raw_model.named_parameters() if n.startswith("mtp_modules."))
    backbone_params = total_params - mtp_params
    print(
        f"[v13] preset={args.preset} backbone={backbone_params/1e6:.2f}M "
        f"(+MTP={mtp_params/1e6:.2f}M -> train_total={total_params/1e6:.2f}M)",
        flush=True,
    )

    tone_lut, rhyme_lut, punct_lut = build_prosody_luts(tok, ps, device)

    t_data = time.time()
    train_stream = encode_file_to_tensor(args.train_txt, tok)
    val_stream = encode_file_to_tensor(args.val_txt, tok)
    hq_stream = encode_hq_jsonl_to_tensor(args.hq_jsonl, tok) if os.path.isfile(args.hq_jsonl) else None
    all_ci_stream, hq_ci_stream = (
        build_ci_streams_from_poems(args.poems_jsonl, args.splits_json, tok)
        if os.path.isfile(args.poems_jsonl)
        else (None, None)
    )
    print(
        f"[v13] streams ready in {time.time()-t_data:.1f}s: "
        f"train={train_stream.numel()/1e6:.2f}M, val={val_stream.numel()/1e6:.2f}M, "
        f"hq_shi={(hq_stream.numel()/1e6 if hq_stream is not None else 0):.2f}M",
        flush=True,
    )

    model = torch.compile(raw_model) if (args.compile and device == "cuda") else raw_model
    opt_muon, opt_adam = build_hybrid_optimizers(raw_model, args.muon_lr, args.adam_lr, muon_wd=args.muon_wd, adam_wd=args.adam_wd)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
    base_out = os.path.join(args.out_dir, f"{args.preset}_base.safetensors")
    hq_out = os.path.join(args.out_dir, f"{args.preset}_hq.safetensors")

    use_bf16 = device == "cuda"
    eff_bs = args.batch_size * args.grad_accum
    best_val = float("inf")
    best_state = None
    history = []
    t0 = time.time()

    # ---------- Phase 1: Full-Corpus + Upsampled Song Ci WSD Pretraining ----------
    warmup = min(120, args.pretrain_steps // 10)
    ci_micro = int(round(args.batch_size * args.ci_p1_ratio)) if all_ci_stream is not None else 0
    full_micro = args.batch_size - ci_micro
    print(
        f"=== Phase 1: v13-Frontier WSD Pretraining ({args.pretrain_steps} steps, eff_bs={eff_bs}, "
        f"ci_mix={ci_micro}/{args.batch_size}, MTP-2 + ProsodyHead) ===",
        flush=True,
    )
    model.train()
    for step in range(1, args.pretrain_steps + 1):
        mult = wsd_lr_mult(step - 1, args.pretrain_steps, warmup_steps=warmup, decay_ratio=args.decay_ratio, min_mult=0.10)
        for pg in opt_muon.param_groups:
            pg["lr"] = args.muon_lr * mult
        for pg in opt_adam.param_groups:
            pg["lr"] = args.adam_lr * mult

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        acc_lm, acc_mtp = 0.0, 0.0

        for _ in range(args.grad_accum):
            if ci_micro > 0 and all_ci_stream is not None:
                xf, yf = sample_batch(train_stream, mcfg.block_size, full_micro, device)
                xc, yc = sample_batch(all_ci_stream, mcfg.block_size, ci_micro, device)
                x = torch.cat([xf, xc], dim=0)
                y = torch.cat([yf, yc], dim=0)
            else:
                x, y = sample_batch(train_stream, mcfg.block_size, args.batch_size, device)
            tone_t, rhyme_t = compute_batch_prosody_targets(y, tone_lut, rhyme_lut, punct_lut)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits, loss, aux = model(
                    x, y,
                    label_smoothing=args.label_smoothing,
                    tone_targets=tone_t,
                    rhyme_targets=rhyme_t,
                    lambda_tone=args.lambda_prosody,
                    lambda_rhyme=args.lambda_prosody,
                    lambda_mtp=args.lambda_mtp,
                    return_aux=True,
                )
                if args.z_loss > 0:
                    z = torch.logsumexp(logits.float(), dim=-1).square().mean()
                    loss = loss + args.z_loss * z
                loss = loss / args.grad_accum
            loss.backward()
            acc_lm += float(aux["lm_loss"].detach()) / args.grad_accum
            acc_mtp += float(aux.get("mtp_loss", torch.tensor(0.0)).detach()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        opt_muon.step()
        opt_adam.step()

        if step % args.eval_interval == 0 or step == args.pretrain_steps:
            val_loss = eval_holdout(model, val_stream, mcfg.block_size, max(32, args.batch_size // 2),
                                    args.eval_iters, device, use_bf16)
            val_ppl = math.exp(min(val_loss, 20.0))
            improved = val_loss < best_val
            if improved:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
            tok_seen = step * eff_bs * mcfg.block_size
            print(
                f"[p1] step {step:4d}/{args.pretrain_steps} | lm={acc_lm:.4f} mtp={acc_mtp:.4f} | "
                f"val={val_loss:.4f} (ppl={val_ppl:.2f}){' *BEST*' if improved else ''} | "
                f"lr_m={mult:.2f} | tok={tok_seen/1e6:.1f}M | t={time.time()-t0:.1f}s",
                flush=True,
            )
            history.append({
                "phase": 1, "step": step,
                "train_lm": round(acc_lm, 4), "train_mtp": round(acc_mtp, 4),
                "val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 2),
            })

    if best_state is not None:
        raw_model.load_state_dict(best_state)
    clean_base, clean_cfg = export_clean_inference_state(raw_model.state_dict(), mcfg)
    save_safetensors(
        clean_base,
        base_out,
        metadata={
            "model_config": json.dumps(asdict(clean_cfg), ensure_ascii=False),
            "vocab_size": str(tok.vocab_size),
            "val_loss": f"{best_val:.6f}",
            "stage": "v13_frontier_pretrain",
        },
    )
    print(f"[p1] saved best base ckpt (val={best_val:.4f}, ppl={math.exp(best_val):.2f}) -> {base_out}", flush=True)

    # ---------- Phase 2: 3-Way Mixed HQ Shi (50%) + HQ Song Ci (25%) + Full (25%) Annealing + EMA ----------
    best_hq_val = best_val
    best_hq_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    if hq_stream is not None and args.anneal_steps > 0:
        ci_p2_stream = hq_ci_stream if hq_ci_stream is not None else all_ci_stream
        hq_shi_bs = int(round(args.batch_size * 0.50))
        hq_ci_bs = int(round(args.batch_size * 0.25)) if ci_p2_stream is not None else 0
        full_p2_bs = args.batch_size - hq_shi_bs - hq_ci_bs
        print(
            f"=== Phase 2: 3-Way Mixed WSD Annealing + EMA ({args.anneal_steps} steps: "
            f"HQ_Shi={hq_shi_bs}, HQ_Ci={hq_ci_bs}, Full={full_p2_bs}) ===",
            flush=True,
        )
        opt_muon2, opt_adam2 = build_hybrid_optimizers(
            raw_model, args.muon_lr * 0.25, args.adam_lr * 0.25, muon_wd=0.05, adam_wd=0.10,
        )
        ema_state = {k: v.detach().float().clone() for k, v in raw_model.state_dict().items()}
        ema_decay = 0.992
        swa_snaps: list[dict[str, torch.Tensor]] = []
        swa_start = int(args.anneal_steps * 0.60)
        model.train()
        for step in range(1, args.anneal_steps + 1):
            prog = (step - 1) / max(args.anneal_steps, 1)
            mult = 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt_muon2.param_groups:
                pg["lr"] = args.muon_lr * 0.25 * mult
            for pg in opt_adam2.param_groups:
                pg["lr"] = args.adam_lr * 0.25 * mult

            opt_muon2.zero_grad(set_to_none=True)
            opt_adam2.zero_grad(set_to_none=True)
            acc_lm = 0.0
            for _ in range(args.grad_accum):
                xs, ys = [], []
                xh, yh = sample_batch(hq_stream, mcfg.block_size, hq_shi_bs, device)
                xs.append(xh); ys.append(yh)
                if hq_ci_bs > 0 and ci_p2_stream is not None:
                    xc, yc = sample_batch(ci_p2_stream, mcfg.block_size, hq_ci_bs, device)
                    xs.append(xc); ys.append(yc)
                xf, yf = sample_batch(train_stream, mcfg.block_size, full_p2_bs, device)
                xs.append(xf); ys.append(yf)
                x = torch.cat(xs, dim=0)
                y = torch.cat(ys, dim=0)
                tone_t, rhyme_t = compute_batch_prosody_targets(y, tone_lut, rhyme_lut, punct_lut)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits, loss, aux = model(
                        x, y,
                        label_smoothing=0.02,
                        tone_targets=tone_t,
                        rhyme_targets=rhyme_t,
                        lambda_tone=args.lambda_prosody,
                        lambda_rhyme=args.lambda_prosody,
                        lambda_mtp=args.lambda_mtp * 0.7,
                        return_aux=True,
                    )
                    if args.z_loss > 0:
                        loss = loss + args.z_loss * torch.logsumexp(logits.float(), dim=-1).square().mean()
                    loss = loss / args.grad_accum
                loss.backward()
                acc_lm += float(aux["lm_loss"].detach()) / args.grad_accum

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
                val_loss = eval_holdout(model, val_stream, mcfg.block_size, max(32, args.batch_size // 2),
                                        args.eval_iters, device, use_bf16)
                val_ppl = math.exp(min(val_loss, 20.0))
                improved = val_loss < best_hq_val
                if improved:
                    best_hq_val = val_loss
                    best_hq_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                if step >= swa_start:
                    swa_snaps.append({k: v.detach().float().cpu().clone() for k, v in raw_model.state_dict().items()})
                print(
                    f"[p2] step {step:4d}/{args.anneal_steps} | lm={acc_lm:.4f} | "
                    f"val={val_loss:.4f} (ppl={val_ppl:.2f}){' *BEST*' if improved else ''} | "
                    f"lr_m={mult:.2f} | t={time.time()-t0:.1f}s",
                    flush=True,
                )
                history.append({
                    "phase": 2, "step": step, "train_lm": round(acc_lm, 4),
                    "val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 2),
                })

        # Compare raw vs EMA vs SWA Checkpoint Soup on holdout and pick the exact lowest-PPL winner!
        candidates = [("best_raw", best_hq_val, best_hq_state)]

        ema_loaded = {k: v.to(raw_model.state_dict()[k].dtype) for k, v in ema_state.items()}
        raw_model.load_state_dict(ema_loaded)
        ema_val = eval_holdout(model, val_stream, mcfg.block_size, max(32, args.batch_size // 2),
                               args.eval_iters, device, use_bf16)
        candidates.append(("ema", ema_val, {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}))

        if len(swa_snaps) >= 2:
            soup = {}
            for k in swa_snaps[0]:
                if swa_snaps[0][k].is_floating_point():
                    soup[k] = (sum(s[k] for s in swa_snaps) / len(swa_snaps)).to(raw_model.state_dict()[k].dtype)
                else:
                    soup[k] = swa_snaps[-1][k]
            raw_model.load_state_dict(soup)
            soup_val = eval_holdout(model, val_stream, mcfg.block_size, max(32, args.batch_size // 2),
                                    args.eval_iters, device, use_bf16)
            candidates.append((f"swa_soup_{len(swa_snaps)}", soup_val, {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}))

        candidates.sort(key=lambda c: c[1])
        win_tag, final_val, final_state = candidates[0]
        print("[p2] holdout showdown: " + " | ".join(f"{t}={v:.4f}(ppl={math.exp(v):.2f})" for t, v, _ in candidates) + f" -> WINNER={win_tag}", flush=True)

        clean_hq, clean_cfg = export_clean_inference_state(final_state, mcfg)
        save_safetensors(
            clean_hq,
            hq_out,
            metadata={
                "model_config": json.dumps(asdict(clean_cfg), ensure_ascii=False),
                "vocab_size": str(tok.vocab_size),
                "val_loss": f"{final_val:.6f}",
                "stage": f"{args.preset}_hq_{win_tag}",
            },
        )
        print(f"[p2] saved clean inference HQ ckpt ({win_tag}, val={final_val:.4f}, ppl={math.exp(final_val):.2f}) -> {hq_out}", flush=True)

    summary = {
        "preset": args.preset,
        "backbone_params_m": round(backbone_params / 1e6, 2),
        "train_total_params_m": round(total_params / 1e6, 2),
        "config": asdict(clean_cfg),
        "best_p1_val_loss": round(best_val, 4),
        "best_p1_val_ppl": round(math.exp(min(best_val, 20.0)), 2),
        "best_p2_val_loss": round(best_hq_val, 4),
        "best_p2_val_ppl": round(math.exp(min(best_hq_val, 20.0)), 2),
        "elapsed_s": round(time.time() - t0, 1),
        "history": history,
    }
    Path(args.metrics_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] v13 pretrain complete in {summary['elapsed_s']}s -> {args.metrics_out}", flush=True)


if __name__ == "__main__":
    main()
