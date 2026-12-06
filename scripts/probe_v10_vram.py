"""v10 显存自检（SSH 接入 GPU 后第一步运行）。

报告：GPU 型号/显存、各容量候选在「真实前后向 + AdamW」下的实际峰值显存，
并给出能稳跑（峰值 < 安全线）的 batch 建议。用真实模型跑 3 步，测峰值，
比经验公式准。默认逐档探测 train_5090_v10.VARIANTS 的配置。

用法（远端 GPU）：
    python scripts/probe_v10_vram.py                  # 用各候选默认 batch 实测峰值
    python scripts/probe_v10_vram.py --variant v10_xl --batches 256,384,512
    python scripts/probe_v10_vram.py --safety_gb 88   # 安全线（默认 90% 显存）
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(_HERE), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from config import ModelConfig
from model import MiniGPT
from train_5090_v10 import VARIANTS

VOCAB_DEFAULT = 11137


def try_batch(variant: str, batch: int, vocab: int, aux: bool, grad_ckpt: bool,
              device: str, steps: int = 3) -> tuple[bool, float, str]:
    spec = VARIANTS[variant]
    mcfg = ModelConfig(vocab_size=vocab, use_prosody_head=aux,
                       grad_checkpoint=grad_ckpt, **spec["model"])
    block = mcfg.block_size
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = MiniGPT(mcfg).to(device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        for _ in range(steps):
            x = torch.randint(0, vocab, (batch, block), device=device)
            y = torch.randint(0, vocab, (batch, block), device=device)
            tt = torch.full((batch, block), -100, device=device); tt[:, -1] = 1
            rr = torch.full((batch, block), -100, device=device); rr[:, -1] = 5
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                if aux:
                    _, loss, _ = model(x, y, tone_targets=tt, rhyme_targets=rr, return_aux=True)
                else:
                    _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        peak = torch.cuda.max_memory_allocated() / 1e9
        n_params = model.num_params()
        del model, opt
        torch.cuda.empty_cache()
        return True, peak, f"{n_params/1e6:.1f}M"
    except RuntimeError as e:
        torch.cuda.empty_cache()
        if "out of memory" in str(e).lower():
            return False, -1.0, "OOM"
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None, help="只测某一候选；默认全部")
    ap.add_argument("--batches", default=None, help="逗号分隔的 batch 列表；默认用候选自带 batch")
    ap.add_argument("--vocab", type=int, default=VOCAB_DEFAULT)
    ap.add_argument("--aux", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--safety_gb", type=float, default=None, help="安全线 GB（默认 90% 显存）")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("[error] 无 CUDA。本脚本须在 GPU 机上运行。")
        sys.exit(1)
    device = "cuda"
    torch.set_float32_matmul_precision("high")
    name = torch.cuda.get_device_name(0)
    _, total = torch.cuda.mem_get_info()
    total_gb = total / 1e9
    safety = args.safety_gb if args.safety_gb else total_gb * 0.90
    print(f"GPU: {name} | 显存 {total_gb:.1f}GB | 安全线 {safety:.1f}GB | aux={args.aux}")
    print(f"{'variant':8} {'grad_ckpt':9} {'batch':>6} {'params':>8} {'peak(GB)':>9}  {'状态'}")

    variants = [args.variant] if args.variant else list(VARIANTS)
    for v in variants:
        grad_ckpt = v in ("v10_l", "v10_xl")
        if args.batches:
            batches = [int(b) for b in args.batches.split(",")]
        else:
            batches = [VARIANTS[v]["train"]["batch_size"]]
        best_ok = None
        for b in batches:
            ok, peak, pinfo = try_batch(v, b, args.vocab, args.aux, grad_ckpt, device)
            status = "OK" if (ok and peak < safety) else ("超安全线" if ok else "OOM")
            peak_s = f"{peak:.1f}" if peak > 0 else "-"
            print(f"{v:8} {str(grad_ckpt):9} {b:6d} {pinfo:>8} {peak_s:>9}  {status}")
            if ok and peak < safety:
                best_ok = b
        if best_ok:
            print(f"  → {v} 推荐 batch ≈ {best_ok}（峰值 < 安全线）")
    print("\n提示：若某档 OOM，加 --grad_checkpoint 或调小 batch；显存富余可增大 batch 吃满卡。")


if __name__ == "__main__":
    main()
