"""M4 性能基准测试

测量：
- 单步前向 + 反向时间
- 持续 60 秒训练吞吐量（观察热降频）
- MPS vs CPU 速度对比
"""
from __future__ import annotations
import os
import sys
import time

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, device_info
from model import MiniGPT


def bench_one(device: str, mcfg: ModelConfig, batch_size: int = 64, warmup: int = 30, iters: int = 200, sustained_seconds: int = 0):
    torch.manual_seed(0)
    model = MiniGPT(mcfg).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)
    x = torch.randint(0, mcfg.vocab_size, (batch_size, mcfg.block_size), device=device)
    y = torch.randint(0, mcfg.vocab_size, (batch_size, mcfg.block_size), device=device)

    # warmup
    for _ in range(warmup):
        _, loss = model(x, y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    if device == "cuda":
        torch.cuda.synchronize()
    if device == "mps":
        torch.mps.synchronize()

    # short
    t0 = time.time()
    for _ in range(iters):
        _, loss = model(x, y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    if device == "cuda":
        torch.cuda.synchronize()
    if device == "mps":
        torch.mps.synchronize()
    short_t = time.time() - t0

    out = {
        "device": device_info(device),
        "iters": iters,
        "total_s": short_t,
        "ms_per_iter": short_t / iters * 1000,
        "it_per_s": iters / short_t,
        "tokens_per_s": iters * batch_size * mcfg.block_size / short_t,
    }

    # 持续测试，观察热降频
    if sustained_seconds > 0:
        ts, samples = time.time(), []
        bucket = []
        while time.time() - ts < sustained_seconds:
            t0 = time.time()
            for _ in range(50):
                _, loss = model(x, y)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            if device == "mps":
                torch.mps.synchronize()
            elif device == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            samples.append((time.time() - ts, 50 / dt))
        out["sustained"] = samples
    return out


def main():
    mcfg = ModelConfig(vocab_size=1000)
    print(f"Model: {mcfg.n_layer} layer / {mcfg.n_head} head / d={mcfg.n_embd} / block={mcfg.block_size}")

    # 短测：MPS（如果可用）
    if torch.backends.mps.is_available():
        r = bench_one("mps", mcfg, sustained_seconds=60)
        print("\n[MPS 短测]")
        print(f"  {r['ms_per_iter']:.2f} ms/iter | {r['it_per_s']:.1f} it/s | {r['tokens_per_s']:.0f} tok/s")
        print("\n[MPS 持续 60 秒，观察热降频]")
        for t, ips in r["sustained"]:
            print(f"  t={t:5.1f}s  {ips:6.1f} it/s")

    # CPU 短测对比
    r = bench_one("cpu", mcfg, iters=100)
    print("\n[CPU 短测]")
    print(f"  {r['ms_per_iter']:.2f} ms/iter | {r['it_per_s']:.1f} it/s | {r['tokens_per_s']:.0f} tok/s")


if __name__ == "__main__":
    main()
