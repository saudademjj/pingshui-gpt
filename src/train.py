"""mini-GPT v2 训练脚本（M4/CPU 友好版）

特性：
- AdamW + warmup + 余弦衰减 + 梯度裁剪 + 早停
- Label smoothing 缓解过拟合
- 自动设备选择（MPS/CUDA/CPU）
- 训练过程指标全收集（loss / ppl / lr / grad_norm / iter_time）
- 训练结束后保存 metrics.json，供可视化使用
"""
from __future__ import annotations
import json
import math
import os
import sys
import time
from dataclasses import asdict

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, ensure_dirs, device_info
from tokenizer import CharTokenizer
from model import MiniGPT


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_dataset(text: str, tokenizer: CharTokenizer, train_ratio: float = 0.9):
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int(len(data) * train_ratio)
    return data[:n], data[n:]


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str):
    high = len(data) - block_size - 1
    if high <= 0:
        raise ValueError(f"语料过短：len={len(data)}, block_size={block_size}")
    ix = torch.randint(0, high, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def estimate_loss(model: MiniGPT, train_data, val_data, tcfg: TrainConfig, mcfg: ModelConfig) -> dict:
    model.eval()
    out = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(tcfg.eval_iters)
        for k in range(tcfg.eval_iters):
            xb, yb = get_batch(data, mcfg.block_size, tcfg.batch_size, tcfg.device)
            _, loss = model(xb, yb)  # 评估时不用 label smoothing，loss 才有可比性
            losses[k] = loss.item()
        out[split] = float(losses.mean())
    model.train()
    return out


def lr_at(step: int, tcfg: TrainConfig) -> float:
    if step < tcfg.warmup_iters:
        return tcfg.learning_rate * (step + 1) / max(1, tcfg.warmup_iters)
    progress = (step - tcfg.warmup_iters) / max(1, tcfg.max_iters - tcfg.warmup_iters)
    progress = min(max(progress, 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * progress))
    return tcfg.min_lr + (tcfg.learning_rate - tcfg.min_lr) * cos


def plot_losses(steps, train_losses, val_losses, path: str) -> None:
    """简版 loss 曲线（兼容旧入口；丰富图见 visualize.py）"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 5))
    plt.plot(steps, train_losses, label="train", linewidth=2)
    plt.plot(steps, val_losses, label="val", linewidth=2)
    plt.xlabel("Step")
    plt.ylabel("Cross-entropy Loss")
    plt.title("Mini-GPT Training Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    tcfg = TrainConfig()
    mcfg = ModelConfig()

    torch.set_num_threads(tcfg.num_threads)
    torch.manual_seed(tcfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tcfg.seed)

    ensure_dirs(tcfg.ckpt_path, tcfg.loss_curve_path, tcfg.samples_path)

    print("=" * 60)
    print(f"Device:  {device_info(tcfg.device)}")
    print(f"Threads: {tcfg.num_threads}")
    print(f"v2 features: RoPE={mcfg.use_rope}, RMSNorm={mcfg.use_rmsnorm}, "
          f"label_smoothing={tcfg.label_smoothing}")
    print("=" * 60)

    text = load_text(tcfg.data_path)
    tokenizer = CharTokenizer.from_text(text)
    mcfg.vocab_size = tokenizer.vocab_size
    train_data, val_data = build_dataset(text, tokenizer)
    print(f"Corpus chars: {len(text)}, vocab_size: {tokenizer.vocab_size}")
    print(f"Train tokens: {len(train_data)}, Val tokens: {len(val_data)}")

    tokenizer.save(os.path.join(os.path.dirname(tcfg.ckpt_path), "tokenizer.json"))

    model = MiniGPT(mcfg).to(tcfg.device)
    n_params = model.num_params()
    print(f"Model params: {n_params/1e6:.2f}M ({n_params:,})")

    decay_params, no_decay_params = [], []
    embed_ids = {id(model.tok_emb.weight)}
    if model.pos_emb is not None:
        embed_ids.add(id(model.pos_emb.weight))
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in embed_ids or p.dim() < 2:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": tcfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=tcfg.learning_rate,
        betas=(0.9, 0.99),
    )

    # 训练指标收集
    metrics = {
        "config": {
            "model": asdict(mcfg),
            "train": {k: v for k, v in asdict(tcfg).items() if not k.startswith("_")},
            "device": device_info(tcfg.device),
            "n_params": n_params,
        },
        "train_loss_step": [],   # 每步训练 loss
        "train_loss_value": [],
        "grad_norm": [],
        "iter_time_ms": [],
        "eval_step": [],         # 评估点
        "eval_train_loss": [],
        "eval_val_loss": [],
        "eval_train_ppl": [],
        "eval_val_ppl": [],
        "lr_step": [],
        "lr_value": [],
    }

    best_val = float("inf")
    no_improve = 0
    t_start = time.time()
    last_eval_t = t_start

    for step in range(tcfg.max_iters + 1):
        lr = lr_at(step, tcfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        metrics["lr_step"].append(step)
        metrics["lr_value"].append(lr)

        if step % tcfg.eval_interval == 0 or step == tcfg.max_iters:
            losses = estimate_loss(model, train_data, val_data, tcfg, mcfg)
            metrics["eval_step"].append(step)
            metrics["eval_train_loss"].append(losses["train"])
            metrics["eval_val_loss"].append(losses["val"])
            metrics["eval_train_ppl"].append(math.exp(min(20, losses["train"])))
            metrics["eval_val_ppl"].append(math.exp(min(20, losses["val"])))

            now = time.time()
            it_per_s = tcfg.eval_interval / max(1e-6, (now - last_eval_t)) if step > 0 else 0
            last_eval_t = now
            print(
                f"step {step:5d} | lr {lr:.2e} | train {losses['train']:.4f} | "
                f"val {losses['val']:.4f} | ppl {math.exp(min(20,losses['val'])):.1f} | "
                f"{it_per_s:6.1f} it/s | elapsed {now - t_start:6.1f}s"
            )
            if losses["val"] < best_val:
                best_val = losses["val"]
                no_improve = 0
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "model_config": asdict(mcfg),
                        "vocab_size": tokenizer.vocab_size,
                        "step": step,
                        "val_loss": best_val,
                    },
                    tcfg.ckpt_path,
                )
            else:
                no_improve += 1
                if no_improve >= tcfg.early_stop_patience:
                    print(f"[early-stop] val_loss 已 {no_improve} 次未改善，提前停止训练")
                    break

        if step == tcfg.max_iters:
            break

        # 一步训练
        t_step = time.time()
        xb, yb = get_batch(train_data, mcfg.block_size, tcfg.batch_size, tcfg.device)
        _, loss = model(xb, yb, label_smoothing=tcfg.label_smoothing)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

        metrics["train_loss_step"].append(step)
        metrics["train_loss_value"].append(float(loss.detach().item()))
        metrics["grad_norm"].append(float(gnorm.item()))
        metrics["iter_time_ms"].append((time.time() - t_step) * 1000.0)

    total = time.time() - t_start
    print(f"\nTraining done in {total:.1f}s. Best val loss: {best_val:.4f}")
    print(f"Best checkpoint saved to: {tcfg.ckpt_path}")

    metrics["total_time_s"] = total
    metrics["best_val_loss"] = best_val
    metrics_path = os.path.join("outputs", "metrics.json")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Metrics saved to: {metrics_path}")

    plot_losses(metrics["eval_step"], metrics["eval_train_loss"], metrics["eval_val_loss"], tcfg.loss_curve_path)
    print(f"Loss curve saved to: {tcfg.loss_curve_path}")

    # 加载 best ckpt 采样
    print("\n[step] 加载 best checkpoint 采样...")
    ckpt = torch.load(tcfg.ckpt_path, map_location=tcfg.device, weights_only=False)
    sample_model = MiniGPT(mcfg).to(tcfg.device)
    sample_model.load_state_dict(ckpt["model_state"])
    sample_model.eval()

    prompts = ["春风", "明月", "山中", "白日", "孤舟", "秋夜", "江南", "千里"]
    use_bos_eos = "\uE000" in tokenizer.stoi and "\uE001" in tokenizer.stoi
    from format_poem import pretty
    lines = []
    for p in prompts:
        if use_bos_eos:
            input_ids = [tokenizer.bos_id] + tokenizer.encode(p)
            kw = dict(eos_id=tokenizer.eos_id, min_new_tokens=12)
        else:
            input_ids = tokenizer.encode(p)
            kw = {}
        ids = torch.tensor([input_ids], dtype=torch.long, device=tcfg.device)
        out = sample_model.generate(
            ids, max_new_tokens=80, temperature=0.9, top_k=20, repetition_penalty=1.15, **kw
        )
        text = tokenizer.decode(out[0].tolist())
        lines.append(f"[prompt: {p}]\n{pretty(text, max_line=20)}\n")
    with open(tcfg.samples_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Samples saved to: {tcfg.samples_path}")


if __name__ == "__main__":
    main()
