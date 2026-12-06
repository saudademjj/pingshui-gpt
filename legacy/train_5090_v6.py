"""mini-GPT v6 训练 —— 格式条件生成

在 v5 基础上：
- 使用 poetry_v6.txt（含格式前缀 token [5JJ]/[7JJ]/[5LV]/[7LV]）
- 格式前缀 token 加入词表，模型学到格式与内容的关联
- 其余超参与 v5 保持一致（6层/6头/d=240/block=128/16k步）
- 保存到 checkpoints/mini_gpt_v6.pt，不覆盖 v5
"""
from __future__ import annotations
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, ensure_dirs, device_info
from tokenizer import CharTokenizer
from model import MiniGPT
from train import load_text, build_dataset, get_batch, estimate_loss, lr_at, plot_losses
from format_poem import pretty


@dataclass
class V6ModelConfig(ModelConfig):
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 240
    dropout: float = 0.15
    use_rope: bool = True
    use_rmsnorm: bool = True


@dataclass
class V6TrainConfig(TrainConfig):
    batch_size: int = 192
    max_iters: int = 16000
    eval_interval: int = 500
    eval_iters: int = 50
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_iters: int = 800
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    num_threads: int = 8
    label_smoothing: float = 0.05
    early_stop_patience: int = 12
    use_amp: bool = True
    use_compile: bool = True
    data_path: str = "data/poetry_v6.txt"
    ckpt_path: str = "checkpoints/mini_gpt_v6.pt"
    samples_path: str = "outputs/samples_v6.txt"
    loss_curve_path: str = "figures/loss_curve_v6.png"


# 格式前缀 token 统一从 tokenizer 导入
from tokenizer import FMT_TOKEN_MAP as FMT_TOKENS


def main():
    tcfg = V6TrainConfig()
    mcfg = V6ModelConfig()

    torch.set_num_threads(tcfg.num_threads)
    torch.manual_seed(tcfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tcfg.seed)
        torch.set_float32_matmul_precision("high")

    ensure_dirs(tcfg.ckpt_path, tcfg.loss_curve_path, tcfg.samples_path)

    print("=" * 60)
    print(f"v6 (format-conditioned)  Device: {device_info(tcfg.device)}")
    print(f"AMP: {tcfg.use_amp} (bf16) / Compile: {tcfg.use_compile}")
    print(f"Data: {tcfg.data_path}")
    print("=" * 60)

    text = load_text(tcfg.data_path)
    tokenizer = CharTokenizer.from_text(text)
    mcfg.vocab_size = tokenizer.vocab_size
    train_data, val_data = build_dataset(text, tokenizer)
    print(f"Corpus chars: {len(text)}, vocab_size: {tokenizer.vocab_size}")
    print(f"Train tokens: {len(train_data)}, Val tokens: {len(val_data)}")

    # 验证格式 token 在词表中
    for name, tok in FMT_TOKENS.items():
        if tok in tokenizer.stoi:
            print(f"  [{name}] token id={tokenizer.stoi[tok]}")
        else:
            print(f"  [warn] [{name}] token not in vocab — check prepare_data_v6.py")

    tok_dir = os.path.dirname(tcfg.ckpt_path)
    tokenizer.save(os.path.join(tok_dir, "tokenizer_v6.json"))

    model = MiniGPT(mcfg).to(tcfg.device)
    n_params = model.num_params()
    print(f"Model params: {n_params/1e6:.2f}M ({n_params:,})")

    if tcfg.use_compile:
        try:
            model = torch.compile(model)
            print("[ok] torch.compile applied")
        except Exception as e:
            print(f"[warn] torch.compile failed: {e}")

    base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    embed_ids = {id(base_model.tok_emb.weight)}
    if base_model.pos_emb is not None:
        embed_ids.add(id(base_model.pos_emb.weight))
    decay_params, no_decay_params = [], []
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
        betas=(0.9, 0.95),
        fused=(tcfg.device == "cuda"),
    )

    metrics = {
        "config": {
            "model": asdict(mcfg),
            "train": {k: v for k, v in asdict(tcfg).items() if not k.startswith("_")},
            "device": device_info(tcfg.device),
            "n_params": n_params,
        },
        "train_loss_step": [], "train_loss_value": [],
        "grad_norm": [], "iter_time_ms": [],
        "eval_step": [], "eval_train_loss": [], "eval_val_loss": [],
        "eval_train_ppl": [], "eval_val_ppl": [],
        "lr_step": [], "lr_value": [],
    }

    best_val = float("inf")
    no_improve = 0
    t_start = time.time()
    last_eval_t = t_start
    amp_dtype = torch.bfloat16 if tcfg.use_amp and tcfg.device == "cuda" else torch.float32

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
                state = (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict()
                torch.save(
                    {
                        "model_state": state,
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

        t_step = time.time()
        xb, yb = get_batch(train_data, mcfg.block_size, tcfg.batch_size, tcfg.device)
        if tcfg.use_amp and tcfg.device == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                _, loss = model(xb, yb, label_smoothing=tcfg.label_smoothing)
        else:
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

    metrics["total_time_s"] = total
    metrics["best_val_loss"] = best_val
    metrics_path = os.path.join("outputs", "metrics_v6.json")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Metrics saved to: {metrics_path}")

    plot_losses(metrics["eval_step"], metrics["eval_train_loss"], metrics["eval_val_loss"], tcfg.loss_curve_path)

    # 采样：每种格式各生成几首
    print("\n[step] 加载 best checkpoint 采样（格式条件生成）...")
    ckpt = torch.load(tcfg.ckpt_path, map_location=tcfg.device, weights_only=False)
    sample_model = MiniGPT(mcfg).to(tcfg.device)
    sample_model.load_state_dict(ckpt["model_state"])
    sample_model.eval()

    use_bos_eos = "" in tokenizer.stoi and "" in tokenizer.stoi
    prompts = ["春风", "明月", "山中", "孤舟"]
    lines = []
    with torch.no_grad():
        for fmt_name, fmt_tok in FMT_TOKENS.items():
            if fmt_tok not in tokenizer.stoi:
                continue
            lines.append(f"\n{'='*50}\n格式: {fmt_name.upper()}\n{'='*50}")
            for p in prompts:
                if use_bos_eos:
                    input_ids = [tokenizer.bos_id, tokenizer.stoi[fmt_tok]] + tokenizer.encode(p)
                    kw = dict(eos_id=tokenizer.eos_id, min_new_tokens=12)
                else:
                    input_ids = [tokenizer.stoi[fmt_tok]] + tokenizer.encode(p)
                    kw = {}
                ids = torch.tensor([input_ids], dtype=torch.long, device=tcfg.device)
                out = sample_model.generate(
                    ids, max_new_tokens=120, temperature=0.9, top_k=20,
                    repetition_penalty=1.15, **kw
                )
                text = tokenizer.decode(out[0].tolist())
                lines.append(f"\n[{fmt_name} | prompt: {p}]\n{pretty(text, max_line=20)}")

    with open(tcfg.samples_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Samples saved to: {tcfg.samples_path}")


if __name__ == "__main__":
    main()
