"""mini-GPT v8 training entry for RTX 5090 experiments.

v8 = v7 架构 + 韵律条件生成（rhyme-conditioned）。
- 架构（model.py）与 v7 完全相同：手写 self-attention / RoPE / RMSNorm / weight tying。
- 唯一变化在数据层：BOS [FMT] [RHYME] text EOS，引入《中华新韵》十四韵部前缀 token。
- 数据 / 划分 复用 v7（data/v8 由 prepare_data_v8.py 基于 v7 splits 生成）。

示例：
    python src/train_5090_v8.py --variant v8_base --fold 0 --seed 2026
    python src/train_5090_v8.py --variant v8_longctx --fold final --max_iters 20000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, device_info, ensure_dirs
from format_poem import pretty
from model import MiniGPT
from tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    FMT_TOKEN_MAP,
    RHYME_TOKEN_MAP,
    CharTokenizer,
)
from train import get_batch, load_text, lr_at, plot_losses


@dataclass
class V8TrainConfig(TrainConfig):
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
    data_path: str = "data/v8/fold0_train.txt"
    val_path: str | None = "data/v8/fold0_val.txt"
    ckpt_path: str = "checkpoints/v8/v8_base_fold0.pt"
    metrics_path: str = "outputs/v8/v8_base_fold0_metrics.json"
    log_path: str = "outputs/v8/logs/v8_base_fold0.jsonl"
    loss_curve_path: str = "figures/loss_curve_v8_base_fold0.png"
    samples_path: str = "outputs/v8/samples/v8_base_fold0.txt"


VARIANTS: dict[str, dict[str, Any]] = {
    "v8_base": {
        "model": dict(block_size=128, n_layer=6, n_head=6, n_embd=240, dropout=0.15),
        "train": dict(batch_size=192, learning_rate=6e-4, min_lr=6e-5,
                      weight_decay=0.10, label_smoothing=0.05, max_iters=16000),
        "note": "v7_base capacity + rhyme conditioning (apples-to-apples vs v7_base)",
    },
    "v8_mid": {
        "model": dict(block_size=160, n_layer=8, n_head=8, n_embd=256, dropout=0.12),
        "train": dict(batch_size=160, learning_rate=5e-4, min_lr=5e-5,
                      weight_decay=0.10, label_smoothing=0.05, max_iters=18000),
        "note": "v7_mid capacity + rhyme conditioning",
    },
    "v8_longctx": {
        "model": dict(block_size=256, n_layer=8, n_head=8, n_embd=256, dropout=0.12),
        "train": dict(batch_size=128, learning_rate=4e-4, min_lr=4e-5,
                      weight_decay=0.10, label_smoothing=0.05, max_iters=20000),
        "note": "v7_longctx capacity + rhyme conditioning (expected best)",
    },
    "v8_deep": {
        "model": dict(block_size=192, n_layer=10, n_head=8, n_embd=320, dropout=0.12),
        "train": dict(batch_size=160, learning_rate=4.5e-4, min_lr=4.5e-5,
                      weight_decay=0.10, label_smoothing=0.05, max_iters=22000),
        "note": "deeper/wider model exploiting RTX 5090 32GB headroom",
    },
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="v8_base")
    ap.add_argument("--fold", default="0", help="0-4 for CV folds, or final for CV-train retraining")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max_iters", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--eval_interval", type=int, default=None)
    ap.add_argument("--eval_iters", type=int, default=None)
    ap.add_argument("--data_dir", default="data/v8")
    ap.add_argument("--tokenizer", default="data/v8/tokenizer_v8.json")
    ap.add_argument("--out_dir", default="checkpoints/v8")
    ap.add_argument("--metrics_dir", default="outputs/v8")
    # 训练副产物 loss 曲线放到 outputs/v8/curves，避免污染 figures/ 主图编号体系
    ap.add_argument("--figures_dir", default="outputs/v8/curves")
    ap.add_argument("--resume", action="store_true", help="resume from the target checkpoint if it exists")
    ap.add_argument("--resume_optimizer", action="store_true", help="also restore optimizer state when resuming")
    ap.add_argument("--no_early_stop", action="store_true", help="disable early stopping")
    ap.add_argument("--sample", action="store_true", help="write a small sample file after training")
    ap.add_argument("--compile", dest="use_compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--amp", dest="use_amp", action=argparse.BooleanOptionalAction, default=True)
    return ap.parse_args()


def run_name(variant: str, fold: str) -> str:
    return f"{variant}_fold{fold}" if fold != "final" else f"{variant}_final"


def build_configs(args) -> tuple[ModelConfig, V8TrainConfig, dict[str, str]]:
    spec = VARIANTS[args.variant]
    mcfg = ModelConfig(**{**asdict(ModelConfig()), **spec["model"]})
    tcfg = V8TrainConfig()
    for key, value in spec["train"].items():
        tcfg = replace(tcfg, **{key: value})
    tcfg = replace(
        tcfg,
        seed=args.seed,
        use_amp=args.use_amp,
        use_compile=args.use_compile,
        early_stop_patience=(10**9 if args.no_early_stop or args.fold == "final" else tcfg.early_stop_patience),
    )
    if args.max_iters is not None:
        tcfg = replace(tcfg, max_iters=args.max_iters)
    if args.batch_size is not None:
        tcfg = replace(tcfg, batch_size=args.batch_size)
    if args.eval_interval is not None:
        tcfg = replace(tcfg, eval_interval=args.eval_interval)
    if args.eval_iters is not None:
        tcfg = replace(tcfg, eval_iters=args.eval_iters)

    name = run_name(args.variant, args.fold)
    if args.fold == "final":
        train_path = os.path.join(args.data_dir, "cv_train.txt")
        val_path = None
    else:
        fold_id = int(args.fold)
        train_path = os.path.join(args.data_dir, f"fold{fold_id}_train.txt")
        val_path = os.path.join(args.data_dir, f"fold{fold_id}_val.txt")

    paths = {
        "name": name,
        "train_path": train_path,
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
        tcfg,
        data_path=train_path,
        val_path=val_path,
        ckpt_path=paths["ckpt_path"],
        metrics_path=paths["metrics_path"],
        log_path=paths["log_path"],
        loss_curve_path=paths["loss_curve_path"],
        samples_path=paths["samples_path"],
    )
    return mcfg, tcfg, paths


def encode_text(path: str, tokenizer: CharTokenizer) -> torch.Tensor:
    text = load_text(path)
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def optimizer_for(model: torch.nn.Module, base_model: MiniGPT, tcfg: V8TrainConfig):
    embed_ids = {id(base_model.tok_emb.weight)}
    if base_model.pos_emb is not None:
        embed_ids.add(id(base_model.pos_emb.weight))
    decay_params, no_decay_params = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in embed_ids or p.dim() < 2:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": tcfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=tcfg.learning_rate,
        betas=(0.9, 0.95),
        fused=(tcfg.device == "cuda"),
    )


@torch.no_grad()
def estimate_losses(model, splits: dict[str, torch.Tensor], tcfg: V8TrainConfig, mcfg: ModelConfig) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    amp_dtype = torch.bfloat16 if tcfg.use_amp and tcfg.device == "cuda" else torch.float32
    for split, data in splits.items():
        losses = torch.zeros(tcfg.eval_iters)
        for k in range(tcfg.eval_iters):
            xb, yb = get_batch(data, mcfg.block_size, tcfg.batch_size, tcfg.device)
            if tcfg.use_amp and tcfg.device == "cuda":
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    _, loss = model(xb, yb)
            else:
                _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = float(losses.mean())
    model.train()
    return out


def state_dict_of(model):
    return (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict()


def save_ckpt(path: str, model, optimizer, mcfg, tcfg, tokenizer, step: int,
              best_val: float | None, variant: str, fold: str, paths: dict[str, str]) -> None:
    payload = {
        "model_state": state_dict_of(model),
        "optimizer_state": optimizer.state_dict(),
        "model_config": asdict(mcfg),
        "train_config": {k: v for k, v in asdict(tcfg).items() if not k.startswith("_")},
        "vocab_size": tokenizer.vocab_size,
        "step": step,
        "val_loss": best_val,
        "variant": variant,
        "fold": fold,
        "paths": paths,
        "rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    torch.save(payload, path)


def append_log(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_samples(path: str, model, tokenizer: CharTokenizer, device: str) -> None:
    """v8 采样：演示 格式 + 韵部 双重条件生成。"""
    prompts = ["春风", "明月", "山中", "孤舟"]
    # 选几个常见韵部展示：8 寒、10 唐、11 庚、7 尤
    demo_rhymes = [8, 10, 11, 7]
    lines: list[str] = []
    model.eval()
    with torch.no_grad():
        for fmt, fmt_tok in FMT_TOKEN_MAP.items():
            if fmt_tok not in tokenizer.stoi:
                continue
            for rhyme in demo_rhymes:
                rtok = RHYME_TOKEN_MAP.get(rhyme)
                if rtok not in tokenizer.stoi:
                    continue
                lines.append(f"\n{'=' * 48}\n格式: {fmt} | 韵部: {rhyme}\n{'=' * 48}")
                for prompt in prompts:
                    ids = [tokenizer.bos_id, tokenizer.stoi[fmt_tok], tokenizer.stoi[rtok]]
                    ids += tokenizer.encode(prompt)
                    x = torch.tensor([ids], dtype=torch.long, device=device)
                    out = model.generate(
                        x,
                        max_new_tokens=130,
                        temperature=0.9,
                        top_k=20,
                        repetition_penalty=1.15,
                        eos_id=tokenizer.eos_id if EOS_TOKEN in tokenizer.stoi else None,
                        min_new_tokens=12,
                    )
                    text = tokenizer.decode(out[0].tolist())
                    lines.append(f"\n[{fmt} | 韵{rhyme} | prompt: {prompt}]\n{pretty(text, max_line=20)}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    args = parse_args()
    mcfg, tcfg, paths = build_configs(args)

    torch.set_num_threads(tcfg.num_threads)
    torch.manual_seed(tcfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(tcfg.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ensure_dirs(tcfg.ckpt_path, tcfg.metrics_path, tcfg.log_path, tcfg.loss_curve_path, tcfg.samples_path)
    os.makedirs(os.path.dirname(paths["config_path"]), exist_ok=True)

    tokenizer = CharTokenizer.load(paths["tokenizer_path"])
    mcfg.vocab_size = tokenizer.vocab_size
    shutil.copyfile(paths["tokenizer_path"], os.path.join("checkpoints", "tokenizer_v8.json"))
    shutil.copyfile(paths["tokenizer_path"], os.path.join(os.path.dirname(tcfg.ckpt_path), "tokenizer_v8.json"))

    train_data = encode_text(paths["train_path"], tokenizer)
    eval_splits = {"train": train_data}
    if paths["val_path"]:
        eval_splits["val"] = encode_text(paths["val_path"], tokenizer)

    print("=" * 70)
    print(f"v8 run: {paths['name']}")
    print(f"Variant: {args.variant} | {VARIANTS[args.variant]['note']}")
    print(f"Device: {device_info(tcfg.device)} | AMP bf16={tcfg.use_amp} | compile={tcfg.use_compile}")
    print(f"Data: train={paths['train_path']} val={paths['val_path'] or '(none: final retrain)'}")
    print(f"Checkpoint: {tcfg.ckpt_path}")
    print("=" * 70)
    print(f"Corpus tokens: train={len(train_data):,}" + (f", val={len(eval_splits['val']):,}" if "val" in eval_splits else ""))
    print(f"Vocab size: {tokenizer.vocab_size:,}")

    model = MiniGPT(mcfg).to(tcfg.device)
    n_params = model.num_params()
    print(f"Model params: {n_params / 1e6:.2f}M ({n_params:,})")

    start_step = 0
    best_val: float | None = None
    if args.resume and os.path.exists(tcfg.ckpt_path):
        ckpt = torch.load(tcfg.ckpt_path, map_location=tcfg.device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        start_step = int(ckpt.get("step", 0))
        loaded_val = ckpt.get("val_loss")
        best_val = float(loaded_val) if loaded_val is not None else None
        if "rng_state" in ckpt:
            try:
                rng_state = ckpt["rng_state"]
                if isinstance(rng_state, torch.Tensor):
                    rng_state = rng_state.cpu()
                torch.set_rng_state(rng_state)
            except Exception as e:
                print(f"[warn] could not restore CPU RNG state: {e}")
        if torch.cuda.is_available() and "cuda_rng_state_all" in ckpt:
            try:
                cuda_states = []
                for state in ckpt["cuda_rng_state_all"]:
                    if isinstance(state, torch.Tensor):
                        state = state.detach().cpu().to(torch.uint8)
                    else:
                        state = torch.tensor(state, dtype=torch.uint8)
                    cuda_states.append(state)
                if cuda_states:
                    torch.cuda.set_rng_state_all(cuda_states[:torch.cuda.device_count()])
            except Exception as e:
                print(f"[warn] could not restore CUDA RNG state: {e}")
        print(f"[resume] loaded {tcfg.ckpt_path} @ step={start_step}, best_val={best_val}")

    if tcfg.use_compile:
        try:
            model = torch.compile(model)
            print("[ok] torch.compile applied")
        except Exception as e:
            print(f"[warn] torch.compile failed: {e}")

    base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    optimizer = optimizer_for(model, base_model, tcfg)
    if args.resume and args.resume_optimizer and os.path.exists(tcfg.ckpt_path):
        ckpt = torch.load(tcfg.ckpt_path, map_location=tcfg.device, weights_only=False)
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
    elif args.resume and os.path.exists(tcfg.ckpt_path):
        print("[resume] optimizer state skipped; continuing with fresh AdamW state")

    config_snapshot = {
        "variant": args.variant,
        "fold": args.fold,
        "model": asdict(mcfg),
        "train": {k: v for k, v in asdict(tcfg).items() if not k.startswith("_")},
        "paths": paths,
        "device": device_info(tcfg.device),
        "n_params": n_params,
    }
    with open(paths["config_path"], "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, ensure_ascii=False, indent=2)

    metrics = {
        "config": config_snapshot,
        "train_loss_step": [],
        "train_loss_value": [],
        "grad_norm": [],
        "iter_time_ms": [],
        "eval_step": [],
        "eval_train_loss": [],
        "eval_val_loss": [],
        "eval_train_ppl": [],
        "eval_val_ppl": [],
        "lr_step": [],
        "lr_value": [],
        "best_val_loss": best_val,
    }

    no_improve = 0
    t_start = time.time()
    last_eval_t = t_start
    amp_dtype = torch.bfloat16 if tcfg.use_amp and tcfg.device == "cuda" else torch.float32

    for step in range(start_step, tcfg.max_iters + 1):
        lr = lr_at(step, tcfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        metrics["lr_step"].append(step)
        metrics["lr_value"].append(lr)

        if step % tcfg.eval_interval == 0 or step == tcfg.max_iters:
            losses = estimate_losses(model, eval_splits, tcfg, mcfg)
            train_loss = losses["train"]
            val_loss = losses.get("val")
            metrics["eval_step"].append(step)
            metrics["eval_train_loss"].append(train_loss)
            metrics["eval_train_ppl"].append(math.exp(min(20, train_loss)))
            if val_loss is not None:
                metrics["eval_val_loss"].append(val_loss)
                metrics["eval_val_ppl"].append(math.exp(min(20, val_loss)))

            now = time.time()
            it_per_s = tcfg.eval_interval / max(1e-6, now - last_eval_t) if step > start_step else 0.0
            last_eval_t = now
            msg = (
                f"step {step:5d} | lr {lr:.2e} | train {train_loss:.4f}"
                + (f" | val {val_loss:.4f} | ppl {math.exp(min(20, val_loss)):.1f}" if val_loss is not None else "")
                + f" | {it_per_s:6.1f} it/s | elapsed {now - t_start:6.1f}s"
            )
            print(msg)
            append_log(tcfg.log_path, {"step": step, "lr": lr, **losses, "elapsed_s": now - t_start})

            should_save = False
            if val_loss is None:
                should_save = True
            elif best_val is None or val_loss < best_val:
                best_val = val_loss
                metrics["best_val_loss"] = best_val
                no_improve = 0
                should_save = True
            else:
                no_improve += 1

            if should_save:
                save_ckpt(tcfg.ckpt_path, model, optimizer, mcfg, tcfg, tokenizer,
                          step, best_val, args.variant, args.fold, paths)
            if val_loss is not None and no_improve >= tcfg.early_stop_patience:
                print(f"[early-stop] val_loss has not improved for {no_improve} evals")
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
    metrics["total_time_s"] = total
    metrics["best_val_loss"] = best_val
    if best_val is None and metrics["eval_train_loss"]:
        metrics["best_train_loss"] = min(metrics["eval_train_loss"])

    if args.fold == "final":
        save_ckpt(tcfg.ckpt_path, model, optimizer, mcfg, tcfg, tokenizer,
                  min(step, tcfg.max_iters), best_val, args.variant, args.fold, paths)

    with open(tcfg.metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    if metrics["eval_val_loss"]:
        plot_losses(metrics["eval_step"], metrics["eval_train_loss"], metrics["eval_val_loss"], tcfg.loss_curve_path)

    if args.sample:
        print("[sample] writing sample outputs...")
        if os.path.exists(tcfg.ckpt_path):
            best_ckpt = torch.load(tcfg.ckpt_path, map_location=tcfg.device, weights_only=False)
            (model._orig_mod if hasattr(model, "_orig_mod") else model).load_state_dict(best_ckpt["model_state"])
        write_samples(tcfg.samples_path, model, tokenizer, tcfg.device)

    print(f"\nTraining done in {total:.1f}s")
    print(f"Checkpoint: {tcfg.ckpt_path}")
    print(f"Metrics:    {tcfg.metrics_path}")


if __name__ == "__main__":
    main()
