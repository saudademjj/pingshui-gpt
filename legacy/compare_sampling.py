"""对比实验：不同采样策略在同一 prompt 下的生成效果

输出到 outputs/sampling_comparison.txt
"""
from __future__ import annotations
import os
import sys
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, device_info
from tokenizer import CharTokenizer
from model import MiniGPT
from format_poem import pretty


def main():
    tcfg = TrainConfig()
    tok_path = os.path.join(os.path.dirname(tcfg.ckpt_path), "tokenizer.json")
    tokenizer = CharTokenizer.load(tok_path)
    ckpt = torch.load(tcfg.ckpt_path, map_location=tcfg.device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = MiniGPT(mcfg).to(tcfg.device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    print(f"Device: {device_info(tcfg.device)}")
    print(f"Model: {mcfg.n_layer}L/{mcfg.n_head}H/d={mcfg.n_embd}, val_loss={ckpt['val_loss']:.4f}")

    use_bos_eos = "\uE000" in tokenizer.stoi and "\uE001" in tokenizer.stoi

    prompts = ["春风", "明月", "山中"]
    strategies = [
        ("greedy",            dict(temperature=0.0)),
        ("temperature=0.7",   dict(temperature=0.7)),
        ("temperature=1.2",   dict(temperature=1.2)),
        ("top-k=5  T=0.9",    dict(temperature=0.9, top_k=5)),
        ("top-k=20 T=0.9",    dict(temperature=0.9, top_k=20)),
        ("top-p=0.9 T=0.9",   dict(temperature=0.9, top_p=0.9)),
        ("top-k=20 +rep=1.15", dict(temperature=0.9, top_k=20, repetition_penalty=1.15)),
    ]

    out_lines = []
    for prompt in prompts:
        out_lines.append(f"\n{'=' * 60}\nprompt: 「{prompt}」\n{'=' * 60}")
        for name, kwargs in strategies:
            torch.manual_seed(2026)  # 固定随机种子，公平对比
            if use_bos_eos:
                input_ids = [tokenizer.bos_id] + tokenizer.encode(prompt)
                kwargs = {**kwargs, "eos_id": tokenizer.eos_id, "min_new_tokens": 12}
            else:
                input_ids = tokenizer.encode(prompt)
            ids = torch.tensor([input_ids], dtype=torch.long, device=tcfg.device)
            out = model.generate(ids, max_new_tokens=80, **kwargs)
            text = tokenizer.decode(out[0].tolist())
            out_lines.append(f"\n[{name}]\n{pretty(text, max_line=20)}")

    out_path = os.path.join("outputs", "sampling_comparison.txt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    content = "\n".join(out_lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(content)
    print(f"\n[ok] saved to {out_path}")


if __name__ == "__main__":
    main()
