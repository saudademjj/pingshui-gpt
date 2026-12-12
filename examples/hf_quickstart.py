#!/usr/bin/env python3
"""Minimal Hugging Face Hub quickstart for Pingshui-GPT (v11 29.4M through v20-Apex-Ultra 185.1M).

Prerequisites:
    pip install torch huggingface_hub

Usage:
    python examples/hf_quickstart.py --model v20_ultra_gspo_r1 --format 7lv --title 登楼
    python examples/hf_quickstart.py --model v20_ultra_gspo_r1 --format ci --cipai 水调歌头 --title 明月
    python examples/hf_quickstart.py --model v11_sm_grpo --format 7jj --title 秋夜 --constrained
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / "src").is_dir() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from checkpoint import load_checkpoint
from config import ModelConfig, pick_device
from constrained_decode import VocabMasks, constrained_generate
from format_poem import FORMAT_SPEC, pretty
from model import MiniGPT
from pingshui import PingshuiTable
from tokenizer import (
    CIPAI_SEP_TOKEN,
    FMT_ALL_TOKEN_MAP,
    TITLE_SEP_TOKEN,
    TONE_TOKEN_MAP,
    CharTokenizer,
)

HF_REPO = "lixdj/pingshui-gpt"
WEIGHT_FILES = {
    "v20_ultra_gspo_r1": "v20_ultra_gspo_r1.safetensors",
    "v20_apex_ultra_crown": "v20_apex_ultra_crown.safetensors",
    "v20_apex_frontier": "v20_apex_frontier.safetensors",
    "v16_mhc_dapo": "v16_mhc_engram_140m_dapo.safetensors",
    "v11_sm_grpo": "v11_sm_grpo.safetensors",
    "v12_modern_grpo": "v12_modern_100m_grpo.safetensors",
    "v10_sm_hq": "v10_sm_hq.safetensors",
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate classical Chinese poems directly from Hugging Face Hub.")
    ap.add_argument("--model", choices=list(WEIGHT_FILES), default="v11_sm_grpo")
    ap.add_argument("--format", choices=list(FMT_ALL_TOKEN_MAP), default="7jj")
    ap.add_argument("--title", default="秋夜")
    ap.add_argument("--cipai", default="", help="Song Ci tune pattern when --format ci (e.g. 浣溪沙)")
    ap.add_argument("--constrained", action="store_true", help="Enable Pingshui Decode v3 for regulated verse")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()

    ckpt_path = hf_hub_download(repo_id=HF_REPO, filename=WEIGHT_FILES[args.model])
    tok_path = hf_hub_download(repo_id=HF_REPO, filename="tokenizer_v10.json")

    tok = CharTokenizer.load(tok_path)
    ckpt = load_checkpoint(ckpt_path, device=device)
    model = MiniGPT(ModelConfig(**ckpt["model_config"])).to(device).eval()
    model.load_state_dict(ckpt["model_state"])

    if args.constrained and args.format in FORMAT_SPEC:
        ps_path = hf_hub_download(repo_id=HF_REPO, filename="pingshui_table.json")
        ps = PingshuiTable.load(ps_path)
        masks = VocabMasks.build(tok, ps, device=device)
        tone = 3 if args.format.startswith("7") else 1
        text, _ = constrained_generate(
            model, tok, masks, args.format,
            rhyme_mode="auto", pingshui=ps, tone_pattern=tone,
            title=args.title, prompt="",
            temperature=args.temperature, top_k=args.top_k,
            enforce_inner_tone=True, device=device,
        )
    else:
        ids = [tok.bos_id, tok.stoi[FMT_ALL_TOKEN_MAP[args.format]]]
        if args.format in FORMAT_SPEC:
            ids.append(tok.stoi[TONE_TOKEN_MAP[3 if args.format.startswith("7") else 1]])
        if args.cipai and CIPAI_SEP_TOKEN in tok.stoi:
            ids += tok.encode(args.cipai) + [tok.stoi[CIPAI_SEP_TOKEN]]
        if args.title and TITLE_SEP_TOKEN in tok.stoi:
            ids += tok.encode(args.title) + [tok.stoi[TITLE_SEP_TOKEN]]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model.generate(
            x, max_new_tokens=160, temperature=args.temperature, top_k=args.top_k,
            repetition_penalty=1.15, eos_id=tok.eos_id, min_new_tokens=12,
        )
        text = tok.decode(out[0, len(ids):].tolist())

    header = f"{args.model} | {args.format}" + (f" · {args.cipai}" if args.cipai else "") + f" · {args.title}"
    print(f"=== {header} ===")
    print(pretty(text, max_line=20))


if __name__ == "__main__":
    main()
