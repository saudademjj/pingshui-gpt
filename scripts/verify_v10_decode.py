"""快速验证 v10 P0+B′：在现成 v9 模型上对比 baseline vs 升级约束解码的
「严口径出韵率 / 完全合律率」，证明 B′ 把隐性出韵压到 <3%。

仅 CPU/MPS 即可跑（每格式少量样本），用于本机准备阶段的收益量化。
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
from constrained_decode import VocabMasks, constrained_generate, ConstraintStats
from format_poem import trim_to_format, validate_format
from model import MiniGPT
from pingshui import PingshuiTable
import prosody_pingshui as psd
from tokenizer import CharTokenizer, EOS_TOKEN, TITLE_SEP_TOKEN


PROMPTS = ["春风", "明月", "山中", "孤舟", "秋夜", "江南", "落花", "寒山"]
FORMATS = ["5jj", "7jj", "5lv", "7lv"]
# 评测谱式：平起入韵 / 仄起入韵（首句入韵，最能暴露隐性出韵）
TONES = [1, 3]


def baseline_text(model, tok, device, prompt, fmt, tone, seed, max_new=160):
    torch.manual_seed(seed)
    ids = [tok.bos_id]
    fid = tok.fmt_id(fmt)
    if fid is not None:
        ids.append(fid)
    tid = tok.tone_id(tone)
    if tid is not None:
        ids.append(tid)
    if TITLE_SEP_TOKEN in tok.stoi:
        ids += tok.encode(prompt)
        ids.append(tok.stoi[TITLE_SEP_TOKEN])
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=max_new, temperature=0.9, top_k=20,
                         repetition_penalty=1.15,
                         eos_id=tok.eos_id if EOS_TOKEN in tok.stoi else None,
                         min_new_tokens=12)
    return tok.decode(out[0].tolist())


def run(model, tok, masks, ps, device, mode, per_format, max_new):
    n = strict_oor = perfect = fmt_ok = 0
    cstats = ConstraintStats()
    for fmt in FORMATS:
        i = 0
        got = 0
        while got < per_format:
            prompt = PROMPTS[i % len(PROMPTS)]
            tone = TONES[i % len(TONES)]
            seed = 2026 + i * 131
            if mode == "baseline":
                text = baseline_text(model, tok, device, prompt, fmt, tone, seed, max_new)
            else:
                use_title = TITLE_SEP_TOKEN in tok.stoi
                text, _ = constrained_generate(
                    model, tok, masks, fmt, rhyme_mode="auto", pingshui=ps,
                    tone_pattern=tone,
                    title=(prompt if use_title else ""),
                    prompt=("" if use_title else prompt),
                    temperature=0.9, top_k=20, repetition_penalty=1.15,
                    max_new_tokens=max_new, device=device, stats=cstats)
            trimmed = trim_to_format(text, fmt)
            a = psd.analyze_poem({"format": fmt, "text": trimmed}, ps, strict=True)
            n += 1
            got += 1
            i += 1
            if validate_format(trimmed, fmt):
                fmt_ok += 1
            if a is not None:
                strict_oor += int(a["out_of_rhyme"])
                perfect += int(a["perfect_ge"])
    return {
        "mode": mode, "n": n,
        "format_ok_rate": fmt_ok / n,
        "strict_out_of_rhyme_rate": strict_oor / n,
        "strict_perfect_ge_rate": perfect / n,
        "relax": {"rhyme": cstats.relaxed_rhyme, "level": cstats.relaxed_level,
                  "fallback": cstats.fell_back},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/mini_gpt_v9.pt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v9.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--per_format", type=int, default=10)
    ap.add_argument("--max_new", type=int, default=160)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = MiniGPT(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tok = CharTokenizer.load(args.tokenizer)
    ps = PingshuiTable.load(args.pingshui)
    masks = VocabMasks.build(tok, ps, device=device)

    print(f"device={device} per_format={args.per_format}")
    for mode in ("baseline", "constrained"):
        r = run(model, tok, masks, ps, device, mode, args.per_format, args.max_new)
        print(f"[{mode:11s}] n={r['n']:3d} fmt={r['format_ok_rate']*100:5.1f}% "
              f"严出韵={r['strict_out_of_rhyme_rate']*100:5.1f}% "
              f"严合律={r['strict_perfect_ge_rate']*100:5.1f}% relax={r['relax']}")


if __name__ == "__main__":
    main()
