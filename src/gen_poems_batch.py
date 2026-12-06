"""批量生成诗歌脚本（用于 v7 / v8 各生成 100 首，供人工/专业打分）。

设计目标：
- v7：格式条件生成（5jj/7jj/5lv/7lv），每种格式 25 首，共 100 首。
- v8：格式 + 韵部条件生成（额外指定《中华新韵》韵部），每种格式 25 首，共 100 首。
- 采样参数与项目统一评测保持一致：temperature=0.9, top_k=20, rep_penalty=1.15。
- 每首使用确定性 seed，可完全复现。
- 输出 JSONL（结构化，便于打分）+ TXT（便于人工阅读）。

用法：
    python src/gen_poems_batch.py --ckpt checkpoints/mini_gpt_v7.pt \
        --tokenizer checkpoints/tokenizer_v7.json --model v7 \
        --out_jsonl outputs/judge/v7_100.jsonl --out_txt outputs/judge/v7_100.txt

    python src/gen_poems_batch.py --ckpt checkpoints/mini_gpt_v8.pt \
        --tokenizer checkpoints/tokenizer_v8.json --model v8 --use_rhyme \
        --out_jsonl outputs/judge/v8_100.jsonl --out_txt outputs/judge/v8_100.txt
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, device_info
from tokenizer import (BOS_TOKEN, EOS_TOKEN, FMT_TOKEN_MAP, RHYME_TOKEN_MAP,
                       CharTokenizer)
from model import MiniGPT
from format_poem import FORMAT_SPEC, pretty, trim_to_format, validate_format, split_phrases

# 韵部编号 -> 名称（《中华新韵》十四韵）
RHYME_NAMES = {
    1: "麻", 2: "波", 3: "皆", 4: "开", 5: "微", 6: "豪", 7: "尤",
    8: "寒", 9: "文", 10: "唐", 11: "庚", 12: "齐", 13: "支", 14: "姑",
}

# 20 个固定意象提示词（与项目统一评测一致）
PROMPTS = [
    "春风", "明月", "山中", "白日", "孤舟", "秋夜", "江南", "千里",
    "落花", "寒山", "青云", "故乡", "长河", "烟雨", "松风", "碧水",
    "归雁", "远树", "清泉", "晚钟",
]
FORMATS = ["5jj", "7jj", "5lv", "7lv"]
# v8 评测请求的常见韵部（与 eval_v8_models 对齐）
RHYMES = [8, 9, 11, 12, 7, 10]


def load_model(ckpt_path: str, tokenizer: CharTokenizer, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    mcfg.vocab_size = tokenizer.vocab_size
    model = MiniGPT(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, mcfg, ckpt


def build_input_ids(tokenizer: CharTokenizer, fmt: str, rhyme: int | None, prompt: str) -> list[int]:
    ids = [tokenizer.bos_id]
    fmt_tok = FMT_TOKEN_MAP.get(fmt)
    if fmt_tok and fmt_tok in tokenizer.stoi:
        ids.append(tokenizer.stoi[fmt_tok])
    if rhyme is not None:
        rtok = RHYME_TOKEN_MAP.get(rhyme)
        if rtok and rtok in tokenizer.stoi:
            ids.append(tokenizer.stoi[rtok])
    ids += tokenizer.encode(prompt)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--model", required=True, help="标签：v7 / v8")
    ap.add_argument("--use_rhyme", action="store_true", help="启用韵部条件（v8）")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--per_format", type=int, default=25)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--rep_penalty", type=float, default=1.15)
    ap.add_argument("--max_new", type=int, default=140)
    ap.add_argument("--base_seed", type=int, default=20260530)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--out_txt", required=True)
    args = ap.parse_args()

    tcfg = TrainConfig()
    device = tcfg.device
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    print(f"Device: {device_info(device)}")
    tokenizer = CharTokenizer.load(args.tokenizer)
    model, mcfg, ckpt = load_model(args.ckpt, tokenizer, device)
    vloss = ckpt.get("val_loss")
    print(f"Model={args.model} vocab={tokenizer.vocab_size} "
          f"params={sum(p.numel() for p in model.parameters()):,} "
          f"step={ckpt.get('step')} val_loss={vloss}")
    print(f"use_rhyme={args.use_rhyme}")

    eos_id = tokenizer.eos_id if EOS_TOKEN in tokenizer.stoi else None

    rows = []
    idx = 0
    for fmt in FORMATS:
        for j in range(args.per_format):
            prompt = PROMPTS[idx % len(PROMPTS)]
            rhyme = RHYMES[idx % len(RHYMES)] if args.use_rhyme else None
            seed = args.base_seed + idx
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            input_ids = build_input_ids(tokenizer, fmt, rhyme, prompt)
            n_prompt = len(input_ids)
            ids = torch.tensor([input_ids], dtype=torch.long, device=device)
            out = model.generate(
                ids,
                max_new_tokens=args.max_new,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=None,
                repetition_penalty=args.rep_penalty,
                eos_id=eos_id,
                min_new_tokens=12,
            )
            out_ids = out[0].tolist()
            # 是否自然以 EOS 收束（在 prompt 之后生成的 token 里出现 eos_id）
            gen_ids = out_ids[n_prompt:]
            eos_ended = bool(eos_id is not None and eos_id in gen_ids)
            n_new_tokens = len(gen_ids)
            raw_text = tokenizer.decode(out_ids)
            text = trim_to_format(raw_text, fmt)
            compliant = validate_format(text, fmt)
            n_phrases = len(split_phrases(text))

            row = {
                "id": idx + 1,
                "model": args.model,
                "format": fmt,
                "format_desc": f"{FORMAT_SPEC[fmt][0]}言{'绝句' if FORMAT_SPEC[fmt][1]==4 else '律诗'}",
                "prompt": prompt,
                "rhyme_requested": rhyme,
                "rhyme_name": RHYME_NAMES.get(rhyme) if rhyme else None,
                "seed": seed,
                "text": text,
                "raw_text": raw_text,
                "pretty": pretty(text, max_line=20),
                "format_compliant": bool(compliant),
                "n_phrases": n_phrases,
                "eos_ended": eos_ended,
                "n_new_tokens": n_new_tokens,
            }
            rows.append(row)
            idx += 1

    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.out_txt) or ".", exist_ok=True)
    with open(args.out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(args.out_txt, "w", encoding="utf-8") as f:
        for r in rows:
            head = f"[{r['id']:03d}] {r['model']} | {r['format']}({r['format_desc']}) | prompt={r['prompt']}"
            if r["rhyme_requested"]:
                head += f" | 韵{r['rhyme_requested']}({r['rhyme_name']})"
            head += f" | 格式{'合规' if r['format_compliant'] else '不符'}"
            f.write(head + "\n")
            f.write(r["pretty"] + "\n\n")

    n_compliant = sum(r["format_compliant"] for r in rows)
    print(f"\n[ok] 生成 {len(rows)} 首，格式合规 {n_compliant}/{len(rows)} "
          f"({n_compliant/len(rows)*100:.1f}%)")
    print(f"[ok] JSONL: {args.out_jsonl}")
    print(f"[ok] TXT:   {args.out_txt}")


if __name__ == "__main__":
    main()
