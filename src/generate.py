"""文本生成脚本

用法：
    python src/generate.py --prompt "春风" --strategy topk --k 10 --temperature 0.9 --max_new 80
    python src/generate.py --prompt "孤舟" --strategy topp --p 0.9
    python src/generate.py --prompt "山中" --strategy greedy
    python src/generate.py --prompt "春风" --format 5jj   # 格式条件生成（v6 模型）
    python src/generate.py --prompt "明月" --format 7lv --ckpt checkpoints/mini_gpt_v6.pt
"""
from __future__ import annotations
import argparse
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig, device_info
from checkpoint import load_checkpoint
from tokenizer import CharTokenizer
from model import MiniGPT
from format_poem import pretty, validate_format, trim_to_format, FORMAT_SPEC

# 格式前缀 token（与 prepare_data_v6.py 保持一致）
# 格式前缀 token 统一从 tokenizer 导入
from tokenizer import BOS_TOKEN, EOS_TOKEN, FMT_TOKEN_MAP as _FMT_TOKEN, RHYME_TOKEN_MAP as _RHYME_TOKEN


def load_model(ckpt_path: str, device: str):
    ckpt = load_checkpoint(ckpt_path, device=device)
    mcfg_dict = ckpt["model_config"]
    mcfg = ModelConfig(**mcfg_dict)
    model = MiniGPT(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, mcfg, ckpt


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=str, default="春风", help="生成的开头文本")
    ap.add_argument("--strategy", choices=["greedy", "temperature", "topk", "topp"], default="topk")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--p", type=float, default=0.9)
    ap.add_argument("--max_new", type=int, default=80)
    ap.add_argument("--n", type=int, default=1, help="生成多少条")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--tokenizer", type=str, default=None)
    ap.add_argument("--rep_penalty", type=float, default=1.15, help="重复惩罚系数 (1.0=关闭)")
    ap.add_argument("--rep_window", type=int, default=32, help="重复惩罚回看窗口")
    ap.add_argument(
        "--format", choices=list(FORMAT_SPEC.keys()), default=None,
        help="格式条件生成（需要 v6 模型）：5jj=五言绝句 7jj=七言绝句 5lv=五律 7lv=七律"
    )
    ap.add_argument(
        "--rhyme", type=int, default=None, choices=list(range(1, 15)),
        help="韵部条件生成（需要 v8 模型）：《中华新韵》十四韵编号 1-14"
             "（1麻 2波 3皆 4开 5微 6豪 7尤 8寒 9文 10唐 11庚 12齐 13支 14姑）"
    )
    ap.add_argument(
        "--tone", type=int, default=None, choices=list(range(1, 6)),
        help="平仄谱条件（需要 v9 模型）：1平起入韵 2平起不入韵 3仄起入韵 4仄起不入韵 5自由"
    )
    ap.add_argument(
        "--constrained", action="store_true",
        help="启用格律约束解码（v9 主线B）：句末平仄屏蔽+禁重韵+禁同句重字+auto锁韵，"
             "保证格式/合律/不出韵。prompt 作为标题主题。需配合平水韵表 --pingshui。"
    )
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json",
                    help="平水韵表路径（约束解码用）")
    return ap.parse_args()


def _resolve_default_paths(ckpt_arg: str | None, tok_arg: str | None, fallback_ckpt: str) -> tuple[str, str]:
    if ckpt_arg:
        ckpt_path = ckpt_arg
    else:
        for cand in (
            "checkpoints/v12_modern_100m_grpo.safetensors",
            "checkpoints/v12/v12_modern_100m_grpo.safetensors",
            "checkpoints/v11_sm_grpo.safetensors",
            "checkpoints/v11/v11_sm_grpo.safetensors",
            "checkpoints/v10_sm_hq.safetensors",
            "checkpoints/v10_sm_hq.pt",
            "checkpoints/v10/v10_sm_hq.pt",
            "checkpoints/mini_gpt_v9.safetensors",
            "checkpoints/mini_gpt_v9.pt",
            fallback_ckpt,
        ):
            if os.path.exists(cand):
                ckpt_path = cand
                break
        else:
            ckpt_path = "checkpoints/v11_sm_grpo.safetensors"

    if tok_arg:
        tok_path = tok_arg
    else:
        name = os.path.basename(ckpt_path)
        parent = os.path.dirname(ckpt_path) or "checkpoints"
        candidates = []
        if any(tag in ckpt_path for tag in ("v12", "v11", "v10")):
            candidates += ["checkpoints/tokenizer_v10.json", os.path.join(parent, "tokenizer_v10.json")]
        elif "v9" in name:
            candidates += ["checkpoints/tokenizer_v9.json", os.path.join(parent, "tokenizer_v9.json")]
        candidates += [os.path.join(parent, "tokenizer.json"), "checkpoints/tokenizer_v10.json"]
        tok_path = next((p for p in candidates if os.path.exists(p)), candidates[0])
    return ckpt_path, tok_path


def main():
    args = parse_args()
    tcfg = TrainConfig()
    ckpt_path, tok_path = _resolve_default_paths(args.ckpt, args.tokenizer, tcfg.ckpt_path)
    if not os.path.exists(ckpt_path):
        print(f"[error] 找不到模型权重: {ckpt_path}")
        print("        请先运行: python scripts/download_weights.py")
        sys.exit(1)

    if args.seed is not None:
        torch.manual_seed(args.seed)

    print(f"Device: {device_info(tcfg.device)}")
    tokenizer = CharTokenizer.load(tok_path)
    model, mcfg, ckpt = load_model(ckpt_path, tcfg.device)
    val_loss = ckpt.get("val_loss")
    val_text = f"{val_loss:.4f}" if isinstance(val_loss, (int, float)) else "n/a"
    print(f"Loaded checkpoint @ step={ckpt.get('step')}, val_loss={val_text}")
    print(f"Strategy={args.strategy}, T={args.temperature}, k={args.k}, p={args.p}, max_new={args.max_new}")
    if args.format:
        print(f"Format={args.format} ({FORMAT_SPEC[args.format][0]}言{FORMAT_SPEC[args.format][1]}句)")
    print()

    # ---- v9 格律约束解码分支（主线 B）----
    if args.constrained:
        if not args.format:
            print("[error] --constrained 需要指定 --format（5jj/7jj/5lv/7lv）")
            return
        from pingshui import PingshuiTable
        from constrained_decode import VocabMasks, constrained_generate
        if not os.path.exists(args.pingshui):
            print(f"[error] 找不到平水韵表 {args.pingshui}，请先运行 python src/pingshui.py")
            return
        ps = PingshuiTable.load(args.pingshui)
        masks = VocabMasks.build(tokenizer, ps, device=tcfg.device)
        from tokenizer import TITLE_SEP_TOKEN
        use_title = TITLE_SEP_TOKEN in tokenizer.stoi
        print(f"[constrained] 平水韵约束解码 | rhyme=auto | title_slot={'on' if use_title else 'off'}")
        for i in range(args.n):
            text, st = constrained_generate(
                model, tokenizer, masks, args.format,
                rhyme_mode="auto", pingshui=ps,
                title=(args.prompt if use_title else ""),
                prompt=("" if use_title else args.prompt),
                temperature=args.temperature, top_k=args.k,
                repetition_penalty=args.rep_penalty, max_new_tokens=args.max_new,
                device=tcfg.device,
            )
            ok = validate_format(text, args.format)
            status = "OK 格式合规" if ok else "FAIL 格式不符"
            print(f"--- sample {i + 1} [{status}] ---")
            print(pretty(text, max_line=20))
            if st.relaxed_rhyme or st.relaxed_level or st.fell_back:
                print(f"  [约束放松: 韵={st.relaxed_rhyme} 平仄={st.relaxed_level} 兜底={st.fell_back}]")
            print()
        return

    if args.strategy == "greedy":
        kwargs = dict(temperature=0.0, top_k=None, top_p=None)
    elif args.strategy == "temperature":
        kwargs = dict(temperature=args.temperature, top_k=None, top_p=None)
    elif args.strategy == "topk":
        kwargs = dict(temperature=args.temperature, top_k=args.k, top_p=None)
    else:
        kwargs = dict(temperature=args.temperature, top_k=None, top_p=args.p)
    kwargs["repetition_penalty"] = args.rep_penalty
    kwargs["repetition_window"] = args.rep_window

    use_bos_eos = BOS_TOKEN in tokenizer.stoi and EOS_TOKEN in tokenizer.stoi
    if use_bos_eos:
        kwargs["eos_id"] = tokenizer.eos_id
        kwargs["min_new_tokens"] = 12

    # 格式 token（v6 模型）
    fmt_tok_id = None
    if args.format:
        fmt_char = _FMT_TOKEN.get(args.format)
        if fmt_char and fmt_char in tokenizer.stoi:
            fmt_tok_id = tokenizer.stoi[fmt_char]
        else:
            print(f"[warn] 当前模型词表中没有格式 token [{args.format}]，忽略格式约束。"
                  f"请使用 v6 模型（--ckpt checkpoints/mini_gpt_v6.pt）。")

    # 韵部 token（v8 模型）
    rhyme_tok_id = None
    if args.rhyme:
        rhyme_char = _RHYME_TOKEN.get(args.rhyme)
        if rhyme_char and rhyme_char in tokenizer.stoi:
            rhyme_tok_id = tokenizer.stoi[rhyme_char]
            print(f"Rhyme=韵部 {args.rhyme}")
        else:
            print(f"[warn] 当前模型词表中没有韵部 token [{args.rhyme}]，忽略韵律约束。"
                  f"请使用 v8 模型（--ckpt checkpoints/mini_gpt_v8.pt --tokenizer checkpoints/tokenizer_v8.json）。")

    # 平仄谱 token + 标题分隔（v9 模型）
    from tokenizer import TONE_TOKEN_MAP, TITLE_SEP_TOKEN
    tone_tok_id = None
    if args.tone:
        tone_char = TONE_TOKEN_MAP.get(args.tone)
        if tone_char and tone_char in tokenizer.stoi:
            tone_tok_id = tokenizer.stoi[tone_char]
            print(f"Tone=平仄谱 {args.tone}")
        else:
            print(f"[warn] 当前模型词表中没有平仄谱 token [{args.tone}]，忽略。请使用 v9 模型。")
    use_title_slot = TITLE_SEP_TOKEN in tokenizer.stoi
    title_sep_id = tokenizer.stoi.get(TITLE_SEP_TOKEN)

    for i in range(args.n):
        if use_bos_eos:
            input_ids = [tokenizer.bos_id]
            if fmt_tok_id is not None:
                input_ids.append(fmt_tok_id)
            if rhyme_tok_id is not None:
                input_ids.append(rhyme_tok_id)
            if tone_tok_id is not None:
                input_ids.append(tone_tok_id)
            # v9：prompt 作为标题主题放入 [TITLE] 槽，正文从空开始生成，
            # 避免把 prompt 当标题开头续写导致首句错位。
            if use_title_slot:
                input_ids += tokenizer.encode(args.prompt)
                input_ids.append(title_sep_id)
            else:
                input_ids += tokenizer.encode(args.prompt)
        else:
            input_ids = tokenizer.encode(args.prompt)

        ids = torch.tensor([input_ids], dtype=torch.long, device=tcfg.device)
        out = model.generate(ids, max_new_tokens=args.max_new, **kwargs)
        text = tokenizer.decode(out[0].tolist())

        # 格式验证提示
        if args.format:
            ok = validate_format(text, args.format)
            status = "OK 格式合规" if ok else "FAIL 格式不符"
            print(f"--- sample {i + 1} [{status}] ---")
        else:
            print(f"--- sample {i + 1} ---")
        print(pretty(text, max_line=20))
        print()


if __name__ == "__main__":
    main()
