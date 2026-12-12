"""文本生成脚本（支持近体诗、古体诗、宋词词牌、平水韵 Decode v3 与多维重排序）

用法：
    python src/generate.py --prompt "孤舟" --format 5jj --constrained --n 3
    python src/generate.py --prompt "秋夜" --format 7jj --constrained --rerank 5
    python src/generate.py --prompt "春风" --format ci --cipai 浣溪沙 --n 2
    python src/generate.py --prompt "登楼" --format 7lv --ckpt checkpoints/v12_modern_100m_grpo.safetensors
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

# 格式前缀 token 统一从 tokenizer 导入
from tokenizer import (
    BOS_TOKEN,
    CIPAI_SEP_TOKEN,
    EOS_TOKEN,
    FMT_ALL_TOKEN_MAP as _FMT_ALL_TOKEN,
    FMT_TOKEN_MAP as _FMT_TOKEN,
    RHYME_TOKEN_MAP as _RHYME_TOKEN,
    TITLE_SEP_TOKEN,
    TONE_TOKEN_MAP,
)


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
        "--format", choices=list(_FMT_ALL_TOKEN.keys()), default=None,
        help="体裁/格式条件：5jj=五绝 7jj=七绝 5lv=五律 7lv=七律 gushi=古体 ci=宋词 qu=曲"
    )
    ap.add_argument(
        "--cipai", type=str, default="",
        help="宋词词牌名（配合 --format ci 使用，如 浣溪沙/水调歌头/蝶恋花/鹧鸪天）"
    )
    ap.add_argument(
        "--rhyme", type=int, default=None, choices=list(range(1, 15)),
        help="韵部条件生成（需要 v8 模型）：《中华新韵》十四韵编号 1-14"
             "（1麻 2波 3皆 4开 5微 6豪 7尤 8寒 9文 10唐 11庚 12齐 13支 14姑）"
    )
    ap.add_argument(
        "--tone", type=int, default=None, choices=list(range(1, 6)),
        help="平仄谱条件（v9–v12）：1平起入韵 2平起不入韵 3仄起入韵 4仄起不入韵 5自由"
    )
    ap.add_argument(
        "--constrained", action="store_true",
        help="启用平水韵格律约束解码 v3（句末锁韵 + 句内 2/4/6 平仄 + 禁三平调/重韵/同句重字），"
             "需配合近体格式（5jj/7jj/5lv/7lv）与平水韵表 --pingshui。"
    )
    ap.add_argument(
        "--no-inner-tone", dest="inner_tone", action="store_false", default=True,
        help="在 --constrained 模式下关闭 v11 句内 2/4/6 平仄与防三平调约束（退回 v10 句末约束）"
    )
    ap.add_argument(
        "--rerank", type=int, default=1,
        help="重排序候选数（N>1 时生成 N 条候选并用复合格律/连贯/雅俗分择优，推荐 5）"
    )
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json",
                    help="平水韵表路径（约束解码与重排序用）")
    return ap.parse_args()


def _resolve_default_paths(ckpt_arg: str | None, tok_arg: str | None, fallback_ckpt: str) -> tuple[str, str]:
    if ckpt_arg:
        ckpt_path = ckpt_arg
    else:
        for cand in (
            "checkpoints/v20_ultra_gspo_r1.safetensors",
            "checkpoints/v20_ultra/v20_ultra_gspo_r1.safetensors",
            "checkpoints/v20_apex_ultra_crown.safetensors",
            "checkpoints/v20_ultra/v20_apex_ultra_crown.safetensors",
            "checkpoints/v20_apex_frontier.safetensors",
            "checkpoints/v20/v20_apex_frontier.safetensors",
            "checkpoints/v16_mhc_engram_140m_dapo.safetensors",
            "checkpoints/v16/v16_mhc_engram_140m_dapo.safetensors",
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
        if any(tag in ckpt_path for tag in ("v20", "v19", "v18", "v17", "v16", "v15", "v14", "v13", "v12", "v11", "v10")):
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
        if args.format in FORMAT_SPEC:
            print(f"Format={args.format} ({FORMAT_SPEC[args.format][0]}言{FORMAT_SPEC[args.format][1]}句)")
        else:
            extra = f" cipai={args.cipai}" if args.cipai else ""
            print(f"Format={args.format}{extra}")
    print()

    # ---- v9–v12 格律约束解码分支（Decode v3 + 可选多维重排序）----
    if args.constrained:
        if args.format not in FORMAT_SPEC:
            print("[error] --constrained 需要指定近体格式 --format（5jj/7jj/5lv/7lv）")
            return
        from pingshui import PingshuiTable
        from constrained_decode import VocabMasks, constrained_generate
        if not os.path.exists(args.pingshui):
            print(f"[error] 找不到平水韵表 {args.pingshui}，请先运行 python src/pingshui.py")
            return
        ps = PingshuiTable.load(args.pingshui)
        masks = VocabMasks.build(tokenizer, ps, device=tcfg.device)
        use_title = TITLE_SEP_TOKEN in tokenizer.stoi
        eff_tone = args.tone if args.tone in (1, 2, 3, 4) else (
            (3 if args.format.startswith("7") else 1) if args.inner_tone else None
        )
        ranker = None
        score_fn = None
        if args.rerank > 1:
            from build_v11_pref_pairs import score_poem_rule
            from coherence_ranker import MultiDimRanker
            syn_path = "data/v10/synonym_fields.json"
            ng_path = "data/v10/diction_ngram.json"
            ranker = MultiDimRanker(
                synonym_path=syn_path if os.path.isfile(syn_path) else "",
                ngram_path=ng_path if os.path.isfile(ng_path) else "",
            )
            score_fn = score_poem_rule
        print(
            f"[constrained v3] 平水韵约束解码 | rhyme=auto | tone={eff_tone} | "
            f"inner_tone={'on' if args.inner_tone else 'off'} | rerank={args.rerank} | "
            f"title_slot={'on' if use_title else 'off'}"
        )
        for i in range(args.n):
            n_cand = max(1, args.rerank)
            best_text, best_st, best_sc = "", None, None
            for _ in range(n_cand):
                text, st = constrained_generate(
                    model, tokenizer, masks, args.format,
                    rhyme_mode="auto", pingshui=ps,
                    tone_pattern=eff_tone,
                    title=(args.prompt if use_title else ""),
                    prompt=("" if use_title else args.prompt),
                    temperature=args.temperature, top_k=args.k,
                    repetition_penalty=args.rep_penalty, max_new_tokens=max(args.max_new, 100),
                    enforce_inner_tone=args.inner_tone,
                    device=tcfg.device,
                )
                if score_fn is not None and ranker is not None:
                    sc = score_fn(text, args.format, args.prompt, ps, ranker, tone_pattern=eff_tone)
                    if best_sc is None or sc["r_rule"] > best_sc["r_rule"]:
                        best_text, best_st, best_sc = text, st, sc
                else:
                    best_text, best_st = text, st
            ok = validate_format(best_text, args.format)
            status = "OK 格式合规" if ok else "FAIL 格式不符"
            extra = (
                f" | R_rule={best_sc['r_rule']:.4f} strict={best_sc['strict_ok']} inner={best_sc['inner_score']:.2f}"
                if best_sc is not None else ""
            )
            print(f"--- sample {i + 1} [{status}{extra}] ---")
            print(pretty(best_text, max_line=20))
            if best_st and (best_st.relaxed_rhyme or best_st.relaxed_level or best_st.fell_back):
                print(f"  [约束放松: 韵={best_st.relaxed_rhyme} 平仄={best_st.relaxed_level} 兜底={best_st.fell_back}]")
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

    # 格式/体裁 token（v6–v12）
    fmt_tok_id = None
    if args.format:
        fmt_char = _FMT_ALL_TOKEN.get(args.format)
        if fmt_char and fmt_char in tokenizer.stoi:
            fmt_tok_id = tokenizer.stoi[fmt_char]
        else:
            print(f"[warn] 当前模型词表中没有格式 token [{args.format}]，忽略格式约束。"
                  f"请使用 v10+ 词表（checkpoints/tokenizer_v10.json）。")

    # 韵部 token（v8 模型）
    rhyme_tok_id = None
    if args.rhyme:
        rhyme_char = _RHYME_TOKEN.get(args.rhyme)
        if rhyme_char and rhyme_char in tokenizer.stoi:
            rhyme_tok_id = tokenizer.stoi[rhyme_char]
            print(f"Rhyme=韵部 {args.rhyme}")
        else:
            print(f"[warn] 当前模型词表中没有韵部 token [{args.rhyme}]，忽略韵律约束。")

    # 平仄谱 token + 词牌/标题分隔（v9–v12）
    tone_tok_id = None
    if args.tone and args.format != "ci":
        tone_char = TONE_TOKEN_MAP.get(args.tone)
        if tone_char and tone_char in tokenizer.stoi:
            tone_tok_id = tokenizer.stoi[tone_char]
            print(f"Tone=平仄谱 {args.tone}")
        else:
            print(f"[warn] 当前模型词表中没有平仄谱 token [{args.tone}]，忽略。")
    use_cipai_slot = bool(args.cipai) and CIPAI_SEP_TOKEN in tokenizer.stoi
    cipai_sep_id = tokenizer.stoi.get(CIPAI_SEP_TOKEN)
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
            if use_cipai_slot:
                input_ids += tokenizer.encode(args.cipai)
                input_ids.append(cipai_sep_id)
            # v9+：prompt 作为标题主题放入 [TITLE] 槽，正文从空开始生成
            if use_title_slot:
                if args.prompt:
                    input_ids += tokenizer.encode(args.prompt)
                    input_ids.append(title_sep_id)
            else:
                input_ids += tokenizer.encode(args.prompt)
        else:
            input_ids = tokenizer.encode(args.prompt)

        ids = torch.tensor([input_ids], dtype=torch.long, device=tcfg.device)
        out = model.generate(ids, max_new_tokens=args.max_new, **kwargs)
        # 仅解码正文（跳过前缀条件 token 与标题/词牌文字）
        gen_ids = out[0, len(input_ids):].tolist() if (use_title_slot or use_cipai_slot) else out[0].tolist()
        text = tokenizer.decode(gen_ids)

        # 格式/词牌验证提示
        if args.format == "ci" and args.cipai:
            from prosody_inner import validate_cipai
            ci_res = validate_cipai(text, args.cipai)
            status = (
                f"OK 词牌精确合谱 ({args.cipai})"
                if ci_res["exact"]
                else f"词牌分={ci_res['score']:.2f} ({args.cipai})"
            )
            print(f"--- sample {i + 1} [{status}] ---")
        elif args.format in FORMAT_SPEC:
            ok = validate_format(text, args.format)
            status = "OK 格式合规" if ok else "FAIL 格式不符"
            print(f"--- sample {i + 1} [{status}] ---")
        else:
            print(f"--- sample {i + 1} ---")
        print(pretty(text, max_line=20))
        print()


if __name__ == "__main__":
    main()
