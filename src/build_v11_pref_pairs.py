#!/usr/bin/env python3
"""v11 主线 J：MI300X 分时「大 Batch 候选采样 -> 32B/70B 裁判打分」偏好对管线。

为什么拆成 `sample` 与 `judge` 两个独立子命令？
1. 解决显存冲突：单卡 MI300X 上 vLLM 70B 默认吃 ~148–172GB 显存，与 PyTorch 同卡并发极易 OOM；
   分时运行后：Step 1 独占 GPU 大 Batch 采样写盘 -> Step 2 独占 GPU 拉起 Qwen3-32B / Qwen2.5-72B
   并发打分并配对 -> 停掉 vLLM 释放全部 192GB -> Step 3 跑万级 DPO + GRPO。
2. 解决吞吐瓶颈：`sample` 默认以大 batch（如 batch=128）批量 `model.generate` 生成主要候选
   （比 `batch=1` 串行约束解码快 50 倍以上，且天然提供真实出韵/孤平/病句负样本），
   同时支持近体四体裁（5jj/7jj/5lv/7lv）与宋词 16 词牌（ci + [CIPAI]）。

用法：
    # 1) 独占 GPU 大 Batch 采样候选并算硬规则分
    python src/build_v11_pref_pairs.py sample \
      --ckpt checkpoints/v10_sm_hq.safetensors --n-prompts 4000 --k 8 \
      --out data/v11/candidates.jsonl

    # 2) （可选拉起 vLLM 后）并发打分并导出万级 DPO 偏好对
    python src/build_v11_pref_pairs.py judge \
      --candidates data/v11/candidates.jsonl --out data/v11/pref_pairs.jsonl \
      --judge-base-url http://127.0.0.1:8000/v1 --judge-model Qwen/Qwen3-32B
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from checkpoint import load_checkpoint
from coherence_ranker import MultiDimRanker
from config import ModelConfig, pick_device
from constrained_decode import VocabMasks, constrained_generate
from format_poem import FORMAT_SPEC, validate_format
from model import MiniGPT
from pingshui import PingshuiTable
from prosody_inner import CIPAI_SPECS, analyze_inner_prosody, validate_cipai
import prosody_pingshui as psd
from tokenizer import (
    CIPAI_SEP_TOKEN, EOS_TOKEN, FMT_ALL_TOKEN_MAP, TITLE_SEP_TOKEN, CharTokenizer,
)


DEFAULT_TITLES = [
    "春风", "明月", "孤舟", "寒山", "山中", "千里", "故乡", "秋夜", "江南", "落花",
    "松风", "烟雨", "长河", "白日", "青云", "暮春", "初雪", "夜泊", "登楼", "送别",
    "梅花", "竹林", "渔父", "边塞", "长安", "潇湘", "秋思", "幽居", "听雨", "访僧",
    "西湖", "晚晴", "残照", "归雁", "古寺", "清溪", "月夜", "寒食", "重阳", "中秋",
]


def load_titles(poems_jsonl: Optional[str], n_prompts: int, seed: int) -> tuple[list[str], int]:
    """返回 (采样标题列表, 真实去重词库大小)。"""
    rng = random.Random(seed)
    pool: list[str] = []
    if poems_jsonl and os.path.isfile(poems_jsonl):
        seen: set[str] = set()
        with open(poems_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                t = str(rec.get("title") or "").strip()
                if 2 <= len(t) <= 6 and t not in seen and all("\u4e00" <= c <= "\u9fff" for c in t):
                    seen.add(t)
                    pool.append(t)
                    if len(pool) >= max(n_prompts * 2, 12000):
                        break
    if not pool:
        pool = list(DEFAULT_TITLES)
    rng.shuffle(pool)
    out = [pool[i % len(pool)] for i in range(n_prompts)]
    return out, len(pool)


def build_prefix_ids(
    tok: CharTokenizer,
    fmt: str,
    title: str,
    tone: Optional[int] = None,
    cipai: str = "",
) -> list[int]:
    ids = [tok.bos_id]
    fchar = FMT_ALL_TOKEN_MAP.get(fmt)
    if fchar and fchar in tok.stoi:
        ids.append(tok.stoi[fchar])
    if fmt != "ci" and tone is not None and hasattr(tok, "tone_id"):
        tid = tok.tone_id(tone)
        if tid is not None:
            ids.append(tid)
    if cipai and CIPAI_SEP_TOKEN in tok.stoi:
        ids += tok.encode(cipai) + [tok.stoi[CIPAI_SEP_TOKEN]]
    if title and TITLE_SEP_TOKEN in tok.stoi:
        ids += tok.encode(title) + [tok.stoi[TITLE_SEP_TOKEN]]
    return ids


def score_poem_rule(
    text: str,
    fmt: str,
    title: str,
    ps: PingshuiTable,
    ranker: MultiDimRanker,
    tone_pattern: Optional[int] = None,
    cipai: str = "",
) -> dict:
    """计算可验证复合硬规则分 R_rule ∈ [0, 1]（统一支持近体四体裁与宋词词牌）。"""
    coh = ranker.score_full(text, fmt=("" if fmt == "ci" else fmt), title=title)
    diction_component = max(0.0, min(1.0, 1.0 - min(coh.ood_bigram_rate * 4.0, 1.0)))

    if fmt == "ci":
        ci_res = validate_cipai(text, cipai)
        ci_score = float(ci_res["score"])
        r_rule = 0.55 * ci_score + 0.25 * diction_component + 0.20 * coh.diversity
        return {
            "r_rule": round(r_rule, 4),
            "fmt_ok": bool(ci_res["exact"]),
            "strict_ok": bool(ci_res["exact"]),
            "out_of_rhyme": False,
            "inner_score": ci_score,
            "guping": 0,
            "san_ping": 0,
            "semantic_parallel": False,
            "ood_bigram": round(coh.ood_bigram_rate, 4),
            "qcjh": round(coh.qcjh_score, 4),
        }

    fmt_ok = 1.0 if validate_format(text, fmt) else 0.0
    a = psd.analyze_poem({"format": fmt, "text": text}, ps, strict=True)
    strict_ok = 1.0 if (a and a.get("perfect_ge")) else 0.0
    oor = bool(a.get("out_of_rhyme")) if a else True

    inner = analyze_inner_prosody(text, fmt, ps, tone_pattern=tone_pattern)
    inner_score = inner.score if inner is not None else 0.0
    guping = len(inner.guping_lines) if inner is not None else 0
    san_ping = len(inner.san_ping_lines) if inner is not None else 0

    coh_component = max(
        0.0,
        min(
            1.0,
            coh.qcjh_score
            - (0.45 if coh.semantic_parallel else 0.0)
            - (0.40 if coh.has_conflict else 0.0)
            - (0.25 if coh.abrupt_referent else 0.0),
        ),
    )
    r_rule = (
        0.25 * fmt_ok
        + 0.25 * strict_ok
        + 0.20 * inner_score
        + 0.15 * coh_component
        + 0.15 * diction_component
    )
    return {
        "r_rule": round(r_rule, 4),
        "fmt_ok": bool(fmt_ok),
        "strict_ok": bool(strict_ok),
        "out_of_rhyme": oor,
        "inner_score": inner_score,
        "guping": guping,
        "san_ping": san_ping,
        "semantic_parallel": coh.semantic_parallel,
        "ood_bigram": round(coh.ood_bigram_rate, 4),
        "qcjh": round(coh.qcjh_score, 4),
    }


def _batch_generate_free(
    model: MiniGPT,
    tok: CharTokenizer,
    prefix_ids: list[int],
    k: int,
    max_new: int,
    temperature: float,
    top_k: int,
    device: str,
) -> list[str]:
    """单题 K 候选一次批量前向生成（GPU 满并发）。"""
    if k <= 0:
        return []
    eos_id = tok.eos_id if EOS_TOKEN in tok.stoi else None
    x = torch.tensor([prefix_ids] * k, dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens=max_new,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=1.15,
            eos_id=eos_id,
            min_new_tokens=16,
        )
    plen = len(prefix_ids)
    texts: list[str] = []
    for b in range(k):
        comp = out[b, plen:].tolist()
        if eos_id is not None and eos_id in comp:
            comp = comp[: comp.index(eos_id)]
        texts.append(tok.decode(comp).strip())
    return texts


def cmd_sample(args: argparse.Namespace) -> None:
    device = pick_device()
    torch.manual_seed(args.seed)
    tok = CharTokenizer.load(args.tokenizer)
    ckpt = load_checkpoint(args.ckpt, device=device)
    model = MiniGPT(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    ps = PingshuiTable.load(args.pingshui)
    masks = VocabMasks.build(tok, ps, device=device) if args.k_constrained > 0 else None
    ranker = MultiDimRanker(
        synonym_path=args.synonym_fields if os.path.isfile(args.synonym_fields) else "",
        ngram_path=args.diction_ngram if os.path.isfile(args.diction_ngram) else "",
    )
    if not ranker.bigrams:
        print("[warn] diction_ngram.json missing; OOD bigram score will be 0.0. Run build_diction_ngram.py first.")

    titles, pool_size = load_titles(args.poems_jsonl, args.n_prompts, args.seed)
    print(f"[sample] loaded title pool={pool_size}, n_prompts={args.n_prompts}, k_free={args.k_free}, k_constrained={args.k_constrained}, ci_ratio={args.ci_ratio}")

    jinti_fmts = list(FORMAT_SPEC.keys())
    cipai_list = list(CIPAI_SPECS.keys())
    has_ci_tok = (FMT_ALL_TOKEN_MAP["ci"] in tok.stoi) and (CIPAI_SEP_TOKEN in tok.stoi)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with out_path.open("w", encoding="utf-8") as fout:
        for idx, title in enumerate(titles):
            use_ci = has_ci_tok and args.ci_ratio > 0 and ((idx % 100) / 100.0 < args.ci_ratio)
            if use_ci:
                fmt = "ci"
                tone = None
                cipai = cipai_list[idx % len(cipai_list)]
                max_new = min(140, sum(CIPAI_SPECS[cipai]) + 28)
            else:
                fmt = jinti_fmts[idx % len(jinti_fmts)]
                tone = (idx % 4) + 1
                cipai = ""
                max_new = 36 if fmt == "5jj" else (48 if fmt == "7jj" else (64 if fmt == "5lv" else 88))

            prefix_ids = build_prefix_ids(tok, fmt, title, tone=tone, cipai=cipai)
            raw_texts = _batch_generate_free(
                model, tok, prefix_ids, args.k_free, max_new,
                args.temperature, args.top_k, device,
            )

            # 对近体诗可选补少量约束解码强正样本
            if fmt != "ci" and args.k_constrained > 0 and masks is not None:
                for j in range(args.k_constrained):
                    txt, _ = constrained_generate(
                        model, tok, masks, fmt,
                        rhyme_mode="auto", pingshui=ps,
                        tone_pattern=tone, title=title, prompt="",
                        temperature=args.temperature, top_k=args.top_k,
                        enforce_inner_tone=(args.enforce_inner_tone and j % 2 == 0),
                        device=device,
                    )
                    raw_texts.append(txt)

            cands = []
            seen: set[str] = set()
            for txt in raw_texts:
                if not txt or txt in seen:
                    continue
                seen.add(txt)
                meta = score_poem_rule(txt, fmt, title, ps, ranker, tone_pattern=tone, cipai=cipai)
                meta["text"] = txt
                cands.append(meta)

            fout.write(json.dumps({
                "fmt": fmt, "tone": tone, "cipai": cipai, "title": title, "candidates": cands,
            }, ensure_ascii=False) + "\n")

            if (idx + 1) % 200 == 0 or (idx + 1) == len(titles):
                print(f"[sample] {idx + 1}/{len(titles)} prompts elapsed={time.time()-t0:.1f}s", flush=True)

    print(f"[ok] wrote candidate groups -> {out_path}")


def query_llm_judge(
    base_url: str,
    model: str,
    api_key: str,
    title: str,
    fmt: str,
    text: str,
    cipai: str = "",
    timeout: float = 30.0,
) -> Optional[float]:
    """调用本地 vLLM 裁判打 1-10 诗学分并归一化到 [0, 1]。

    默认推荐 Apache-2.0 许可的 `Qwen/Qwen3-32B`（或 `Qwen/Qwen2.5-32B-Instruct`）；
    若选用受专属协议约束的模型（如 `Qwen2.5-72B-Instruct`），请遵守其输出再训练署名条款。
    """
    genre = f"词牌《{cipai}》" if fmt == "ci" else fmt
    prompt = (
        f"你是古典诗词评审。请对下面这首以《{title}》为题的{genre}作品打一个 1 到 10 的综合分"
        "（综合考量通顺自然度、意境切题度、对仗工稳度与起承转合；若有生造词或似通非通病句请严厉扣分）。"
        f"\n作品：{text}\n只输出 JSON：{{\"score\": 数字}}"
    )
    body: dict = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "poetry_score",
                "schema": {
                    "type": "object",
                    "properties": {"score": {"type": "number", "minimum": 1, "maximum": 10}},
                    "required": ["score"],
                },
            },
        },
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        try:
            val = float(json.loads(content)["score"])
        except Exception:
            m = re.search(r"(\d+(?:\.\d+)?)", content)
            if not m:
                return None
            val = float(m.group(1))
        val = max(1.0, min(10.0, val))
        return (val - 1.0) / 9.0
    except Exception:
        return None


def cmd_judge(args: argparse.Namespace) -> None:
    cand_path = Path(args.candidates)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    groups = [json.loads(line) for line in cand_path.open("r", encoding="utf-8") if line.strip()]
    t0 = time.time()
    n_pairs = 0

    with out_path.open("w", encoding="utf-8") as fout:
        for idx, grp in enumerate(groups):
            fmt = grp["fmt"]
            tone = grp.get("tone")
            cipai = grp.get("cipai", "")
            title = grp.get("title", "")
            cands = grp.get("candidates", [])
            for c in cands:
                c["r_judge"] = None
                c["r_total"] = float(c["r_rule"])

            if args.judge_base_url and len(cands) >= 2:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.judge_workers) as ex:
                    futs = [
                        ex.submit(
                            query_llm_judge,
                            args.judge_base_url, args.judge_model, args.judge_api_key,
                            title, fmt, c["text"], cipai,
                        )
                        for c in cands
                    ]
                    for c, fut in zip(cands, futs):
                        js = fut.result()
                        if js is not None:
                            c["r_judge"] = round(js, 4)
                            c["r_total"] = round(0.55 * float(c["r_rule"]) + 0.45 * js, 4)

            cands.sort(key=lambda x: x["r_total"], reverse=True)
            emitted = 0
            for hi in range(len(cands)):
                for lo in range(len(cands) - 1, hi, -1):
                    margin = cands[hi]["r_total"] - cands[lo]["r_total"]
                    if margin < args.min_margin:
                        continue
                    rec = {
                        "fmt": fmt,
                        "tone": tone,
                        "cipai": cipai,
                        "title": title,
                        "chosen": cands[hi]["text"],
                        "rejected": cands[lo]["text"],
                        "chosen_score": cands[hi]["r_total"],
                        "rejected_score": cands[lo]["r_total"],
                        "margin": round(margin, 4),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_pairs += 1
                    emitted += 1
                    if emitted >= args.max_pairs_per_prompt:
                        break
                if emitted >= args.max_pairs_per_prompt:
                    break

            if (idx + 1) % 200 == 0 or (idx + 1) == len(groups):
                print(f"[judge] {idx + 1}/{len(groups)} groups -> {n_pairs} pairs ({time.time()-t0:.1f}s)", flush=True)

    print(f"[ok] wrote {n_pairs} preference pairs -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build v11 preference pairs (staged sample -> judge)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("sample", help="Stage 1: batched candidate sampling + rule scoring")
    sp.add_argument("--ckpt", default="checkpoints/v10_sm_hq.safetensors")
    sp.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    sp.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    sp.add_argument("--poems-jsonl", default="data/v10/poems.jsonl")
    sp.add_argument("--synonym-fields", default="data/v10/synonym_fields.json")
    sp.add_argument("--diction-ngram", default="data/v10/diction_ngram.json")
    sp.add_argument("--n-prompts", type=int, default=4000)
    sp.add_argument("--k-free", type=int, default=6, help="Batched free candidates per prompt")
    sp.add_argument("--k-constrained", type=int, default=2, help="Constrained strong positives per prompt")
    sp.add_argument("--ci-ratio", type=float, default=0.15, help="Fraction of Song Ci prompts")
    sp.add_argument("--enforce-inner-tone", action="store_true")
    sp.add_argument("--temperature", type=float, default=0.95)
    sp.add_argument("--top-k", type=int, default=30)
    sp.add_argument("--seed", type=int, default=2026)
    sp.add_argument("--out", default="data/v11/candidates.jsonl")

    jp = sub.add_parser("judge", help="Stage 2: optional 32B/70B LLM judging + pair export")
    jp.add_argument("--candidates", default="data/v11/candidates.jsonl")
    jp.add_argument("--out", default="data/v11/pref_pairs.jsonl")
    jp.add_argument("--min-margin", type=float, default=0.08)
    jp.add_argument("--max-pairs-per-prompt", type=int, default=3)
    jp.add_argument("--judge-base-url", default="")
    jp.add_argument("--judge-model", default="Qwen/Qwen3-32B")
    jp.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY", "EMPTY"))
    jp.add_argument("--judge-workers", type=int, default=32)

    args = ap.parse_args()
    if args.cmd == "sample":
        cmd_sample(args)
    else:
        cmd_judge(args)


if __name__ == "__main__":
    main()
