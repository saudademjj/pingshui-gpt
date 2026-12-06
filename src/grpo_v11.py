#!/usr/bin/env python3
"""v11 主线 K：针对 29.4M MiniGPT 的纯 PyTorch GRPO（Group Relative Policy Optimization）强化学习。

核心机制：
1. 对每个 (fmt, tone, title) 条件前缀，在线从当前策略采样一组 G 首候选诗；
2. 用复合可验证 Reward（格式 + 平水韵严口径 + 句中平仄/反孤平/反三平调 + 反合掌 + 低 OOD + 起承转合）
   为组内每首诗打分，计算组内归一化优势：
       A_i = (r_i - mean(r)) / (std(r) + 1e-6)
3. 计算序列级 PPO Clipped Surrogate + 参考模型 KL 惩罚更新策略权重；
4. 自动导出标准 `.safetensors` 权重，零 pickle 风险。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from build_v11_pref_pairs import DEFAULT_TITLES, load_titles, score_poem_rule
from checkpoint import load_checkpoint, save_safetensors
from coherence_ranker import MultiDimRanker
from config import ModelConfig, pick_device
from format_poem import FORMAT_SPEC
from model import MiniGPT
from pingshui import PingshuiTable
from tokenizer import BOS_TOKEN, EOS_TOKEN, TITLE_SEP_TOKEN, CharTokenizer


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """GRPO 组内归一化优势：均值 0、标准差 1；若整组 Reward 相同则全 0。"""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    if std_r < eps:
        return [0.0 for _ in rewards]
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def build_prompt_ids(tok: CharTokenizer, fmt: str, tone: int, title: str) -> list[int]:
    ids = [tok.bos_id]
    fid = tok.fmt_id(fmt)
    if fid is not None:
        ids.append(fid)
    if hasattr(tok, "tone_id"):
        tid = tok.tone_id(tone)
        if tid is not None:
            ids.append(tid)
    if title and TITLE_SEP_TOKEN in tok.stoi:
        ids += tok.encode(title)
        ids.append(tok.stoi[TITLE_SEP_TOKEN])
    return ids


def sequence_logprobs(
    model: MiniGPT,
    full_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """计算生成段每个 token 的 log_prob，返回 (B, gen_len)。"""
    logits, _ = model(full_ids[:, :-1])
    logp = F.log_softmax(logits, dim=-1)
    targets = full_ids[:, 1:]
    tok_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # (B, T-1)
    # 仅保留生成部分（从 prompt_len - 1 开始预测第 prompt_len 个 token）
    return tok_logp[:, max(prompt_len - 1, 0):]


def grpo_step(
    policy: MiniGPT,
    ref_model: MiniGPT,
    optimizer: torch.optim.Optimizer,
    prompt_ids: list[int],
    fmt: str,
    tone: int,
    title: str,
    tok: CharTokenizer,
    ps: PingshuiTable,
    ranker: MultiDimRanker,
    group_size: int = 8,
    max_new_tokens: int = 64,
    temperature: float = 0.95,
    top_k: int = 30,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    grad_clip: float = 1.0,
    device: str = "cpu",
) -> dict:
    """执行单步 GRPO 更新，返回统计指标。"""
    policy.eval()
    prompt_len = len(prompt_ids)
    eos_id = tok.eos_id if EOS_TOKEN in tok.stoi else None

    # 1. 批量采样 G 条候选
    idx = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device=device)
    with torch.no_grad():
        gen_ids = policy.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=1.12,
            eos_id=eos_id,
            min_new_tokens=16,
        )

    # 截断到 block_size 内
    gen_ids = gen_ids[:, : policy.cfg.block_size]
    if gen_ids.size(1) <= prompt_len:
        return {"loss": 0.0, "reward_mean": 0.0, "kl": 0.0, "skipped": True}

    # 2. 解码并计算可验证复合 Reward
    rewards: list[float] = []
    gen_masks: list[torch.Tensor] = []
    gen_len = gen_ids.size(1) - prompt_len
    for b in range(group_size):
        completion_ids = gen_ids[b, prompt_len:].tolist()
        if eos_id is not None and eos_id in completion_ids:
            stop = completion_ids.index(eos_id)
            valid_len = stop + 1
            poem_ids = completion_ids[:stop]
        else:
            valid_len = len(completion_ids)
            poem_ids = completion_ids
        text = tok.decode(poem_ids)
        score_info = score_poem_rule(text, fmt, title, ps, ranker, tone_pattern=tone)
        rewards.append(score_info["r_rule"])
        mask = torch.zeros(gen_len, dtype=torch.float32, device=device)
        mask[:valid_len] = 1.0
        gen_masks.append(mask)

    advs = compute_group_advantages(rewards)
    if all(abs(a) < 1e-8 for a in advs):
        return {"loss": 0.0, "reward_mean": sum(rewards) / len(rewards), "kl": 0.0, "skipped": True}

    mask_t = torch.stack(gen_masks, dim=0)                                # (G, gen_len)
    adv_t = torch.tensor(advs, dtype=torch.float32, device=device).unsqueeze(1)  # (G, 1)

    with torch.no_grad():
        old_logp = sequence_logprobs(policy, gen_ids, prompt_len)
        ref_logp = sequence_logprobs(ref_model, gen_ids, prompt_len)

    # 3. 策略前向与 GRPO Clipped Surrogate + KL 惩罚
    policy.train()
    new_logp = sequence_logprobs(policy, gen_ids, prompt_len)
    log_ratio = (new_logp - old_logp).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    surr1 = ratio * adv_t
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
    pg_loss = -torch.min(surr1, surr2)

    # 非负 KL 近似：exp(ref - new) - (ref - new) - 1
    ref_diff = (ref_logp - new_logp).clamp(-10.0, 10.0)
    kl_per_tok = torch.exp(ref_diff) - ref_diff - 1.0

    denom = mask_t.sum().clamp(min=1.0)
    loss = ((pg_loss + kl_beta * kl_per_tok) * mask_t).sum() / denom

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
    optimizer.step()

    mean_kl = float((kl_per_tok * mask_t).sum().detach() / denom)
    return {
        "loss": round(float(loss.detach()), 5),
        "reward_mean": round(sum(rewards) / len(rewards), 4),
        "reward_max": round(max(rewards), 4),
        "kl": round(mean_kl, 5),
        "skipped": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="v11 GRPO reinforcement learning for Pingshui-GPT")
    ap.add_argument("--ckpt", default="checkpoints/v10_sm_hq.safetensors")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--poems-jsonl", default="data/v10/poems.jsonl")
    ap.add_argument("--synonym-fields", default="data/v10/synonym_fields.json")
    ap.add_argument("--diction-ngram", default="data/v10/diction_ngram.json")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="checkpoints/v11/v11_sm_grpo.safetensors")
    args = ap.parse_args()

    device = pick_device()
    torch.manual_seed(args.seed)

    tok = CharTokenizer.load(args.tokenizer)
    ckpt = load_checkpoint(args.ckpt, device=device)
    mcfg = ModelConfig(**ckpt["model_config"])
    policy = MiniGPT(mcfg).to(device)
    policy.load_state_dict(ckpt["model_state"])

    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    ps = PingshuiTable.load(args.pingshui)
    ranker = MultiDimRanker(
        synonym_path=args.synonym_fields if os.path.isfile(args.synonym_fields) else None,
        ngram_path=args.diction_ngram if os.path.isfile(args.diction_ngram) else None,
    )
    titles = load_titles(args.poems_jsonl, max(args.steps, len(DEFAULT_TITLES)), args.seed)
    formats = list(FORMAT_SPEC.keys())

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    t0 = time.time()
    recent_rewards: list[float] = []

    for step in range(1, args.steps + 1):
        fmt = formats[(step - 1) % len(formats)]
        tone = ((step - 1) % 4) + 1
        title = titles[(step - 1) % len(titles)]
        prompt_ids = build_prompt_ids(tok, fmt, tone, title)
        max_new = 36 if fmt == "5jj" else (48 if fmt == "7jj" else (64 if fmt == "5lv" else 88))

        info = grpo_step(
            policy, ref_model, optimizer, prompt_ids,
            fmt=fmt, tone=tone, title=title,
            tok=tok, ps=ps, ranker=ranker,
            group_size=args.group_size, max_new_tokens=max_new,
            temperature=args.temperature, top_k=args.top_k,
            kl_beta=args.kl_beta, device=device,
        )
        recent_rewards.append(info["reward_mean"])
        if step % 20 == 0 or step == 1 or step == args.steps:
            avg_r = sum(recent_rewards[-20:]) / len(recent_rewards[-20:])
            print(
                f"[grpo] step={step}/{args.steps} fmt={fmt} reward={info['reward_mean']:.4f} "
                f"avg20={avg_r:.4f} kl={info['kl']:.5f} loss={info['loss']:.5f} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    out_path = Path(args.out)
    save_safetensors(
        policy.state_dict(),
        out_path,
        metadata={
            "model_config": json.dumps(asdict(mcfg), ensure_ascii=False, separators=(",", ":")),
            "variant": "v11_sm_grpo",
            "step": str(args.steps),
            "val_loss": str(ckpt.get("val_loss", "")),
        },
    )
    print(f"[ok] saved GRPO SafeTensors checkpoint -> {out_path}")


if __name__ == "__main__":
    main()
