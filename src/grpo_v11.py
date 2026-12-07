#!/usr/bin/env python3
"""v11 主线 K：针对 29.4M MiniGPT 的纯 PyTorch 多步 GRPO（Group Relative Policy Optimization）。

相对初版的四项核心工程修复：
1. 关闭 Dropout（policy.eval() 保持梯度开启）：彻底消除 `old_logp` 与 `new_logp` 间的随机 dropout 噪声，
   避免污染 PPO ratio 与 KL 散度估计；
2. 真正的多步 PPO 更新（`ppo_epochs >= 2`）：每批 rollout 复用 `mu` 轮 clipped surrogate 更新；
3. Prompt Batching（`prompts_per_step` 个题目 × `group_size` 候选）：把 MI300X 吞吐拉满且大幅降低梯度方差；
4. 防 Reward Hacking + 宋词覆盖：引入组内重复折叠惩罚（anti-collapse diversity penalty），
   并支持 15% 宋词词牌（`ci` + `[CIPAI]`）与可选 32B/70B 裁判融合打分。
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from build_v11_pref_pairs import (
    DEFAULT_TITLES,
    build_prefix_ids,
    load_titles,
    query_llm_judge,
    score_poem_rule,
)
from checkpoint import load_checkpoint, save_safetensors
from coherence_ranker import MultiDimRanker
from config import ModelConfig, pick_device
from format_poem import FORMAT_SPEC
from model import MiniGPT
from pingshui import PingshuiTable
from prosody_inner import CIPAI_SPECS
from tokenizer import CIPAI_SEP_TOKEN, EOS_TOKEN, FMT_ALL_TOKEN_MAP, CharTokenizer


def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """GRPO 组内归一化优势：均值 0、标准差 1；整组无方差时返回全 0。"""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    if std_r < eps:
        return [0.0 for _ in rewards]
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def apply_diversity_penalty(texts: list[str], rewards: list[float], penalty: float = 0.15) -> list[float]:
    """防 Reward Hacking：若同组采样出现完全重复诗句，对重复项施压扣分，防止策略塌缩成套话。"""
    counts: dict[str, int] = {}
    out: list[float] = []
    for t, r in zip(texts, rewards):
        c = counts.get(t, 0)
        counts[t] = c + 1
        out.append(max(0.0, r - penalty * c))
    return out


def sequence_logprobs(
    model: MiniGPT,
    full_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """计算生成段每个 token 的 log_prob，返回 (B, gen_len)。"""
    logits, _ = model(full_ids[:, :-1])
    logp = F.log_softmax(logits, dim=-1)
    targets = full_ids[:, 1:]
    tok_logp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return tok_logp[:, max(prompt_len - 1, 0):]


def grpo_step(
    policy: MiniGPT,
    ref_model: MiniGPT,
    optimizer: torch.optim.Optimizer,
    tasks: list[dict],
    tok: CharTokenizer,
    ps: PingshuiTable,
    ranker: MultiDimRanker,
    group_size: int = 8,
    max_new_tokens: int = 64,
    temperature: float = 0.95,
    top_k: int = 30,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    ppo_epochs: int = 2,
    grad_clip: float = 1.0,
    device: str = "cpu",
    use_bf16: bool = False,
    judge_base_url: str = "",
    judge_model: str = "Qwen/Qwen3-32B",
    judge_api_key: str = "EMPTY",
) -> dict:
    """执行一步支持 Prompt Batching + 多步 PPO + 关 Dropout 的 GRPO 更新。

    `tasks` 为同步内的一组任务列表，每项形如 `{"fmt", "tone", "cipai", "title", "prompt_ids"}`。
    """
    # 全程 eval 模式以关闭 dropout（参数仍带 grad），消除 old/new/ref logp 的随机噪声
    policy.eval()
    ref_model.eval()
    eos_id = tok.eos_id if EOS_TOKEN in tok.stoi else None
    amp_enabled = use_bf16 and device == "cuda"

    rollouts: list[dict] = []
    all_rewards: list[float] = []

    for task in tasks:
        prompt_ids = task["prompt_ids"]
        prompt_len = len(prompt_ids)
        idx = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            gen_ids = policy.generate(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                repetition_penalty=1.12,
                eos_id=eos_id,
                min_new_tokens=16,
            )
        gen_ids = gen_ids[:, : policy.cfg.block_size]
        if gen_ids.size(1) <= prompt_len:
            continue

        texts: list[str] = []
        raw_rewards: list[float] = []
        gen_masks: list[torch.Tensor] = []
        gen_len = gen_ids.size(1) - prompt_len
        for b in range(group_size):
            comp = gen_ids[b, prompt_len:].tolist()
            if eos_id is not None and eos_id in comp:
                stop = comp.index(eos_id)
                valid_len = stop + 1
                poem_ids = comp[:stop]
            else:
                valid_len = len(comp)
                poem_ids = comp
            text = tok.decode(poem_ids).strip()
            texts.append(text)
            sc = score_poem_rule(
                text, task["fmt"], task["title"], ps, ranker,
                tone_pattern=task.get("tone"), cipai=task.get("cipai", ""),
            )
            r = sc["r_rule"]
            if judge_base_url:
                js = query_llm_judge(
                    judge_base_url, judge_model, judge_api_key,
                    task["title"], task["fmt"], text, cipai=task.get("cipai", ""),
                )
                if js is not None:
                    r = 0.55 * r + 0.45 * js
            raw_rewards.append(r)
            m = torch.zeros(gen_len, dtype=torch.float32, device=device)
            m[:valid_len] = 1.0
            gen_masks.append(m)

        rewards = apply_diversity_penalty(texts, raw_rewards)
        all_rewards.extend(rewards)
        advs = compute_group_advantages(rewards)
        if all(abs(a) < 1e-8 for a in advs):
            continue

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            old_lp = sequence_logprobs(policy, gen_ids, prompt_len).float()
            ref_lp = sequence_logprobs(ref_model, gen_ids, prompt_len).float()

        rollouts.append({
            "gen_ids": gen_ids,
            "prompt_len": prompt_len,
            "mask": torch.stack(gen_masks, dim=0),
            "adv": torch.tensor(advs, dtype=torch.float32, device=device).unsqueeze(1),
            "old_lp": old_lp,
            "ref_lp": ref_lp,
        })

    if not rollouts:
        return {
            "loss": 0.0,
            "reward_mean": round(sum(all_rewards) / max(len(all_rewards), 1), 4),
            "reward_max": round(max(all_rewards), 4) if all_rewards else 0.0,
            "kl": 0.0,
            "skipped": True,
        }

    last_loss = 0.0
    last_kl = 0.0
    for _ in range(max(1, ppo_epochs)):
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device)
        total_kl = 0.0
        for ro in rollouts:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                new_lp = sequence_logprobs(policy, ro["gen_ids"], ro["prompt_len"]).float()
            log_ratio = (new_lp - ro["old_lp"]).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * ro["adv"]
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * ro["adv"]
            pg_loss = -torch.min(surr1, surr2)

            ref_diff = (ro["ref_lp"] - new_lp).clamp(-10.0, 10.0)
            kl_tok = torch.exp(ref_diff) - ref_diff - 1.0
            denom = ro["mask"].sum().clamp(min=1.0)
            step_loss = ((pg_loss + kl_beta * kl_tok) * ro["mask"]).sum() / denom
            total_loss = total_loss + step_loss / len(rollouts)
            total_kl += float((kl_tok * ro["mask"]).sum().detach() / denom) / len(rollouts)

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
        optimizer.step()
        last_loss = float(total_loss.detach())
        last_kl = total_kl

    return {
        "loss": round(last_loss, 5),
        "reward_mean": round(sum(all_rewards) / len(all_rewards), 4),
        "reward_max": round(max(all_rewards), 4),
        "kl": round(last_kl, 5),
        "n_rollouts": len(rollouts),
        "skipped": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="v11 multi-step GRPO for Pingshui-GPT")
    ap.add_argument("--ckpt", default="checkpoints/v11/v11_sm_dpo.safetensors")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v10.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--poems-jsonl", default="data/v10/poems.jsonl")
    ap.add_argument("--synonym-fields", default="data/v10/synonym_fields.json")
    ap.add_argument("--diction-ngram", default="data/v10/diction_ngram.json")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--ci-ratio", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--temperature", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=30)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--judge-base-url", default="")
    ap.add_argument("--judge-model", default="Qwen/Qwen3-32B")
    ap.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY", "EMPTY"))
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
    policy.eval()

    ref_model = copy.deepcopy(policy).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    ps = PingshuiTable.load(args.pingshui)
    ranker = MultiDimRanker(
        synonym_path=args.synonym_fields if os.path.isfile(args.synonym_fields) else "",
        ngram_path=args.diction_ngram if os.path.isfile(args.diction_ngram) else "",
    )
    total_prompts = max(args.steps * args.prompts_per_step, len(DEFAULT_TITLES))
    titles, pool_size = load_titles(args.poems_jsonl, total_prompts, args.seed)
    print(f"[grpo] title_pool={pool_size}, steps={args.steps}, prompts/step={args.prompts_per_step}, G={args.group_size}, mu={args.ppo_epochs}")

    jinti_fmts = list(FORMAT_SPEC.keys())
    cipai_list = list(CIPAI_SPECS.keys())
    has_ci = (FMT_ALL_TOKEN_MAP["ci"] in tok.stoi) and (CIPAI_SEP_TOKEN in tok.stoi)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.01)
    t0 = time.time()
    recent_rewards: list[float] = []
    cursor = 0

    for step in range(1, args.steps + 1):
        # 按步轮换体裁，保证同批生成长度接近、吞吐高效
        use_ci = has_ci and args.ci_ratio > 0 and ((step % 100) / 100.0 < args.ci_ratio)
        fmt = "ci" if use_ci else jinti_fmts[(step - 1) % len(jinti_fmts)]
        max_new = 96 if fmt == "ci" else (36 if fmt == "5jj" else (48 if fmt == "7jj" else (64 if fmt == "5lv" else 88)))

        tasks: list[dict] = []
        for k in range(args.prompts_per_step):
            title = titles[cursor % len(titles)]
            cursor += 1
            tone = None if fmt == "ci" else (((step + k) % 4) + 1)
            cipai = cipai_list[(step + k) % len(cipai_list)] if fmt == "ci" else ""
            tasks.append({
                "fmt": fmt,
                "tone": tone,
                "cipai": cipai,
                "title": title,
                "prompt_ids": build_prefix_ids(tok, fmt, title, tone=tone, cipai=cipai),
            })

        info = grpo_step(
            policy, ref_model, optimizer, tasks,
            tok=tok, ps=ps, ranker=ranker,
            group_size=args.group_size, max_new_tokens=max_new,
            temperature=args.temperature, top_k=args.top_k,
            kl_beta=args.kl_beta, ppo_epochs=args.ppo_epochs,
            device=device, use_bf16=args.bf16,
            judge_base_url=args.judge_base_url,
            judge_model=args.judge_model,
            judge_api_key=args.judge_api_key,
        )
        recent_rewards.append(info["reward_mean"])
        if step % 10 == 0 or step == 1 or step == args.steps:
            avg10 = sum(recent_rewards[-10:]) / len(recent_rewards[-10:])
            print(
                f"[grpo] step={step}/{args.steps} fmt={fmt} reward={info['reward_mean']:.4f} "
                f"avg10={avg10:.4f} kl={info['kl']:.5f} loss={info['loss']:.5f} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    out_path = Path(args.out)
    save_safetensors(
        policy.state_dict(),
        out_path,
        metadata={
            "model_config": json.dumps(asdict(mcfg), ensure_ascii=False, separators=(",", ":")),
            "variant": out_path.stem or "v11_sm_grpo",
            "step": str(args.steps),
            "val_loss": str(ckpt.get("val_loss", "")),
        },
    )
    print(f"[ok] saved GRPO SafeTensors checkpoint -> {out_path}")


if __name__ == "__main__":
    main()
