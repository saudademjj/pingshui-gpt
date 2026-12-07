"""格律约束解码 (主线 B) —— v9 新增，零训练成本

在 model.generate 之外包一层「逐字格律约束」，对句末位置按平水韵屏蔽 logits：
  - 韵脚位置（偶数句末字）：只允许「可平」且属目标平声韵部、且未用过的字（禁重韵）；
  - 白脚位置（奇数句末字，首句除外）：只允许「可仄」的字；
  - 禁重韵覆盖「首句入韵」：首句末字若可平（视为入韵）也计入禁重韵集合，
    避免后续韵脚与首句同字（如「浓…浓」）；
  - 禁同句重字：当前句已出现的汉字在本句内屏蔽（解决「松…松」犯复）；
  - 出韵回退：韵脚位置直接屏蔽非目标韵部字，从根上杜绝出韵（强于「采样后回退」）。

设计：
- 在现成 v8 模型上即可生效（不需要重训），是 V9_PLAN 中 ROI 最高的一步。
- 多音字按平水韵「可平可仄」如实处理：只要存在一种读音满足要求即放行，避免误杀。
- 约束失败（屏蔽后无字可选）时按「韵部→平仄→重字」阶梯式放松，最后降级为无约束，
  保证不会卡死（对应 V9_PLAN 6 节风险回退）。
- 仅依赖 model.forward；不修改 model.py（架构保持从零实现不变）。

约束作用于「正文」位置：输入序列形如 BOS [FMT] [RHYME] prompt...，prompt 也计入首句。
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from format_poem import FORMAT_SPEC
from pingshui import PingshuiTable
from tokenizer import CharTokenizer

# 短句分隔标点（与 format_poem 一致）
PHRASE_PUNCT = set("，,。！？!?；;、")
NEG_INF = float("-inf")


def _is_hanzi(ch: str) -> bool:
    return "一" <= ch <= "鿿"


@dataclass
class VocabMasks:
    """对某个 tokenizer + 平水韵表预计算的词表级布尔索引（缓存复用）。"""
    vocab_size: int
    hanzi_ids: torch.Tensor          # 所有汉字 token id
    ping_ids: torch.Tensor           # 可平的汉字
    ze_ids: torch.Tensor             # 可仄的汉字
    punct_ids: torch.Tensor          # 短句标点 token id
    rhyme_group_ids: dict[int, torch.Tensor]  # 平声韵部 -> 可押该韵部的汉字 id
    id_to_char: list[str]

    @classmethod
    def build(cls, tokenizer: CharTokenizer, ps: PingshuiTable,
              device: str = "cpu") -> "VocabMasks":
        hanzi, ping, ze, punct = [], [], [], []
        groups: dict[int, list[int]] = {g: [] for g in range(1, 31)}
        for i, ch in enumerate(tokenizer.itos):
            if ch in PHRASE_PUNCT:
                punct.append(i)
            if not _is_hanzi(ch):
                continue
            levels = ps.levels_of(ch)
            if not levels:
                continue
            hanzi.append(i)
            if "平" in levels:
                ping.append(i)
                for g in ps.ping_groups_of(ch):
                    groups[g].append(i)
            if "仄" in levels:
                ze.append(i)
        t = lambda xs: torch.tensor(xs, dtype=torch.long, device=device)
        return cls(
            vocab_size=tokenizer.vocab_size,
            hanzi_ids=t(hanzi), ping_ids=t(ping), ze_ids=t(ze), punct_ids=t(punct),
            rhyme_group_ids={g: t(ids) for g, ids in groups.items() if ids},
            id_to_char=list(tokenizer.itos),
        )


@dataclass
class DecodeState:
    cpp: int                          # 每句字数
    n_phrases: int                    # 目标句数
    line_idx: int = 0                 # 已完成的句数（0-based 当前句序号）
    hanzi_in_line: int = 0            # 当前句已生成汉字数
    cur_line_chars: set = field(default_factory=set)
    used_rhyme_chars: set = field(default_factory=set)
    locked_rhyme_group: Optional[int] = None  # auto 模式下锁定的平水韵韵部
    # v10 B′：韵部预定。首句韵脚（若入韵）的候选韵部集合，用于与第二句取交集锁韵，
    # 让首尾天然同部（根治 P1 隐性出韵）。None 表示首句未入韵/未记录。
    first_foot_groups: Optional[set] = None
    first_locked: bool = False        # 首句末位是否已施加约束（避免重复）


@dataclass
class ConstraintStats:
    relaxed_rhyme: int = 0            # 韵部约束被迫放松次数
    relaxed_level: int = 0           # 平仄约束被迫放松次数
    fell_back: int = 0               # 完全无约束兜底次数
    forced_hanzi: int = 0            # 句中强制汉字次数
    forced_punct: int = 0            # 句末强制标点次数


def _union_group_ids(masks: VocabMasks, groups) -> Optional[torch.Tensor]:
    """合并若干平声韵部的可押字 id（去重）。groups 为空返回 None。"""
    pools = [masks.rhyme_group_ids[g] for g in groups if g in masks.rhyme_group_ids]
    if not pools:
        return None
    if len(pools) == 1:
        return pools[0]
    return torch.unique(torch.cat(pools))


def _allowed_for_lineend(masks: VocabMasks, state: DecodeState, rhyme_group: Optional[int],
                         stats: ConstraintStats, *, tone_pattern: Optional[int] = None,
                         is_seven: bool = False,
                         candidate_groups: Optional[set] = None) -> torch.Tensor:
    """返回当前「句末位置」允许的 token id 集合（已处理禁重韵/禁同句重字 + 阶梯放松）。

    v10 B′ 升级：
    - tone_pattern（[TONE] 1-5）+ is_seven 决定**首句**是否纳入韵约束：
        谱 1/3（入韵）或七言（首句多入韵）→ 首句末字按「可平 + 属 target（若已锁）」约束；
        谱 2/4（不入韵）→ 首句末字要求「可仄」（仄收）；
        谱 5/未知 → 首句保持自由（旧行为）。
    - candidate_groups：auto 模式韵部预定——尚未锁定韵部时，把（首个偶数句）韵脚
      限制到「与首句候选取交集」的字（这些字的平声韵部 ∈ candidate_groups），
      使首尾天然同部。采样后由调用方据实际字锁定最终韵部。
    """
    phrase_pos = state.line_idx + 1  # 1-based：正在收尾的这一句
    forbid = state.cur_line_chars  # 禁同句重字

    def drop_forbidden(ids: torch.Tensor, extra: set = frozenset()) -> torch.Tensor:
        bad = forbid | extra
        if not bad:
            return ids
        bad_ids = {i for i in ids.tolist() if masks.id_to_char[i] in bad}
        if not bad_ids:
            return ids
        keep = [i for i in ids.tolist() if i not in bad_ids]
        return torch.tensor(keep, dtype=torch.long, device=ids.device)

    is_rhyme_foot = (phrase_pos % 2 == 0)
    is_bai = (phrase_pos % 2 == 1 and phrase_pos != 1)
    is_first = (phrase_pos == 1)

    # v10：首句入韵谱式判定
    first_enters_rhyme = is_first and (
        tone_pattern in (1, 3) or (tone_pattern is None and is_seven)
    )
    first_must_ze = is_first and (tone_pattern in (2, 4))

    if (is_rhyme_foot or first_enters_rhyme) and rhyme_group and rhyme_group in masks.rhyme_group_ids:
        # 韵脚（含「入韵首句」）：目标平声韵部 + 禁重韵 + 禁同句重字
        ids = drop_forbidden(masks.rhyme_group_ids[rhyme_group], state.used_rhyme_chars)
        if ids.numel() > 0:
            return ids
        stats.relaxed_rhyme += 1
        # 放松①：丢掉「禁重韵」，仍保目标韵部
        ids = drop_forbidden(masks.rhyme_group_ids[rhyme_group])
        if ids.numel() > 0:
            return ids
        # 放松②：任意平声字（出韵，但仍押平）
        ids = drop_forbidden(masks.ping_ids)
        if ids.numel() > 0:
            return ids
    elif is_rhyme_foot and candidate_groups:
        # v10 韵部预定：首个偶数句韵脚先约束到「与首句候选同部」的字
        pool = _union_group_ids(masks, candidate_groups)
        if pool is not None:
            ids = drop_forbidden(pool, state.used_rhyme_chars)
            if ids.numel() > 0:
                return ids
            ids = drop_forbidden(pool)
            if ids.numel() > 0:
                return ids
        # 交集为空（首句韵脚为生僻多音字等）：退化为「可平」
        stats.relaxed_rhyme += 1
        ids = drop_forbidden(masks.ping_ids, state.used_rhyme_chars)
        if ids.numel() > 0:
            return ids
    elif is_rhyme_foot or first_enters_rhyme:
        # 无目标韵部信息（auto 首个韵脚或未指定）：仅要求「可平」+ 禁重韵
        ids = drop_forbidden(masks.ping_ids, state.used_rhyme_chars)
        if ids.numel() > 0:
            return ids
        stats.relaxed_rhyme += 1
        ids = drop_forbidden(masks.ping_ids)
        if ids.numel() > 0:
            return ids
    elif is_bai or first_must_ze:
        ids = drop_forbidden(masks.ze_ids)
        if ids.numel() > 0:
            return ids
    else:
        # 首句末字（谱 5/未知，不强制平仄）：仅禁同句重字
        ids = drop_forbidden(masks.hanzi_ids)
        if ids.numel() > 0:
            return ids

    # 放松③：平仄也满足不了 -> 任意汉字（不与本句重字）
    stats.relaxed_level += 1
    ids = drop_forbidden(masks.hanzi_ids)
    if ids.numel() > 0:
        return ids
    # 兜底：完全无约束
    stats.fell_back += 1
    return masks.hanzi_ids


def _mask_logits_to(logits: torch.Tensor, allowed_ids: torch.Tensor) -> torch.Tensor:
    masked = torch.full_like(logits, NEG_INF)
    masked[allowed_ids] = logits[allowed_ids]
    return masked


@torch.no_grad()
def constrained_generate(
    model,
    tokenizer: CharTokenizer,
    masks: VocabMasks,
    fmt: str,
    *,
    rhyme_group: Optional[int] = None,
    rhyme_mode: str = "auto",
    pingshui: Optional[PingshuiTable] = None,
    tone_pattern: Optional[int] = None,
    prompt: str = "",
    title: str = "",
    temperature: float = 0.9,
    top_k: int = 20,
    repetition_penalty: float = 1.15,
    repetition_window: int = 32,
    max_new_tokens: int = 160,
    enforce_line_length: bool = True,
    enforce_inner_tone: bool = False,
    device: str = "cpu",
    stats: Optional[ConstraintStats] = None,
) -> tuple[str, ConstraintStats]:
    """带格律约束的单首生成，返回 (解码文本, 约束统计)。

    韵部控制三种模式：
    - rhyme_group=指定(1-30) + rhyme_mode="fixed"：全程锁定该平水韵韵部。
    - rhyme_mode="auto"（默认）：v10 B′ 韵部预定——首句若入韵（按 tone_pattern 或七言推断），
      其韵脚候选韵部集合被记录；第二句韵脚从「与首句候选取交集」的字采样，交集即锁定
      平水韵韵部 → 首尾天然同部，根治隐性出韵。首句未入韵时退化为「以第二句韵脚定调」。
      需提供 pingshui 表。
    - rhyme_group=None + 无 pingshui：仅约束「可平」，不锁韵部（最弱）。

    tone_pattern（[TONE] 1-5）：用于决定首句是否纳入韵约束（入韵/仄收/自由）。
    """
    if fmt not in FORMAT_SPEC:
        raise ValueError(f"未知格式: {fmt}")
    cpp, n_phrases = FORMAT_SPEC[fmt]
    is_seven = (cpp == 7)
    stats = stats or ConstraintStats()

    from tokenizer import BOS_TOKEN, EOS_TOKEN, TITLE_SEP_TOKEN
    use_eos = EOS_TOKEN in tokenizer.stoi

    # 构造输入：BOS [FMT] [TONE]? (标题 [TITLE])? prompt
    ids = [tokenizer.bos_id]
    fid = tokenizer.fmt_id(fmt)
    if fid is not None:
        ids.append(fid)
    # 注入 [TONE] 平仄谱条件 token，让模型句中平仄与首句入韵先验生效（修复 v9 约束解码丢平仄谱问题）
    if tone_pattern is not None and hasattr(tokenizer, "tone_id"):
        tid = tokenizer.tone_id(tone_pattern)
        if tid is not None:
            ids.append(tid)
    if rhyme_group is not None:
        rid = tokenizer.rhyme_id(rhyme_group) if hasattr(tokenizer, "rhyme_id") else None
        # 注意：v8 韵部 token 用的是中华新韵编号；平水韵编号不同。
        # 这里仅当调用方明确传入「与模型词表匹配」的韵部 id 时才加前缀。
        # 默认不加（约束解码不依赖模型的韵部 token，靠 logits 屏蔽实现韵部控制）。
    # v9 标题槽：若提供 title 且词表含分隔符，则 BOS...[TONE] 标题 [TITLE] 正文。
    # 此时 prompt 作为正文开头；若未提供 title，则 prompt 退化为正文/标题开头。
    if title and TITLE_SEP_TOKEN in tokenizer.stoi:
        ids += tokenizer.encode(title)
        ids.append(tokenizer.stoi[TITLE_SEP_TOKEN])
    ids += tokenizer.encode(prompt)
    seq = torch.tensor([ids], dtype=torch.long, device=device)

    # 初始化状态：prompt 计入首句
    state = DecodeState(cpp=cpp, n_phrases=n_phrases)
    for ch in prompt:
        if _is_hanzi(ch):
            state.hanzi_in_line += 1
            state.cur_line_chars.add(ch)
        elif ch in PHRASE_PUNCT:
            state.line_idx += 1
            state.hanzi_in_line = 0
            state.cur_line_chars.clear()

    block_size = model.cfg.block_size
    out_chars: list[str] = list(prompt)
    use_kv = hasattr(model, "forward_kv")
    past_kvs = None

    for _ in range(max_new_tokens):
        if state.line_idx >= n_phrases:
            break
        if use_kv:
            if past_kvs is None:
                idx_cond = seq[:, -block_size:]
                logits, past_kvs = model.forward_kv(idx_cond, past_kvs=None, use_cache=True)
            else:
                past_len = past_kvs[0][0].size(2)
                if past_len >= block_size:
                    past_kvs = None
                    idx_cond = seq[:, -block_size:]
                    logits, past_kvs = model.forward_kv(idx_cond, past_kvs=None, use_cache=True)
                else:
                    logits, past_kvs = model.forward_kv(seq[:, -1:], past_kvs=past_kvs, use_cache=True)
        else:
            idx_cond = seq[:, -block_size:]
            logits, _ = model(idx_cond)
        logits = logits[0, -1, :].clone()

        # 重复惩罚（沿用 model.generate 口径）
        if repetition_penalty != 1.0:
            window = seq[0, -repetition_window:].tolist()
            for tid in set(window):
                s = logits[tid]
                logits[tid] = s / repetition_penalty if s > 0 else s * repetition_penalty

        completing_lineend = (state.hanzi_in_line == cpp - 1)
        need_punct = (state.hanzi_in_line >= cpp)

        if completing_lineend:
            # 决定本句末位置的有效韵部：fixed 用传入值；auto 用已锁定值（首韵脚前为 None）
            eff_rhyme = rhyme_group if rhyme_mode == "fixed" else state.locked_rhyme_group
            # auto + 未锁定 + 首句已入韵：用首句候选集做「韵部预定」交集约束
            cand = None
            if (rhyme_mode == "auto" and eff_rhyme is None
                    and state.first_foot_groups):
                cand = state.first_foot_groups
            allowed = _allowed_for_lineend(masks, state, eff_rhyme, stats,
                                           tone_pattern=tone_pattern, is_seven=is_seven,
                                           candidate_groups=cand)
            logits = _mask_logits_to(logits, allowed)
        elif need_punct and enforce_line_length:
            # 句子已满字数 -> 强制标点，保证每句恰好 cpp 字
            if masks.punct_ids.numel() > 0:
                logits = _mask_logits_to(logits, masks.punct_ids)
                stats.forced_punct += 1
        elif enforce_line_length:
            # 句中 -> 强制汉字（可选开启 v11 句中 2/4/6 平仄与防三平调约束），不与本句重字
            pool = masks.hanzi_ids
            if enforce_inner_tone and tone_pattern in (1, 2, 3, 4):
                from prosody_inner import expected_inner_level, line_template
                req = expected_inner_level(cpp, tone_pattern, state.line_idx, state.hanzi_in_line)
                # 若本句正格以「平平」收尾（如 仄仄仄平平），倒数第 3 字须为仄以杜绝三平调
                if req is None and state.hanzi_in_line == cpp - 3:
                    tmpl = line_template(cpp, tone_pattern, state.line_idx)
                    if tmpl is not None and tmpl.endswith("平平"):
                        req = "仄"
                if req == "平" and masks.ping_ids.numel() > 0:
                    pool = masks.ping_ids
                elif req == "仄" and masks.ze_ids.numel() > 0:
                    pool = masks.ze_ids
            logits = _mask_logits_to(logits, pool)
            forbid = state.cur_line_chars
            if forbid and len(forbid) < pool.numel():
                for ch in forbid:
                    cid = tokenizer.stoi.get(ch)
                    if cid is not None:
                        logits[cid] = NEG_INF
            if not torch.isfinite(logits).any():
                logits = _mask_logits_to(logits, masks.hanzi_ids)
                stats.relaxed_level += 1
            stats.forced_hanzi += 1

        # 未写完目标句数前禁止采样 EOS，避免 KV-Cache 步进错位
        if use_eos and state.line_idx < n_phrases and torch.isfinite(logits).sum() > 1:
            logits[tokenizer.eos_id] = NEG_INF

        # 采样
        if temperature <= 0:
            nxt = int(torch.argmax(logits))
        else:
            lg = logits / max(temperature, 1e-8)
            if top_k and top_k > 0:
                k = min(top_k, lg.numel())
                v, _ = torch.topk(lg, k)
                lg[lg < v[-1]] = NEG_INF
            probs = F.softmax(lg, dim=-1)
            if torch.isnan(probs).any() or probs.sum() <= 0:
                nxt = int(torch.argmax(logits))
            else:
                nxt = int(torch.multinomial(probs, 1))

        if use_eos and nxt == tokenizer.eos_id:
            # 仅在已完成所有句子时才允许 EOS
            if state.line_idx >= n_phrases:
                break
            past_kvs = None
            continue  # 否则忽略，继续生成

        ch = tokenizer.itos[nxt]
        seq = torch.cat([seq, torch.tensor([[nxt]], device=device)], dim=1)

        if _is_hanzi(ch):
            state.hanzi_in_line += 1
            state.cur_line_chars.add(ch)
            phrase_pos = state.line_idx + 1
            if state.hanzi_in_line == cpp:
                is_even = (phrase_pos % 2 == 0)
                # 首句入韵：按 tone_pattern（谱 1/3 入韵）或七言（首句多入韵）+「可平」判定。
                first_enters = (
                    phrase_pos == 1
                    and (tone_pattern in (1, 3) or (tone_pattern is None and is_seven))
                    and (pingshui is None or pingshui.can_be_ping(ch))
                )
                if is_even or first_enters:
                    state.used_rhyme_chars.add(ch)  # 记录韵脚字，供禁重韵
                # v10 B′ 韵部预定：记录首句入韵韵脚的「候选韵部集合」
                if first_enters and pingshui is not None:
                    fg = set(pingshui.ping_groups_of(ch))
                    if fg:
                        state.first_foot_groups = fg
                # auto 模式：在第二句（首个偶数句）韵脚处锁定韵部。
                # 多音字保候选集：若首句已入韵，取「首句候选 ∩ 本句候选」的某一韵部，
                # 让首尾天然同部（根治隐性出韵）；否则退化为本句候选首项。
                if (is_even and rhyme_mode == "auto"
                        and state.locked_rhyme_group is None
                        and pingshui is not None):
                    groups = pingshui.ping_groups_of(ch)
                    if groups:
                        chosen = None
                        if state.first_foot_groups:
                            inter = state.first_foot_groups & set(groups)
                            if inter:
                                chosen = sorted(inter)[0]
                        state.locked_rhyme_group = chosen if chosen is not None else groups[0]
            out_chars.append(ch)
        elif ch in PHRASE_PUNCT:
            # 仅在句子已满字数时才接受为句界；否则忽略该标点（继续补字）
            if state.hanzi_in_line >= cpp:
                out_chars.append("，" if state.line_idx % 2 == 0 else "。")
                state.line_idx += 1
                state.hanzi_in_line = 0
                state.cur_line_chars = set()
        # 其他特殊 token 忽略

    text = "".join(out_chars)
    # 规整断句标点：按 cpp 重新断（确保偶数句逗号、句末句号）
    return text, stats


if __name__ == "__main__":
    import argparse
    from model import MiniGPT

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/mini_gpt_v8.pt")
    ap.add_argument("--tokenizer", default="checkpoints/tokenizer_v8.json")
    ap.add_argument("--pingshui", default="data/v9/pingshui_table.json")
    ap.add_argument("--fmt", default="5jj")
    ap.add_argument("--rhyme", type=int, default=None, help="平水韵平声韵部 1-30（fixed 模式）")
    ap.add_argument("--rhyme_mode", choices=["auto", "fixed"], default="auto")
    ap.add_argument("--tone", type=int, default=None, help="平仄谱 1-5（首句入韵约束用）")
    ap.add_argument("--prompt", default="春风")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    from checkpoint import load_checkpoint
    ckpt = load_checkpoint(args.ckpt, device=device)
    from config import ModelConfig
    mcfg = ModelConfig(**ckpt["model_config"])
    model = MiniGPT(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tok = CharTokenizer.load(args.tokenizer)
    ps = PingshuiTable.load(args.pingshui)
    masks = VocabMasks.build(tok, ps, device=device)

    for i in range(args.n):
        text, st = constrained_generate(
            model, tok, masks, args.fmt, rhyme_group=args.rhyme,
            rhyme_mode=args.rhyme_mode, pingshui=ps, tone_pattern=args.tone,
            title=args.prompt, prompt="",
            device=device)
        print(f"[{i+1}] {text}")
        print(f"    放松(韵/平仄/兜底)={st.relaxed_rhyme}/{st.relaxed_level}/{st.fell_back}")
