"""
从零实现的 mini-GPT (v2)

核心组件（手写实现）：
- Token Embedding (位置信息由 RoPE 注入，不再使用 learned pos embedding)
- Multi-Head Causal Self-Attention（含 RoPE 旋转位置编码 + 因果掩码）
- RMSNorm（替代 LayerNorm，参数更少且训练更稳）
- FFN（4× 扩展，GELU）
- Pre-Norm 残差结构
- Weight tying（输入嵌入与输出投影共享权重）
- 缩放残差初始化（scaled residual init）

参考：
- Vaswani et al., 2017. "Attention Is All You Need"
- Radford et al., 2018. "Improving Language Understanding by Generative Pre-Training"
- Su et al., 2021. "RoFormer: Enhanced Transformer with Rotary Position Embedding"
- Zhang & Sennrich, 2019. "Root Mean Square Layer Normalization"
"""
from __future__ import annotations
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


# ---------- v2 新组件 ----------

class RMSNorm(nn.Module):
    """RMS LayerNorm —— 比 LayerNorm 少一个 mean 运算与 bias 参数

    y = x / sqrt(mean(x^2) + eps) * scale
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 在最后一维做归一化
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


def build_rope_cache(
    seq_len: int, head_dim: int, base: float = 10000.0, device=None, dtype=torch.float32
) -> tuple:
    """构造 RoPE 用的 cos/sin 缓存

    返回 (cos, sin)，形状均为 (seq_len, head_dim)
    """
    assert head_dim % 2 == 0, "head_dim 必须是偶数才能使用 RoPE"
    # 频率：theta_i = base^(-2i/d), i = 0..d/2-1
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.einsum("i,j->ij", pos, inv_freq)  # (seq_len, half)
    # 把 freqs 扩展到 head_dim：复用一遍，凑成 (seq_len, head_dim)
    emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, head_dim)
    cos = emb.cos().to(dtype=dtype)
    sin = emb.sin().to(dtype=dtype)
    if device is not None:
        cos, sin = cos.to(device), sin.to(device)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 q 或 k 应用 RoPE 旋转

    x:   (B, n_head, T, head_dim)
    cos: (T, head_dim)
    sin: (T, head_dim)
    """
    # 把 head_dim 对半分：x = [x1, x2]，旋转 = [x1*cos - x2*sin, x1*sin + x2*cos]
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    # rotated = [-x2, x1]
    rotated = torch.cat([-x2, x1], dim=-1)
    # broadcasting: (T, head_dim) * (B, n_head, T, head_dim)
    return x * cos + rotated * sin


# ---------- 主体模型 ----------

class CausalSelfAttention(nn.Module):
    """多头因果自注意力 —— 手写实现，含 RoPE + 可选 QK-Norm + KV-Cache"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd 必须能被 n_head 整除"
        self.n_head = cfg.n_head
        raw_kv = getattr(cfg, "n_kv_head", 0)
        self.n_kv_head = raw_kv if (raw_kv and raw_kv > 0) else cfg.n_head
        assert self.n_head % self.n_kv_head == 0, "n_head 必须能被 n_kv_head 整除"
        self.n_rep = self.n_head // self.n_kv_head
        self.n_embd = cfg.n_embd
        self.head_dim = cfg.n_embd // cfg.n_head
        self.kv_dim = self.n_kv_head * self.head_dim
        self.use_rope = cfg.use_rope
        self.use_qk_norm = getattr(cfg, "use_qk_norm", False)

        self.qkv = nn.Linear(cfg.n_embd, self.n_embd + 2 * self.kv_dim, bias=cfg.bias)
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # 因果掩码（不使用 RoPE 时仍是必需的；用 RoPE 时也通过 mask 保证因果性）
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.block_size, cfg.block_size))

    def forward(
        self,
        x: torch.Tensor,
        rope_cache: Optional[tuple] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split([self.n_embd, self.kv_dim, self.kv_dim], dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        # QK-Norm：RoPE 前对 Q/K 逐头 RMSNorm，防止大 batch bf16 注意力 logit 爆炸
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        past_len = past_kv[0].size(2) if past_kv is not None else 0

        # RoPE：按真实绝对位置 [past_len : past_len + T] 旋转
        if self.use_rope and rope_cache is not None:
            cos, sin = rope_cache
            cos = cos[past_len:past_len + T]  # (T, head_dim)
            sin = sin[past_len:past_len + T]
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v) if use_cache else None
        total_T = k.size(2)

        # GQA 展开（n_rep == 1 时零拷贝）
        k_att = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_att = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v

        # CUDA 上自动用 SDPA / flash attention，更快
        if hasattr(F, "scaled_dot_product_attention") and q.device.type == "cuda":
            if past_kv is None:
                y = F.scaled_dot_product_attention(
                    q, k_att, v_att,
                    attn_mask=None,
                    dropout_p=self.attn_drop.p if self.training else 0.0,
                    is_causal=True,
                )
            elif T == 1:
                y = F.scaled_dot_product_attention(
                    q, k_att, v_att,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                )
            else:
                attn_mask = torch.ones(T, total_T, dtype=torch.bool, device=q.device).tril(diagonal=past_len)
                y = F.scaled_dot_product_attention(
                    q, k_att, v_att,
                    attn_mask=attn_mask,
                    dropout_p=self.attn_drop.p if self.training else 0.0,
                    is_causal=False,
                )
        else:
            att = (q @ k_att.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if past_kv is None:
                att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
            elif T > 1:
                rect = torch.ones(T, total_T, dtype=torch.bool, device=q.device).tril(diagonal=past_len)
                att = att.masked_fill(~rect.view(1, 1, T, total_T), float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_drop(att)
            y = att @ v_att

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_drop(self.proj(y))
        if use_cache:
            return y, present_kv
        return y


class FeedForward(nn.Module):
    """位置前馈网络：4× 扩展 + GELU（向后兼容 v5–v9）"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.fc2 = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class SwiGLUFFN(nn.Module):
    """SwiGLU 门控前馈网络（v10 启用：hidden ≈ 8/3·C 对齐 64，同参数量下小模型拟合更强）"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        hidden = ((int(8 * cfg.n_embd / 3) + 63) // 64) * 64
        self.w_gate = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.w_up = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.w_down = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class Block(nn.Module):
    """单个 Transformer Block —— Pre-Norm 结构（支持可选 SwiGLU 与 KV-Cache）"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        Norm = RMSNorm if cfg.use_rmsnorm else nn.LayerNorm
        self.norm1 = Norm(cfg.n_embd) if cfg.use_rmsnorm else nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = Norm(cfg.n_embd) if cfg.use_rmsnorm else nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.ffn = SwiGLUFFN(cfg) if getattr(cfg, "use_swiglu", False) else FeedForward(cfg)

    def forward(
        self,
        x: torch.Tensor,
        rope_cache: Optional[tuple] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        if use_cache:
            attn_out, present_kv = self.attn(self.norm1(x), rope_cache=rope_cache, past_kv=past_kv, use_cache=True)
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))
            return x, present_kv
        x = x + self.attn(self.norm1(x), rope_cache=rope_cache)
        x = x + self.ffn(self.norm2(x))
        return x


class MiniGPT(nn.Module):
    """字符级 GPT 语言模型 (v2)"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.vocab_size > 0, "请先设置 cfg.vocab_size"
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # 仅在不使用 RoPE 时才需要 learned pos embedding
        self.pos_emb = None if cfg.use_rope else nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd) if cfg.use_rmsnorm else nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying
        self.head.weight = self.tok_emb.weight

        # v10 主线 A：格律辅助投影头（可选）。仅句末位置计损失，主干与 weight tying 不动。
        # 推理时该头可不用（或用于打分）。默认关闭，保证 v5–v9 ckpt 完全兼容。
        self.use_prosody_head = getattr(cfg, "use_prosody_head", False)
        if self.use_prosody_head:
            self.tone_head = nn.Linear(cfg.n_embd, cfg.n_tone_classes, bias=cfg.bias)
            self.rhyme_head = nn.Linear(cfg.n_embd, cfg.n_rhyme_classes, bias=cfg.bias)

        # v10 主线 D：篇章连贯判别头（可选）。对篇章 mean-pool 表示做二分类
        # （正=真实句序；负=打乱/替换/跑题）。用于把「起承转合」从规则升级为可学习信号，
        # 作为重排序的一项学习分。默认关闭。
        self.use_coherence_head = getattr(cfg, "use_coherence_head", False)
        if self.use_coherence_head:
            self.coh_head = nn.Sequential(
                nn.Linear(cfg.n_embd, cfg.n_embd), nn.GELU(),
                nn.Linear(cfg.n_embd, 2),
            )

        # RoPE 缓存（不参与梯度，但会随模型 .to(device) 移动）
        if cfg.use_rope:
            head_dim = cfg.n_embd // cfg.n_head
            cos, sin = build_rope_cache(cfg.block_size, head_dim, base=cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # 缩放残差初始化：每个 block 内的 proj / (fc2 or w_down) 缩放 1/sqrt(2*n_layer)
        scale = 1.0 / math.sqrt(2 * cfg.n_layer)
        for blk in self.blocks:
            with torch.no_grad():
                blk.attn.proj.weight.mul_(scale)
                down_proj = blk.ffn.w_down if hasattr(blk.ffn, "w_down") else blk.ffn.fc2
                down_proj.weight.mul_(scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _rope_cache(self) -> Optional[tuple]:
        if not self.cfg.use_rope:
            return None
        return (self.rope_cos, self.rope_sin)

    def _run_blocks(self, x: torch.Tensor, rope_cache) -> torch.Tensor:
        """跑完所有 Transformer block。训练期若开启 grad_checkpoint，用激活重计算换显存
        （v10_xl 等大模型吃满 96GB 的关键；推理/eval 不重计算）。"""
        use_ckpt = getattr(self.cfg, "grad_checkpoint", False) and self.training
        if use_ckpt:
            import torch.utils.checkpoint as _ckpt
            for block in self.blocks:
                x = _ckpt.checkpoint(block, x, rope_cache, use_reentrant=False)
        else:
            for block in self.blocks:
                x = block(x, rope_cache=rope_cache)
        return x

    def encode_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        """返回最后一层归一化后的 hidden 表示 (B, T, C)。供辅助头/连贯打分复用。"""
        B, T = idx.shape
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(T, device=idx.device, dtype=torch.long)
            x = x + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        x = self._run_blocks(x, self._rope_cache())
        return self.ln_f(x)

    def coherence_logits(self, idx: torch.Tensor,
                         pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        """v10 主线 D：篇章连贯二分类 logits (B, 2)。需 use_coherence_head=True。

        coh_pool="last"（v10 推荐）：取末位有效 token（在因果注意力下唯一能看到全篇起承转合的位点）；
        coh_pool="mean"（旧兼容）：对有效位做平均池化。
        """
        if not self.use_coherence_head:
            raise RuntimeError("模型未启用连贯判别头（use_coherence_head=False）")
        h = self.encode_hidden(idx)                      # (B, T, C)
        pool_mode = getattr(self.cfg, "coh_pool", "mean")
        if pool_mode == "last":
            if pad_mask is not None:
                last_idx = (pad_mask.long().sum(dim=1) - 1).clamp(min=0)
                pooled = h[torch.arange(h.size(0), device=h.device), last_idx]
            else:
                pooled = h[:, -1, :]
        else:
            if pad_mask is not None:
                m = pad_mask.float().unsqueeze(-1)       # (B, T, 1)
                pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
            else:
                pooled = h.mean(1)
        return self.coh_head(pooled)                     # (B, 2)

    @torch.no_grad()
    def forward_kv(
        self,
        idx: torch.Tensor,
        past_kvs: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = True,
    ):
        """推理专用带 KV-Cache 的前向：返回 (logits, present_kvs)。
        若累计长度即将超过 block_size，自动回退无缓存滑窗，保证绝不越界。"""
        B, T = idx.shape
        past_len = past_kvs[0][0].size(2) if past_kvs is not None else 0
        if past_len + T > self.cfg.block_size:
            logits, _ = self(idx[:, -self.cfg.block_size:])
            return logits, None

        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(past_len, past_len + T, device=idx.device, dtype=torch.long)
            x = x + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)

        rope_cache = self._rope_cache()
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, block in enumerate(self.blocks):
            pkv = past_kvs[i] if past_kvs is not None else None
            x, nkv = block(x, rope_cache=rope_cache, past_kv=pkv, use_cache=True)
            new_kvs.append(nkv)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits, (new_kvs if use_cache else None)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        tone_targets: torch.Tensor | None = None,
        rhyme_targets: torch.Tensor | None = None,
        lambda_tone: float = 0.1,
        lambda_rhyme: float = 0.1,
        return_aux: bool = False,
    ):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"序列长度 {T} 超过 block_size {self.cfg.block_size}"

        x = self.tok_emb(idx)                                           # (B, T, C)
        if self.pos_emb is not None:
            pos = torch.arange(T, device=idx.device, dtype=torch.long)
            x = x + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)

        rope_cache = self._rope_cache()
        x = self._run_blocks(x, rope_cache)
        x = self.ln_f(x)
        logits = self.head(x)                                           # (B, T, V)

        loss = None
        aux = {}
        if targets is not None:
            lm_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )
            loss = lm_loss
            aux["lm_loss"] = lm_loss
            # v10 主线 A：句末平仄/韵部辅助损失（仅在启用辅助头 + 提供标签时）
            if self.use_prosody_head:
                if tone_targets is not None:
                    tone_logits = self.tone_head(x)
                    tl = F.cross_entropy(
                        tone_logits.view(-1, tone_logits.size(-1)),
                        tone_targets.view(-1), ignore_index=-100)
                    loss = loss + lambda_tone * tl
                    aux["tone_loss"] = tl
                if rhyme_targets is not None:
                    rhyme_logits = self.rhyme_head(x)
                    rl = F.cross_entropy(
                        rhyme_logits.view(-1, rhyme_logits.size(-1)),
                        rhyme_targets.view(-1), ignore_index=-100)
                    loss = loss + lambda_rhyme * rl
                    aux["rhyme_loss"] = rl
        if return_aux:
            return logits, loss, aux
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        repetition_window: int = 32,
        eos_id: int | None = None,
        min_new_tokens: int = 0,
    ) -> torch.Tensor:
        """逐步自回归采样

        新增参数：
        - repetition_penalty: > 1.0 时惩罚最近 repetition_window 内出现过的 token
        - repetition_window:  惩罚作用的回看窗口
        - eos_id: 若提供，所有 batch 行都遇到该 token 后停止生成
        - min_new_tokens: 在生成至少 N 个 token 之前禁止采样到 eos
        """
        self.eval()
        start_len = idx.size(1)
        finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
        past_kvs = None
        for step in range(max_new_tokens):
            if past_kvs is None:
                idx_cond = idx[:, -self.cfg.block_size:]
                logits, past_kvs = self.forward_kv(idx_cond, past_kvs=None, use_cache=True)
            else:
                past_len = past_kvs[0][0].size(2)
                if past_len >= self.cfg.block_size:
                    past_kvs = None
                    idx_cond = idx[:, -self.cfg.block_size:]
                    logits, past_kvs = self.forward_kv(idx_cond, past_kvs=None, use_cache=True)
                else:
                    logits, past_kvs = self.forward_kv(idx[:, -1:], past_kvs=past_kvs, use_cache=True)
            logits = logits[:, -1, :]                                   # (B, V)

            # 重复惩罚
            if repetition_penalty != 1.0:
                window = idx[:, -repetition_window:]
                for b in range(idx.size(0)):
                    seen_ids = list(set(window[b].tolist()))
                    if seen_ids:
                        ids_t = torch.tensor(seen_ids, device=logits.device, dtype=torch.long)
                        scores = logits[b, ids_t]
                        scores = torch.where(
                            scores > 0,
                            scores / repetition_penalty,
                            scores * repetition_penalty,
                        )
                        logits[b, ids_t] = scores

            # min_new_tokens：禁止过早 EOS
            if eos_id is not None and step < min_new_tokens:
                logits[:, eos_id] = float("-inf")

            if temperature == 0.0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
                if eos_id is not None and finished.any():
                    next_id[finished] = eos_id
                idx = torch.cat([idx, next_id], dim=1)
                if eos_id is not None:
                    finished |= next_id.squeeze(1).eq(eos_id) & (step + 1 >= min_new_tokens)
                    if bool(finished.all()):
                        break
                continue

            logits = logits / max(temperature, 1e-8)

            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits[logits < v[:, [-1]]] = float("-inf")

            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                probs = F.softmax(sorted_logits, dim=-1)
                cumprobs = torch.cumsum(probs, dim=-1)
                mask = cumprobs > top_p
                mask[..., 1:] = mask[..., :-1].clone()
                mask[..., 0] = False
                sorted_logits[mask] = float("-inf")
                logits = torch.full_like(logits, float("-inf"))
                logits.scatter_(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            if eos_id is not None and finished.any():
                next_id[finished] = eos_id
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None:
                finished |= next_id.squeeze(1).eq(eos_id) & (step + 1 >= min_new_tokens)
                if bool(finished.all()):
                    break

        return idx


if __name__ == "__main__":
    cfg = ModelConfig(vocab_size=3000)
    model = MiniGPT(cfg)
    print(f"参数量: {model.num_params() / 1e6:.2f} M")
    print(f"  RoPE: {cfg.use_rope}, RMSNorm: {cfg.use_rmsnorm}")
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x, x, label_smoothing=0.05)
    print("logits shape:", logits.shape, "loss:", float(loss.detach()))
