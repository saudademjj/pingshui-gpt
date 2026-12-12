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
    """多头因果自注意力 —— 手写实现，含 RoPE + 可选 QK-Norm / GQA / Gated-Attention / Value-Residual / KV-Cache"""

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd 必须能被 n_head 整除"
        self.layer_idx = layer_idx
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
        self.use_gated_attn = getattr(cfg, "use_gated_attn", False)
        self.use_value_residual = getattr(cfg, "use_value_residual", False)
        self.use_diff_attn = getattr(cfg, "use_diff_attn", False)
        if self.use_diff_attn:
            assert self.head_dim % 4 == 0, "use_diff_attn 需要 head_dim 为 4 的倍数"
            self.half_head_dim = self.head_dim // 2

        self.qkv = nn.Linear(cfg.n_embd, self.n_embd + 2 * self.kv_dim, bias=cfg.bias)
        if self.use_qk_norm:
            norm_dim = self.half_head_dim if self.use_diff_attn else self.head_dim
            self.q_norm = RMSNorm(norm_dim)
            self.k_norm = RMSNorm(norm_dim)
        if self.use_diff_attn:
            # Differential Attention (ICLR 2025): λ = exp(λ_q1·λ_k1) - exp(λ_q2·λ_k2) + λ_init
            self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
            self.lambda_q1 = nn.Parameter(torch.zeros(self.half_head_dim).normal_(0.0, 0.1))
            self.lambda_k1 = nn.Parameter(torch.zeros(self.half_head_dim).normal_(0.0, 0.1))
            self.lambda_q2 = nn.Parameter(torch.zeros(self.half_head_dim).normal_(0.0, 0.1))
            self.lambda_k2 = nn.Parameter(torch.zeros(self.half_head_dim).normal_(0.0, 0.1))
            self.diff_subln = RMSNorm(self.head_dim)
        if self.use_gated_attn:
            self.attn_gate = nn.Linear(cfg.n_embd, cfg.n_embd, bias=True)
        if self.use_value_residual and layer_idx > 0:
            # ResFormer 层间 Value Residual 门控：逐 KV 头可学习混合比例
            self.v_res_logit = nn.Parameter(torch.full((1, self.n_kv_head, 1, 1), -0.8))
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
        v0: Optional[torch.Tensor] = None,
        return_v: bool = False,
    ):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split([self.n_embd, self.kv_dim, self.kv_dim], dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v_raw = v

        # Value Residual (ResFormer): 必须在 KV-Cache 拼接前按当前位置混合，保证全序列与增量缓存数学等价
        if self.use_value_residual and self.layer_idx > 0 and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        past_len = past_kv[0].size(2) if past_kv is not None else 0

        if self.use_diff_attn:
            # 将 Q/K 拆为两路半宽子头 (q1, q2), (k1, k2)，分别做 QK-Norm 与 RoPE
            q1, q2 = q.split(self.half_head_dim, dim=-1)
            k1, k2 = k.split(self.half_head_dim, dim=-1)
            if self.use_qk_norm:
                q1, q2 = self.q_norm(q1), self.q_norm(q2)
                k1, k2 = self.k_norm(k1), self.k_norm(k2)
            if self.use_rope and rope_cache is not None:
                cos, sin = rope_cache
                cos = cos[past_len:past_len + T]
                sin = sin[past_len:past_len + T]
                q1, q2 = apply_rope(q1, cos, sin), apply_rope(q2, cos, sin)
                k1, k2 = apply_rope(k1, cos, sin), apply_rope(k2, cos, sin)
            k = torch.cat([k1, k2], dim=-1)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
            present_kv = (k, v) if use_cache else None
            total_T = k.size(2)
            k_att = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
            v_att = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
            k1_att, k2_att = k_att.split(self.half_head_dim, dim=-1)

            def _run_sdpa(qi, ki):
                if hasattr(F, "scaled_dot_product_attention") and qi.device.type == "cuda":
                    if past_kv is None:
                        return F.scaled_dot_product_attention(
                            qi, ki, v_att, attn_mask=None,
                            dropout_p=self.attn_drop.p if self.training else 0.0, is_causal=True,
                        )
                    if T == 1:
                        return F.scaled_dot_product_attention(
                            qi, ki, v_att, attn_mask=None, dropout_p=0.0, is_causal=False,
                        )
                    am = torch.ones(T, total_T, dtype=torch.bool, device=qi.device).tril(diagonal=past_len)
                    return F.scaled_dot_product_attention(
                        qi, ki, v_att, attn_mask=am,
                        dropout_p=self.attn_drop.p if self.training else 0.0, is_causal=False,
                    )
                att = (qi @ ki.transpose(-2, -1)) / math.sqrt(self.half_head_dim)
                if past_kv is None:
                    att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
                elif T > 1:
                    rect = torch.ones(T, total_T, dtype=torch.bool, device=qi.device).tril(diagonal=past_len)
                    att = att.masked_fill(~rect.view(1, 1, T, total_T), float("-inf"))
                att = self.attn_drop(F.softmax(att, dim=-1))
                return att @ v_att

            y1 = _run_sdpa(q1, k1_att)
            y2 = _run_sdpa(q2, k2_att)
            lam_1 = torch.exp(torch.sum(self.lambda_q1.float() * self.lambda_k1.float()))
            lam_2 = torch.exp(torch.sum(self.lambda_q2.float() * self.lambda_k2.float()))
            lam = (lam_1 - lam_2 + self.lambda_init).to(y1.dtype)
            y = self.diff_subln(y1 - lam * y2) * (1.0 - self.lambda_init)
        else:
            # QK-Norm：RoPE 前对 Q/K 逐头 RMSNorm，防止大 batch bf16 注意力 logit 爆炸
            if self.use_qk_norm:
                q = self.q_norm(q)
                k = self.k_norm(k)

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
        if self.use_gated_attn:
            # Gated Attention (NeurIPS 2025 Best Paper): SDPA 后逐维 Sigmoid 门控
            y = y * torch.sigmoid(self.attn_gate(x))
        y = self.resid_drop(self.proj(y))
        if use_cache:
            if return_v:
                return y, present_kv, v_raw
            return y, present_kv
        if return_v:
            return y, v_raw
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


class FineGrainedMoEFFN(nn.Module):
    """DeepSeek-V3 细粒度混合专家网络（v15-MoE）：Shared Experts + Routed Top-K + Aux-Loss-Free 负载均衡。

    关键设计：
    1. 共享专家（n_shared_experts × moe_expert_dim）恒常激活，负责通用古典语法与平仄底座；
    2. 路由专家（n_routed_experts × moe_expert_dim）使用 Sigmoid 亲和度 + 非梯度动态偏置 `expert_bias`
       做 Top-K 选路，输出权重仅使用无偏 Sigmoid 归一化值（DeepSeek-V3 无辅助损失均衡）；
    3. 训练前向采用静态形状张量核路径（100% 兼容 torch.compile 零图中断），单步增量推理自动走稀疏索引，
       且两者数学逐位等价。
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_embd = cfg.n_embd
        self.n_shared = int(getattr(cfg, "n_shared_experts", 2))
        self.n_routed = int(getattr(cfg, "n_routed_experts", 8))
        self.top_k = int(getattr(cfg, "moe_top_k", 2))
        self.expert_dim = int(getattr(cfg, "moe_expert_dim", 448))
        self.bias_lr = float(getattr(cfg, "moe_bias_lr", 0.001))

        shared_hidden = self.n_shared * self.expert_dim
        self.shared_gate = nn.Linear(cfg.n_embd, shared_hidden, bias=False)
        self.shared_up = nn.Linear(cfg.n_embd, shared_hidden, bias=False)
        self.shared_down = nn.Linear(shared_hidden, cfg.n_embd, bias=False)

        self.router = nn.Linear(cfg.n_embd, self.n_routed, bias=False)
        self.register_buffer("expert_bias", torch.zeros(self.n_routed))

        # 3D 打包路由专家权重，便于静态张量核批乘与稀疏单步推理共享
        self.routed_gate = nn.Parameter(torch.empty(self.n_routed, cfg.n_embd, self.expert_dim))
        self.routed_up = nn.Parameter(torch.empty(self.n_routed, cfg.n_embd, self.expert_dim))
        self.routed_down = nn.Parameter(torch.empty(self.n_routed, self.expert_dim, cfg.n_embd))
        nn.init.normal_(self.routed_gate, mean=0.0, std=0.02)
        nn.init.normal_(self.routed_up, mean=0.0, std=0.02)
        nn.init.normal_(self.routed_down, mean=0.0, std=0.02)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        # 1) 共享专家支路
        shared_out = self.shared_down(F.silu(self.shared_gate(x)) * self.shared_up(x))

        # 2) DeepSeek-V3 Sigmoid 路由 + Aux-Loss-Free 动态偏置选路
        flat = x.reshape(-1, C)  # (N, C)
        raw_scores = torch.sigmoid(self.router(flat).float())  # (N, E)
        biased_scores = raw_scores + self.expert_bias.float().unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1)  # (N, K)
        # 输出门控权重仅用无偏 raw_scores 归一化
        topk_w = raw_scores.gather(-1, topk_idx)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)

        # 训练期无梯度更新 expert_bias（DeepSeek-V3 Aux-Loss-Free 负载均衡）
        if self.training and self.bias_lr > 0.0:
            with torch.no_grad():
                counts = torch.zeros(self.n_routed, device=x.device, dtype=torch.float32)
                counts.scatter_add_(0, topk_idx.reshape(-1), torch.ones(topk_idx.numel(), device=x.device))
                avg_load = counts.mean()
                diff = avg_load - counts
                self.expert_bias.add_(diff.sign() * self.bias_lr).clamp_(-2.0, 2.0)

        # 3) 路由专家计算：小批量/单步推理走真稀疏，大批量训练走静态张量核路径（零图中断）
        N = flat.size(0)
        if not self.training and N <= 128:
            # 真稀疏推理路径：仅计算被选中的 Top-K 专家
            routed_flat = torch.zeros_like(flat)
            for k_i in range(self.top_k):
                e_ids = topk_idx[:, k_i]  # (N,)
                w_k = topk_w[:, k_i].unsqueeze(-1)  # (N, 1)
                wg = self.routed_gate.index_select(0, e_ids)  # (N, C, H)
                wu = self.routed_up.index_select(0, e_ids)
                wd = self.routed_down.index_select(0, e_ids)
                g_h = torch.bmm(flat.unsqueeze(1), wg).squeeze(1)
                u_h = torch.bmm(flat.unsqueeze(1), wu).squeeze(1)
                h = F.silu(g_h) * u_h
                o = torch.bmm(h.unsqueeze(1), wd).squeeze(1)
                routed_flat = routed_flat + w_k * o
            routed_out = routed_flat.view(B, T, C)
        else:
            # 静态形状张量核路径：先按专家维度展开再乘以稀疏路由门控（与稀疏路径数学等价）
            gates = torch.zeros((N, self.n_routed), device=x.device, dtype=x.dtype)
            gates.scatter_(1, topk_idx, topk_w)  # 仅 Top-K 非零
            # 融合一次 GEMM 算全专家 gate & up
            wg_all = self.routed_gate.permute(1, 0, 2).reshape(C, self.n_routed * self.expert_dim)
            wu_all = self.routed_up.permute(1, 0, 2).reshape(C, self.n_routed * self.expert_dim)
            h_all = (F.silu(flat @ wg_all) * (flat @ wu_all)).view(N, self.n_routed, self.expert_dim)
            # 先将未选专家隐状态清零，再批量 down 投影
            h_masked = h_all * gates.unsqueeze(-1)  # (N, E, H)
            wd_all = self.routed_down.reshape(self.n_routed * self.expert_dim, C)
            routed_out = (h_masked.reshape(N, self.n_routed * self.expert_dim) @ wd_all).view(B, T, C)

        return self.drop(shared_out + routed_out)


class Block(nn.Module):
    """单个 Transformer Block —— Pre-Norm / 可选 Sandwich Post-Norm + SwiGLU + Value-Residual + KV-Cache"""

    def __init__(self, cfg: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        Norm = RMSNorm if cfg.use_rmsnorm else nn.LayerNorm
        self.norm1 = Norm(cfg.n_embd) if cfg.use_rmsnorm else nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg, layer_idx=layer_idx)
        self.norm2 = Norm(cfg.n_embd) if cfg.use_rmsnorm else nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        if getattr(cfg, "use_moe", False):
            self.ffn = FineGrainedMoEFFN(cfg)
        elif getattr(cfg, "use_swiglu", False):
            self.ffn = SwiGLUFFN(cfg)
        else:
            self.ffn = FeedForward(cfg)
        self.use_post_norm = getattr(cfg, "use_post_norm", False)
        if self.use_post_norm:
            self.post_norm1 = Norm(cfg.n_embd) if cfg.use_rmsnorm else nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
            self.post_norm2 = Norm(cfg.n_embd) if cfg.use_rmsnorm else nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        max_dp = float(getattr(cfg, "drop_path", 0.0) or 0.0)
        self.drop_path_prob = max_dp * (layer_idx / max(cfg.n_layer - 1, 1)) if (max_dp > 0.0 and cfg.n_layer > 1) else 0.0

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_path_prob <= 0.0:
            return x
        keep = 1.0 - self.drop_path_prob
        mask = x.new_empty((x.size(0), 1, 1)).bernoulli_(keep) / keep
        return x * mask

    def forward(
        self,
        x: torch.Tensor,
        rope_cache: Optional[tuple] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        v0: Optional[torch.Tensor] = None,
        return_v: bool = False,
    ):
        if use_cache:
            if return_v:
                attn_out, present_kv, v_raw = self.attn(
                    self.norm1(x), rope_cache=rope_cache, past_kv=past_kv, use_cache=True, v0=v0, return_v=True
                )
            else:
                attn_out, present_kv = self.attn(
                    self.norm1(x), rope_cache=rope_cache, past_kv=past_kv, use_cache=True, v0=v0, return_v=False
                )
            x = x + (self.post_norm1(attn_out) if self.use_post_norm else attn_out)
            ffn_out = self.ffn(self.norm2(x))
            x = x + (self.post_norm2(ffn_out) if self.use_post_norm else ffn_out)
            if return_v:
                return x, present_kv, v_raw
            return x, present_kv
        if return_v:
            attn_out, v_raw = self.attn(self.norm1(x), rope_cache=rope_cache, v0=v0, return_v=True)
        else:
            attn_out = self.attn(self.norm1(x), rope_cache=rope_cache, v0=v0, return_v=False)
        x = x + self._drop_path(self.post_norm1(attn_out) if self.use_post_norm else attn_out)
        ffn_out = self.ffn(self.norm2(x))
        x = x + self._drop_path(self.post_norm2(ffn_out) if self.use_post_norm else ffn_out)
        if return_v:
            return x, v_raw
        return x


def sinkhorn_knopp(logits: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """将任意 (..., S, S) 矩阵投影到 Birkhoff 双随机多面体（行和=1、列和=1、非负）。
    DeepSeek 2026 mHC 核心约束：确保多层超连接谱范数恒 ≤ 1，深层残差绝不爆炸。
    """
    m = torch.exp(logits.float().clamp(-10.0, 10.0))
    for _ in range(iters):
        m = m / m.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        m = m / m.sum(dim=-2, keepdim=True).clamp(min=1e-6)
    return m.to(logits.dtype)


class MHCMixer(nn.Module):
    """DeepSeek 2026 Manifold-Constrained Hyper-Connections (mHC) 子层流形混合器。"""

    def __init__(self, n_embd: int, n_streams: int = 4) -> None:
        super().__init__()
        self.S = n_streams
        self.ctx_norm = RMSNorm(n_embd)
        self.w_pre = nn.Linear(n_embd, n_streams, bias=False)
        self.w_post = nn.Linear(n_embd, n_streams, bias=False)
        self.w_res = nn.Linear(n_embd, n_streams * n_streams, bias=False)
        # 接近标准残差的温和初始化：alpha=0.05，b_res=4*I_S
        self.alpha_pre = nn.Parameter(torch.tensor(0.05))
        self.alpha_post = nn.Parameter(torch.tensor(0.05))
        self.alpha_res = nn.Parameter(torch.tensor(0.05))
        self.b_pre = nn.Parameter(torch.zeros(n_streams))
        self.b_post = nn.Parameter(torch.zeros(n_streams))
        self.b_res = nn.Parameter(torch.eye(n_streams) * 4.0)

    def pre_mix(self, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """X: (B, T, S, C) -> 返回 (sub_in (B,T,C), h_post (B,T,S), h_res (B,T,S,S))"""
        B, T, S, C = X.shape
        ctx = self.ctx_norm(X.mean(dim=2))  # (B, T, C)
        h_pre = F.softmax((self.alpha_pre * self.w_pre(ctx) + self.b_pre).float(), dim=-1).to(X.dtype)
        h_post = (2.0 * torch.sigmoid((self.alpha_post * self.w_post(ctx) + self.b_post).float())).to(X.dtype)
        res_logits = (self.alpha_res * self.w_res(ctx)).view(B, T, S, S) + self.b_res
        h_res = sinkhorn_knopp(res_logits, iters=3)
        sub_in = torch.einsum("bts,btsc->btc", h_pre, X)
        return sub_in, h_post, h_res

    @staticmethod
    def post_mix(X: torch.Tensor, sub_out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        mixed = torch.einsum("btij,btjc->btic", h_res, X)
        return mixed + h_post.unsqueeze(-1) * sub_out.unsqueeze(2)


class BigramEngram(nn.Module):
    """DeepSeek 2026 古典二字词 Engram 记忆模块（双哈希头 O(1) 检索 + 上下文门控注入）。

    严格因果：位置 t 仅依赖 (tok[t-1], tok[t]) 构成的二字词（如 明月/春风/孤舟/天涯），
    在 KV-Cache 增量解码时通过维护 1 个 prev_tok 标量实现与全序列前向逐位等价。
    """

    def __init__(self, n_embd: int, buckets: int = 32768, engram_dim: int = 128) -> None:
        super().__init__()
        self.buckets = buckets
        self.emb_a = nn.Embedding(buckets, engram_dim)
        self.emb_b = nn.Embedding(buckets, engram_dim)
        self.key_proj = nn.Linear(2 * engram_dim, n_embd, bias=False)
        self.val_proj = nn.Linear(2 * engram_dim, n_embd, bias=False)
        self.h_norm = RMSNorm(n_embd)
        self.k_norm = RMSNorm(n_embd)
        self.gate_scale = nn.Parameter(torch.tensor(0.2))

    def lookup(self, cur_tok: torch.Tensor, prev_tok: torch.Tensor) -> torch.Tensor:
        # 双独立素数滚动哈希降低碰撞
        h1 = ((prev_tok.long() * 1315423911) ^ (cur_tok.long() * 2654435761)) & 0x7FFFFFFF
        h2 = ((prev_tok.long() * 2246822519) ^ (cur_tok.long() * 3266489917)) & 0x7FFFFFFF
        ea = self.emb_a(h1 % self.buckets)
        eb = self.emb_b(h2 % self.buckets)
        return torch.cat([ea, eb], dim=-1)  # (B, T, 2*engram_dim)

    def inject(self, h: torch.Tensor, raw_engram: torch.Tensor) -> torch.Tensor:
        k = self.k_norm(self.key_proj(raw_engram))
        q = self.h_norm(h)
        # 上下文相关性标量门控（每个 token 独立判定是否激活该二字词记忆）
        alpha = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / math.sqrt(h.size(-1)))
        v = self.val_proj(raw_engram)
        return h + (self.gate_scale.to(h.dtype) * alpha.to(h.dtype)) * v


class MTPModule(nn.Module):
    """DeepSeek-V3 风格 Multi-Token Prediction (MTP) 预测模块。

    将前一步表示 h_{k-1} 与未来位置嵌入 tok_emb(x_{t+k}) 归一化拼接投影后送入单层
    Transformer Block，复用主干共享输出头预测 t+1+k，迫使隐状态提前规划韵脚、平仄与词牌句长。
    推理导出时可移除以实现零推理开销。
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm_h = RMSNorm(cfg.n_embd)
        self.norm_e = RMSNorm(cfg.n_embd)
        self.proj = nn.Linear(2 * cfg.n_embd, cfg.n_embd, bias=False)
        from dataclasses import replace as _dc_replace
        mtp_cfg = _dc_replace(cfg, use_value_residual=False, use_x0_residual=False, use_moe=False)
        self.block = Block(mtp_cfg, layer_idx=0)
        self.norm_out = RMSNorm(cfg.n_embd)

    def forward(self, h_prev: torch.Tensor, next_emb: torch.Tensor, rope_cache: Optional[tuple] = None) -> torch.Tensor:
        x = self.proj(torch.cat([self.norm_h(h_prev), self.norm_e(next_emb)], dim=-1))
        x = self.block(x, rope_cache=rope_cache)
        return self.norm_out(x)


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
        self.blocks = nn.ModuleList([Block(cfg, layer_idx=i) for i in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd) if cfg.use_rmsnorm else nn.LayerNorm(cfg.n_embd, bias=cfg.bias)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying
        self.head.weight = self.tok_emb.weight

        # v13-Frontier 特性开关
        self.use_value_residual = getattr(cfg, "use_value_residual", False)
        self.use_x0_residual = getattr(cfg, "use_x0_residual", False)
        self.logit_softcap = float(getattr(cfg, "logit_softcap", 0.0) or 0.0)
        if self.use_x0_residual:
            self.resid_lambdas = nn.Parameter(torch.ones(cfg.n_layer))
            self.x0_lambdas = nn.Parameter(torch.full((cfg.n_layer,), 0.1))

        # v16-mHC-Engram 特性开关
        self.use_mhc = getattr(cfg, "use_mhc", False)
        self.mhc_streams = int(getattr(cfg, "mhc_streams", 4) or 4)
        if self.use_mhc:
            self.mhc_attn = nn.ModuleList([MHCMixer(cfg.n_embd, self.mhc_streams) for _ in range(cfg.n_layer)])
            self.mhc_ffn = nn.ModuleList([MHCMixer(cfg.n_embd, self.mhc_streams) for _ in range(cfg.n_layer)])

        self.use_engram = getattr(cfg, "use_engram", False)
        if self.use_engram:
            e_buckets = int(getattr(cfg, "engram_buckets", 32768) or 32768)
            e_dim = int(getattr(cfg, "engram_dim", 128) or 128)
            self.engram_layers = (1, max(2, cfg.n_layer // 2))
            self.engram_mod = BigramEngram(cfg.n_embd, buckets=e_buckets, engram_dim=e_dim)
            self.engram_mod_mid = BigramEngram(cfg.n_embd, buckets=e_buckets, engram_dim=e_dim)

        self.mtp_depth = int(getattr(cfg, "mtp_depth", 0) or 0)
        if self.mtp_depth > 0:
            self.mtp_modules = nn.ModuleList([MTPModule(cfg) for _ in range(self.mtp_depth)])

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

        # RoPE 缓存（不参与梯度，但会随模型 .to(device) 移动；DiffAttn 使用 half_head_dim）
        if cfg.use_rope:
            head_dim = cfg.n_embd // cfg.n_head
            rope_dim = (head_dim // 2) if getattr(cfg, "use_diff_attn", False) else head_dim
            cos, sin = build_rope_cache(cfg.block_size, rope_dim, base=cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # 缩放残差初始化：每个 block 内的 proj / (fc2 or w_down) 缩放 1/sqrt(2*n_layer)
        scale = 1.0 / math.sqrt(2 * cfg.n_layer)
        post_scale = 1.0 / math.sqrt(max(cfg.n_layer, 1))
        for blk in self.blocks:
            with torch.no_grad():
                blk.attn.proj.weight.mul_(scale)
                if hasattr(blk.ffn, "shared_down"):
                    blk.ffn.shared_down.weight.mul_(scale)
                    blk.ffn.routed_down.mul_(scale)
                else:
                    down_proj = blk.ffn.w_down if hasattr(blk.ffn, "w_down") else blk.ffn.fc2
                    down_proj.weight.mul_(scale)
                if getattr(blk.attn, "use_gated_attn", False):
                    # 正偏置初始化 (+1.0 -> sigmoid ≈ 0.73) 保持训练初期梯度畅通
                    blk.attn.attn_gate.bias.fill_(1.0)
                if getattr(blk, "use_post_norm", False):
                    blk.post_norm1.weight.fill_(post_scale)
                    blk.post_norm2.weight.fill_(post_scale)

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

    def _apply_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        if self.logit_softcap > 0.0:
            return self.logit_softcap * torch.tanh(logits / self.logit_softcap)
        return logits

    def _run_block_mhc(
        self,
        i: int,
        block: Block,
        X: torch.Tensor,
        rope_cache,
        past_kv=None,
        use_cache: bool = False,
        v0: Optional[torch.Tensor] = None,
        return_v: bool = False,
    ):
        """单层 mHC 流形约束超连接执行（支持全序列与 KV-Cache 逐位等价）。"""
        a_in, a_post, a_res = self.mhc_attn[i].pre_mix(X)
        if use_cache:
            if return_v:
                a_out, nkv, v_raw = block.attn(
                    block.norm1(a_in), rope_cache=rope_cache, past_kv=past_kv, use_cache=True, v0=v0, return_v=True
                )
            else:
                a_out, nkv = block.attn(
                    block.norm1(a_in), rope_cache=rope_cache, past_kv=past_kv, use_cache=True, v0=v0, return_v=False
                )
                v_raw = None
            a_out = block.post_norm1(a_out) if block.use_post_norm else a_out
            X = MHCMixer.post_mix(X, a_out, a_post, a_res)
            f_in, f_post, f_res = self.mhc_ffn[i].pre_mix(X)
            f_out = block.ffn(block.norm2(f_in))
            f_out = block.post_norm2(f_out) if block.use_post_norm else f_out
            X = MHCMixer.post_mix(X, f_out, f_post, f_res)
            return (X, nkv, v_raw) if return_v else (X, nkv)
        if return_v:
            a_out, v_raw = block.attn(block.norm1(a_in), rope_cache=rope_cache, v0=v0, return_v=True)
        else:
            a_out = block.attn(block.norm1(a_in), rope_cache=rope_cache, v0=v0, return_v=False)
            v_raw = None
        a_out = block._drop_path(block.post_norm1(a_out) if block.use_post_norm else a_out)
        X = MHCMixer.post_mix(X, a_out, a_post, a_res)
        f_in, f_post, f_res = self.mhc_ffn[i].pre_mix(X)
        f_out = block.ffn(block.norm2(f_in))
        f_out = block._drop_path(block.post_norm2(f_out) if block.use_post_norm else f_out)
        X = MHCMixer.post_mix(X, f_out, f_post, f_res)
        return (X, v_raw) if return_v else X

    def _run_blocks(
        self,
        x: torch.Tensor,
        rope_cache,
        x0: Optional[torch.Tensor] = None,
        idx_tok: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """跑完所有 Transformer block（支持 mHC、Engram、Value Residual、x0 跳跃连接与梯度检查点）。"""
        use_ckpt = getattr(self.cfg, "grad_checkpoint", False) and torch.is_grad_enabled()
        raw_eng1 = raw_eng2 = None
        if self.use_engram and idx_tok is not None:
            prev_tok = torch.cat([torch.zeros_like(idx_tok[:, :1]), idx_tok[:, :-1]], dim=1)
            raw_eng1 = self.engram_mod.lookup(idx_tok, prev_tok)
            raw_eng2 = self.engram_mod_mid.lookup(idx_tok, prev_tok)

        v0: Optional[torch.Tensor] = None
        if self.use_mhc:
            X = x.unsqueeze(2).expand(-1, -1, self.mhc_streams, -1).contiguous()
            x0_exp = x0.unsqueeze(2) if (self.use_x0_residual and x0 is not None) else None
            for i, block in enumerate(self.blocks):
                if self.use_x0_residual and x0_exp is not None:
                    X = self.resid_lambdas[i].to(X.dtype) * X + self.x0_lambdas[i].to(X.dtype) * x0_exp
                if self.use_engram and raw_eng1 is not None:
                    if i == self.engram_layers[0]:
                        X = X + (self.engram_mod.inject(X.mean(dim=2), raw_eng1) - X.mean(dim=2)).unsqueeze(2)
                    elif i == self.engram_layers[1]:
                        X = X + (self.engram_mod_mid.inject(X.mean(dim=2), raw_eng2) - X.mean(dim=2)).unsqueeze(2)
                if self.use_value_residual and i == 0:
                    X, v0 = self._run_block_mhc(i, block, X, rope_cache, return_v=True)
                elif use_ckpt:
                    import torch.utils.checkpoint as _ckpt
                    X = _ckpt.checkpoint(
                        lambda inp, _i=i, _blk=block, _rc=rope_cache, _v0=v0: self._run_block_mhc(
                            _i, _blk, inp, _rc, v0=_v0
                        ),
                        X,
                        use_reentrant=False,
                    )
                else:
                    X = self._run_block_mhc(i, block, X, rope_cache, v0=v0)
            return X.mean(dim=2)

        for i, block in enumerate(self.blocks):
            if self.use_x0_residual and x0 is not None:
                x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
            if self.use_engram and raw_eng1 is not None:
                if i == self.engram_layers[0]:
                    x = self.engram_mod.inject(x, raw_eng1)
                elif i == self.engram_layers[1]:
                    x = self.engram_mod_mid.inject(x, raw_eng2)
            if self.use_value_residual and i == 0:
                x, v0 = block(x, rope_cache=rope_cache, return_v=True)
            elif use_ckpt:
                import torch.utils.checkpoint as _ckpt
                x = _ckpt.checkpoint(
                    lambda inp, _blk=block, _rc=rope_cache, _v0=v0: _blk(inp, rope_cache=_rc, v0=_v0),
                    x,
                    use_reentrant=False,
                )
            else:
                x = block(x, rope_cache=rope_cache, v0=v0)
        return x

    def encode_hidden(self, idx: torch.Tensor) -> torch.Tensor:
        """返回最后一层归一化后的 hidden 表示 (B, T, C)。供辅助头/连贯打分复用。"""
        B, T = idx.shape
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(T, device=idx.device, dtype=torch.long)
            x = x + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        x0 = x
        x = self._run_blocks(x, self._rope_cache(), x0=x0, idx_tok=idx)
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
        x0 = x

        rope_cache = self._rope_cache()
        new_kvs: list = []
        v0: Optional[torch.Tensor] = None

        raw_eng1 = raw_eng2 = None
        if self.use_engram:
            if past_kvs is not None and len(past_kvs) == len(self.blocks) + 1:
                prev_last = past_kvs[-1]
                prev_tok = torch.cat([prev_last, idx[:, :-1]], dim=1) if T > 1 else prev_last
            else:
                prev_tok = torch.cat([torch.zeros_like(idx[:, :1]), idx[:, :-1]], dim=1)
            raw_eng1 = self.engram_mod.lookup(idx, prev_tok)
            raw_eng2 = self.engram_mod_mid.lookup(idx, prev_tok)

        if self.use_mhc:
            X = x.unsqueeze(2).expand(-1, -1, self.mhc_streams, -1).contiguous()
            x0_exp = x0.unsqueeze(2) if self.use_x0_residual else None
            for i, block in enumerate(self.blocks):
                if self.use_x0_residual and x0_exp is not None:
                    X = self.resid_lambdas[i].to(X.dtype) * X + self.x0_lambdas[i].to(X.dtype) * x0_exp
                if self.use_engram and raw_eng1 is not None:
                    if i == self.engram_layers[0]:
                        X = X + (self.engram_mod.inject(X.mean(dim=2), raw_eng1) - X.mean(dim=2)).unsqueeze(2)
                    elif i == self.engram_layers[1]:
                        X = X + (self.engram_mod_mid.inject(X.mean(dim=2), raw_eng2) - X.mean(dim=2)).unsqueeze(2)
                pkv = past_kvs[i] if past_kvs is not None else None
                if self.use_value_residual and i == 0:
                    X, nkv, v0 = self._run_block_mhc(i, block, X, rope_cache, past_kv=pkv, use_cache=True, return_v=True)
                else:
                    X, nkv = self._run_block_mhc(i, block, X, rope_cache, past_kv=pkv, use_cache=True, v0=v0)
                new_kvs.append(nkv)
            x = X.mean(dim=2)
        else:
            for i, block in enumerate(self.blocks):
                if self.use_x0_residual:
                    x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
                if self.use_engram and raw_eng1 is not None:
                    if i == self.engram_layers[0]:
                        x = self.engram_mod.inject(x, raw_eng1)
                    elif i == self.engram_layers[1]:
                        x = self.engram_mod_mid.inject(x, raw_eng2)
                pkv = past_kvs[i] if past_kvs is not None else None
                if self.use_value_residual and i == 0:
                    x, nkv, v0 = block(x, rope_cache=rope_cache, past_kv=pkv, use_cache=True, return_v=True)
                else:
                    x, nkv = block(x, rope_cache=rope_cache, past_kv=pkv, use_cache=True, v0=v0)
                new_kvs.append(nkv)

        if self.use_engram:
            new_kvs.append(idx[:, -1:].detach())
        x = self.ln_f(x)
        logits = self._apply_softcap(self.head(x))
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
        lambda_mtp: float = 0.0,
        return_aux: bool = False,
    ):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"序列长度 {T} 超过 block_size {self.cfg.block_size}"

        x = self.tok_emb(idx)                                           # (B, T, C)
        if self.pos_emb is not None:
            pos = torch.arange(T, device=idx.device, dtype=torch.long)
            x = x + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)
        x0 = x

        rope_cache = self._rope_cache()
        x = self._run_blocks(x, rope_cache, x0=x0, idx_tok=idx)
        x = self.ln_f(x)
        logits = self._apply_softcap(self.head(x))                      # (B, T, V)

        loss = None
        aux = {}
        if targets is not None:
            lm_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )
            loss = lm_loss
            aux["lm_loss"] = lm_loss
            # v13-Frontier: DeepSeek-V3 Multi-Token Prediction (t+2 .. t+1+mtp_depth)
            if self.mtp_depth > 0 and lambda_mtp > 0.0 and T > self.mtp_depth + 1:
                h_k = x
                mtp_losses = []
                for k_idx, mtp_mod in enumerate(self.mtp_modules):
                    # h_k[:, :-1] 对齐 targets[:, k_idx : T-1] 的嵌入，预测 targets[:, k_idx+1 : T]
                    t_end = T - 1 - k_idx
                    if t_end <= 1:
                        break
                    inp_tok = targets[:, k_idx:k_idx + t_end].clamp(min=0)
                    tgt_next = targets[:, k_idx + 1:k_idx + 1 + t_end]
                    next_emb = self.tok_emb(inp_tok)
                    h_k = mtp_mod(h_k[:, :t_end], next_emb, rope_cache=rope_cache)
                    mtp_logits = self._apply_softcap(self.head(h_k))
                    ml = F.cross_entropy(
                        mtp_logits.reshape(-1, mtp_logits.size(-1)),
                        tgt_next.reshape(-1),
                        ignore_index=-100,
                        label_smoothing=label_smoothing,
                    )
                    mtp_losses.append(ml)
                if mtp_losses:
                    mtp_loss = sum(mtp_losses) / len(mtp_losses)
                    loss = loss + lambda_mtp * mtp_loss
                    aux["mtp_loss"] = mtp_loss
            # v10 主线 A：句末平仄/韵部辅助损失（仅在启用辅助头 + 提供标签时）
            if self.use_prosody_head:
                if tone_targets is not None:
                    tone_logits = self.tone_head(x)
                    tl = F.cross_entropy(
                        tone_logits.reshape(-1, tone_logits.size(-1)),
                        tone_targets.reshape(-1), ignore_index=-100)
                    loss = loss + lambda_tone * tl
                    aux["tone_loss"] = tl
                if rhyme_targets is not None:
                    rhyme_logits = self.rhyme_head(x)
                    rl = F.cross_entropy(
                        rhyme_logits.reshape(-1, rhyme_logits.size(-1)),
                        rhyme_targets.reshape(-1), ignore_index=-100)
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

            # 重复惩罚（全向量化无 CPU-GPU 同步，等价于集合去重惩罚）
            if repetition_penalty != 1.0:
                window = idx[:, -repetition_window:]
                rep_mask = torch.zeros_like(logits, dtype=torch.bool)
                rep_mask.scatter_(1, window, True)
                logits = torch.where(
                    rep_mask,
                    torch.where(logits > 0, logits / repetition_penalty, logits * repetition_penalty),
                    logits,
                )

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
