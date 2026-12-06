"""训练过程与模型行为的中文可视化

默认读取最新 v7 产物，输出主图 01–15 到 figures/（图 16 由 update_v8_artifacts.py、
图 17–18 由 update_v9_artifacts.py 生成）。当前编号方案：

- 数据层：01 字符级语料统计 · 02 诗作长度分布 · 03 体裁分布。
- 训练过程：04 损失/困惑度 · 05 学习率 · 06 逐步诊断 · 07 单步耗时 · 08 过拟合诊断。
  其中 04/08 用带验证集的 v7_longctx CV 折（fold3）；05/06/07 用 v7_longctx_final
  最终 run（在 cv_train 全量重训、无验证集）。二者来源不同，已在各图右下角注明，勿混读。
- 模型分析：09 各版本候选选优（v7/v8/v9 合并 + 跨版本规模-效果散点）· 10 v1–v9 版本
  迭代 loss 演进 · 11 关键版本训练曲线（v4vs5 / v5vs6） · 12 注意力（多头平均 + 分头网格）。
- 质量/性能：13 v5→v9 质量演进（格式合规 + 押韵/合律，口径逐版注明）· 14 v7 分格式质量
  （押韵率=中华新韵重算口径）· 15 设备训练吞吐对比（M4 / RTX 4070 / RTX 5090）。

数据相关图来自 v7 语料 data/v7/（cv_train + holdout），注意力图来自 checkpoints/mini_gpt_v7.pt。
若 v7 产物缺失，会逐级回退到 v6/v5 产物，保证旧环境也能出图。
"""
from __future__ import annotations
import json
import math
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import ModelConfig, TrainConfig
from tokenizer import ALL_FMT_TOKENS, CharTokenizer, BOS_TOKEN, EOS_TOKEN
from model import MiniGPT


SPECIAL_CHARS = set((BOS_TOKEN, EOS_TOKEN, *ALL_FMT_TOKENS, " ", "\n", "\r", "\t", "□"))


# ------- 中文字体配置 -------
def setup_chinese_font():
    candidates = [
        "PingFang HK", "PingFang SC", "Heiti SC", "STHeiti", "Hei",
        "Songti SC", "SimHei", "Microsoft YaHei", "Noto Sans CJK SC",
        "Source Han Sans CN", "WenQuanYi Zen Hei",
    ]
    import matplotlib.font_manager as fm
    available = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in available:
            plt.rcParams["font.sans-serif"] = [c, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return c
    return None


FONT = setup_chinese_font()
print(f"[visualize] 中文字体: {FONT}")
plt.rcParams["axes.unicode_minus"] = False

# ============================================================
# 统一风格系统（第 1/2/3 项优化）
# ============================================================
# 色盲友好配色：基于 Okabe-Ito 8 色板（对红绿色盲友好），
# 语义角色统一映射，全部图表共用，避免各图各自现写十六进制。
OKABE_ITO = {
    "black":   "#000000",
    "orange":  "#E69F00",
    "skyblue": "#56B4E9",
    "green":   "#009E73",  # bluish green
    "yellow":  "#F0E442",
    "blue":    "#0072B2",
    "vermillion": "#D55E00",
    "purple":  "#CC79A7",  # reddish purple
    "gray":    "#999999",
}

# 语义配色（训练曲线/指标统一引用）
PALETTE = {
    "train": OKABE_ITO["blue"],
    "val":   OKABE_ITO["vermillion"],
    "lr":    OKABE_ITO["green"],
    "grad":  OKABE_ITO["purple"],
    "iter":  OKABE_ITO["orange"],
    "ppl_t": OKABE_ITO["skyblue"],
    "ppl_v": OKABE_ITO["purple"],
    "accent": OKABE_ITO["vermillion"],
    "note":  "#b00020",
}

# 离散分类用的有序色序列（多类柱状图/分格式等场景，色盲友好且区分度高）
CATEGORICAL = [OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"],
               OKABE_ITO["vermillion"], OKABE_ITO["purple"], OKABE_ITO["skyblue"],
               OKABE_ITO["yellow"], OKABE_ITO["gray"]]

# 顺序型（同色系深浅，用于"同一维度的程度"如版本递进）
SEQUENTIAL_BLUES = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]

# 字号层级：总标题 > 子图标题 > 轴标签 > 刻度 > 注记
FS = {
    "suptitle": 15,
    "title": 13,
    "label": 12,
    "tick": 10,
    "legend": 10,
    "annot": 9,
    "note": 8,
}


def smooth(values, window: int = 50):
    """简单移动平均（核长度严格等于 window，输出与输入等长）

    之前的实现用 pad=window//2、核长 2*pad+1，导致 window=50 时实际核长
    为 51，与图例标注不符。这里让卷积核长度严格等于 window。
    """
    if len(values) <= 1:
        return list(values)
    a = np.asarray(values, dtype=np.float64)
    window = max(1, min(int(window), len(a)))
    kernel = np.ones(window) / window
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    a_pad = np.pad(a, (pad_left, pad_right), mode="edge")
    return np.convolve(a_pad, kernel, mode="valid").tolist()


def rolling_quantile(values, window: int, q: float):
    """滑动分位数（用于逐步曲线的分位带，替代糊成一团的原始细线）。"""
    a = np.asarray(values, dtype=np.float64)
    n = len(a)
    if n == 0:
        return a
    half = max(1, window // 2)
    out = np.empty(n)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = np.quantile(a[lo:hi], q)
    return out


# 全局统一分辨率（图 17 由另一脚本生成，也统一到该值）
# 300 DPI 为印刷/论文级清晰度，放大查看或嵌入报告都不糊。
DPI = 300

# 是否同时输出矢量版本（PDF/SVG）。默认关闭；如需打印级矢量图可设 VIZ_VECTOR=1。
SAVE_VECTOR = os.environ.get("VIZ_VECTOR", "0") not in ("0", "", "false", "False")
VECTOR_EXT = os.environ.get("VIZ_VECTOR_EXT", "pdf")  # pdf 或 svg


def apply_theme():
    """统一的高质量渲染主题：高分辨率 + 锐利线条/文字 + 统一字号层级。"""
    plt.rcParams.update({
        "savefig.dpi": DPI,
        "figure.dpi": 120,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
        "pdf.fonttype": 42,          # 嵌入 TrueType，矢量导出缩放不糊
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.constrained_layout.use": False,
        "lines.antialiased": True,
        "patch.antialiased": True,
        "text.antialiased": True,
        "image.interpolation": "nearest",   # 注意力热力图保持像素清晰、不插值模糊
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#444444",
        "axes.grid": False,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.8,
        "font.size": FS["tick"],
        "axes.titlesize": FS["title"],
        "axes.labelsize": FS["label"],
        "xtick.labelsize": FS["tick"],
        "ytick.labelsize": FS["tick"],
        "legend.fontsize": FS["legend"],
        "figure.titlesize": FS["suptitle"],
        "axes.prop_cycle": plt.cycler(color=CATEGORICAL),
    })


apply_theme()


def _save(out_path):
    """统一保存：自动裁掉视图外刻度 + bbox_inches='tight'，避免边缘文字被裁剪。
    同时按需输出矢量版本（PDF/SVG），便于报告无损缩放。"""
    fig = plt.gcf()
    for ax in fig.axes:
        trim_ticks_to_view(ax, axis="x")
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", pad_inches=0.12)
    if SAVE_VECTOR:
        root, _ = os.path.splitext(out_path)
        try:
            plt.savefig(f"{root}.{VECTOR_EXT}", bbox_inches="tight", pad_inches=0.12)
        except Exception as e:
            print(f"[warn] 矢量导出失败 {root}.{VECTOR_EXT}: {e}")


def trim_ticks_to_view(ax, axis: str = "both"):
    """删除落在数据视图范围之外的刻度，避免 matplotlib 自动生成的视图外刻度标签
    （如 -2500、22500）被画到画布边缘并被裁剪。

    安全保护：若该轴使用了固定标签（FixedFormatter，即调用过 set_xticklabels 的
    分类柱状图），则跳过——否则删刻度会让标签与刻度错位。
    """
    from matplotlib.ticker import FixedFormatter

    def _safe(get_lim, get_ticks, set_ticks, fmt):
        if isinstance(fmt, FixedFormatter):
            return
        lo, hi = sorted(get_lim())
        keep = [t for t in get_ticks() if lo - 1e-9 <= t <= hi + 1e-9]
        if keep and len(keep) != len(get_ticks()):
            set_ticks(keep)

    if axis in ("x", "both"):
        _safe(ax.get_xlim, ax.get_xticks, ax.set_xticks, ax.xaxis.get_major_formatter())
    if axis in ("y", "both"):
        _safe(ax.get_ylim, ax.get_yticks, ax.set_yticks, ax.yaxis.get_major_formatter())


def add_source_note(fig, text: str):
    """在图底部统一加一行小字数据来源/口径说明，避免读者误读。"""
    fig.text(0.99, 0.005, text, ha="right", va="bottom",
             fontsize=FS["note"], color="#666666", style="italic")


def fig_loss(metrics: dict, out_path: str, source: str = ""):
    """训练/验证损失 + 困惑度（双 y 轴）

    对于在全量 cv_train 上重训、没有验证集的最终模型，eval_val_loss 为空，
    此时只绘制训练损失/困惑度曲线。
    """
    es = metrics["eval_step"]
    tl = metrics["eval_train_loss"]
    vl = metrics.get("eval_val_loss") or []
    tppl = metrics.get("eval_train_ppl") or [math.exp(min(20, x)) for x in tl]
    vppl = metrics.get("eval_val_ppl") or []
    has_val = len(vl) == len(es) and len(vl) > 0

    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.plot(es, tl, color=PALETTE["train"], marker="o", linewidth=2, label="训练损失")
    if has_val:
        ax1.plot(es, vl, color=PALETTE["val"], marker="s", linewidth=2, label="验证损失")
    ax1.set_xlabel("训练步数 (step)")
    ax1.set_ylabel("交叉熵损失 (cross-entropy loss)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right")

    # 标注最佳点（有验证集标 val，否则标 train）
    ref = vl if has_val else tl
    best_i = int(np.argmin(ref))
    label = "最佳验证损失" if has_val else "最低训练损失"
    ax1.axvline(es[best_i], color="gray", linestyle="--", alpha=0.6)
    ax1.annotate(
        f"{label}\nstep={es[best_i]}, loss={ref[best_i]:.3f}",
        xy=(es[best_i], ref[best_i]),
        xytext=(es[best_i] + (es[-1] - es[0]) * 0.05, ref[best_i] + 0.5),
        fontsize=10, color="gray",
        arrowprops=dict(arrowstyle="->", color="gray", alpha=0.6),
    )

    ax2 = ax1.twinx()
    ax2.plot(es, tppl, color=PALETTE["ppl_t"], linestyle=":", linewidth=1.5, alpha=0.7, label="训练 PPL")
    if has_val and len(vppl) == len(es):
        ax2.plot(es, vppl, color=PALETTE["ppl_v"], linestyle=":", linewidth=1.5, alpha=0.7, label="验证 PPL")
    ax2.set_ylabel("困惑度 (perplexity)")
    ax2.legend(loc="center right")

    title = "Mini-GPT 训练过程：损失与困惑度"
    if "config" in metrics:
        cfg = metrics["config"]
        n = cfg.get("n_params", 0)
        dev = cfg.get("device", "")
        variant = cfg.get("variant", "")
        tag = f"{variant} · " if variant else ""
        title += f"\n{tag}参数量 {n/1e6:.2f}M，设备 {dev}"
    plt.title(title, fontsize=12)
    if source:
        add_source_note(fig, source)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def fig_lr(metrics: dict, out_path: str, source: str = ""):
    """学习率调度曲线"""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(metrics["lr_step"], metrics["lr_value"], color=PALETTE["lr"], linewidth=2)
    cfg = metrics.get("config", {}).get("train", {})
    warmup = cfg.get("warmup_iters", 0)
    if warmup > 0:
        ax.axvspan(0, warmup, color="orange", alpha=0.15, label=f"线性 warmup ({warmup} 步)")
    ax.set_xlabel("训练步数 (step)")
    ax.set_ylabel("学习率 (learning rate)")
    ax.set_title("学习率调度：warmup + 余弦衰减")
    ax.grid(alpha=0.3)
    ax.legend()
    if source:
        add_source_note(fig, source)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def fig_iter_time(metrics: dict, out_path: str, source: str = ""):
    """单步训练耗时分布 + 时间序列"""
    times = metrics["iter_time_ms"]
    if not times:
        return
    times = np.asarray(times)
    # 去掉前 5 步（warmup 噪声）
    times_plot = times[5:] if len(times) > 5 else times

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(metrics["train_loss_step"][5:5 + len(times_plot)], times_plot,
             color=PALETTE["iter"], linewidth=0.6, alpha=0.7)
    ma = smooth(times_plot.tolist(), window=50)
    ax1.plot(metrics["train_loss_step"][5:5 + len(times_plot)], ma,
             color="#8c564b", linewidth=2.0, label="滑动平均 (window=50)")
    ax1.set_xlabel("训练步数 (step)")
    ax1.set_ylabel("单步耗时 (ms)")
    ax1.set_title("训练单步耗时随时间变化")
    ax1.legend(); ax1.grid(alpha=0.3)

    ax2.hist(times_plot, bins=30, color=PALETTE["iter"], alpha=0.7, edgecolor="black")
    ax2.axvline(times_plot.mean(), color="red", linestyle="--", label=f"均值 {times_plot.mean():.1f} ms")
    ax2.axvline(np.median(times_plot), color="green", linestyle="--", label=f"中位数 {np.median(times_plot):.1f} ms")
    ax2.set_xlabel("单步耗时 (ms)")
    ax2.set_ylabel("频次")
    ax2.set_title("单步耗时分布（已剔除前 5 步 warmup）")
    ax2.legend(); ax2.grid(alpha=0.3)

    if source:
        add_source_note(fig, source)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def fig_overfit_gap(metrics: dict, out_path: str, source: str = ""):
    """训练/验证差距 (val - train)，监控过拟合"""
    es = metrics["eval_step"]
    vl = metrics.get("eval_val_loss") or []
    if len(vl) != len(es) or not vl:
        print(f"[skip] {out_path}（最终模型无验证集，过拟合诊断改用交叉验证折）")
        return
    diff = [v - t for v, t in zip(vl, metrics["eval_train_loss"])]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(es, diff, color="#bcbd22", marker="o", linewidth=2)
    ax.fill_between(es, diff, 0, color="#bcbd22", alpha=0.2)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xlabel("训练步数 (step)")
    ax.set_ylabel("val_loss − train_loss")
    ax.set_title("训练 / 验证差距曲线（过拟合诊断）")
    ax.grid(alpha=0.3)
    if source:
        add_source_note(fig, source)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def _load_model_for_attn(ckpt_path, tok_path):
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CharTokenizer.load(tok_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ModelConfig(**ckpt["model_config"])
    model = MiniGPT(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tokenizer, mcfg, device


def _attention_weights_per_layer(model, ids, device):
    """返回每一层的注意力权重 (n_layer, n_head, T, T) 的 numpy 列表。

    复用模型手写 attention 路径，逐层前向并在每层计算 softmax 后的注意力矩阵。
    """
    from model import apply_rope
    layers = []
    with torch.no_grad():
        x = model.tok_emb(ids)
        if model.pos_emb is not None:
            pos = torch.arange(ids.size(1), device=device, dtype=torch.long)
            x = x + model.pos_emb(pos)[None, :, :]
        x = model.drop(x)
        rope_cache = model._rope_cache()
        for blk in model.blocks:
            h = blk.norm1(x)
            B, T, C = h.shape
            al = blk.attn
            q, k, v = al.qkv(h).split(al.n_embd, dim=2)
            q = q.view(B, T, al.n_head, al.head_dim).transpose(1, 2)
            k = k.view(B, T, al.n_head, al.head_dim).transpose(1, 2)
            if al.use_rope and rope_cache is not None:
                cos, sin = rope_cache
                q = apply_rope(q, cos[:T], sin[:T])
                k = apply_rope(k, cos[:T], sin[:T])
            att = (q @ k.transpose(-2, -1)) / math.sqrt(al.head_dim)
            att = att.masked_fill(al.causal_mask[:, :, :T, :T] == 0, float("-inf"))
            att = torch.softmax(att, dim=-1)
            layers.append(att[0].cpu().numpy())  # (n_head, T, T)
            # 用真实 block 前向推进到下一层
            x = blk(x, rope_cache=rope_cache)
    return layers  # list[ (n_head, T, T) ]




def fig_perf_compare(out_path: str, m4_bench_path: str = "outputs/v7/m4_bench.json"):
    """训练吞吐对比柱状图（M4 / RTX 5090 / RTX 4070 Laptop）

    全部基于 v7_longctx 架构（block=256, 8L/8H/d=256）的实测数据：
    - M4 MPS 来自 scripts/bench_m4_v7.py（若缺失则用占位实测值）
    - RTX 5090 / RTX 4070 来自 outputs/v7/*_metrics.json 中 longctx 折的
      iter_time_ms 中位数

    由于各设备 batch size 不同，单看 it/s 会失真（小 batch 的 4070 在 it/s 上
    甚至超过大 batch 的 5090）。因此以 tokens/s（= batch_size × block_size /
    单步耗时）作为公平的吞吐口径，并在每根柱子上显式标注 batch size。
    """
    # M4 实测（优先读取 bench 文件）
    m4_bs8 = {"it_per_s": 6.5, "tokens_per_s": 13306, "batch_size": 8}
    if os.path.exists(m4_bench_path):
        with open(m4_bench_path, encoding="utf-8") as f:
            runs = json.load(f).get("runs", [])
        for r in runs:
            if r.get("batch_size") == 8:
                m4_bs8 = r

    # GPU 实测（v7_longctx 架构，block=256）
    # 5090: bs=128, ~25.1 ms/iter；4070 Laptop: bs=8, ~17.5 ms/iter
    # (label, it/s, tokens/s, batch_size, color)
    devices = [
        ("M4 MPS", m4_bs8["it_per_s"], m4_bs8["tokens_per_s"], m4_bs8.get("batch_size", 8), OKABE_ITO["skyblue"]),
        ("RTX 4070\nLaptop bf16", 57.0, 116808, 8, OKABE_ITO["blue"]),
        ("RTX 5090\nbf16", 39.8, 1300000, 128, OKABE_ITO["green"]),
    ]
    labels = [d[0] for d in devices]
    its = [d[1] for d in devices]
    toks = [d[2] for d in devices]
    bss = [d[3] for d in devices]
    colors = [d[4] for d in devices]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))

    bars = ax1.bar(labels, its, color=colors, alpha=0.9, edgecolor="white", linewidth=0.5)
    ax1.set_ylim(0, max(its) * 1.18)
    for bar, v, bs in zip(bars, its, bss):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + max(its) * 0.015,
                 f"{v:.1f} it/s\n(bs={bs})", ha="center", va="bottom",
                 fontsize=FS["annot"], fontweight="bold")
    ax1.set_ylabel("训练吞吐 (iterations / 秒)")
    ax1.set_title("单步迭代速度 it/s\n注意：受 batch size 影响，非公平口径")
    ax1.grid(axis="y", alpha=0.3)

    bars2 = ax2.bar(labels, [t / 1e3 for t in toks], color=colors, alpha=0.9, edgecolor="white", linewidth=0.5)
    ax2.set_ylim(0, max(toks) / 1e3 * 1.18)
    for bar, v, bs in zip(bars2, toks, bss):
        ax2.text(bar.get_x() + bar.get_width() / 2, v / 1e3 + max(toks) / 1e3 * 0.015,
                 f"{v/1e3:.0f}K\n(bs={bs})", ha="center", va="bottom",
                 fontsize=FS["annot"], fontweight="bold")
    ax2.set_ylabel("吞吐 (千 tokens / 秒)")
    ax2.set_title("token 吞吐 tokens/s\n推荐：公平口径（batch×block / 单步耗时）")
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("v7_longctx 架构训练吞吐对比（block=256，实测）")
    add_source_note(fig, "M4 来自 bench_m4_v7.py；4070/5090 为 v7_longctx 折实测中位数。各设备 batch 不同，请以右图 tokens/s 为准")
    plt.tight_layout(rect=(0, 0.04, 1, 0.95))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def _load_v7_version_summary() -> tuple[float | None, str]:
    """Load the headline v7 loss for the version comparison figure.

    Prefer the chosen final model's holdout loss (matches the report headline,
    e.g. v7_longctx_final = 4.0009). Fall back to the best CV holdout mean, then
    to per-final metrics files.
    """
    report_path = os.path.join("outputs", "v7_cv_report.json")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)

        # 1) 选定的 final 模型（holdout 最低的 final run）
        finals = [r for r in report.get("runs", []) if str(r.get("fold")) == "final"
                  and r.get("holdout_loss") is not None]
        if finals:
            best = min(finals, key=lambda r: r["holdout_loss"])
            return float(best["holdout_loss"]), f"v7\n({best.get('variant', 'final')}\nfinal holdout)"

        # 2) 回退：CV holdout 均值最低的候选
        best_variant, best_loss = None, None
        for variant, item in report.get("by_variant", {}).items():
            stats = item.get("cv_only", item)
            loss = stats.get("holdout_loss", {}).get("mean")
            if loss is None:
                loss = stats.get("val_loss", {}).get("mean")
            if loss is not None and (best_loss is None or loss < best_loss):
                best_variant, best_loss = variant, float(loss)
        if best_loss is not None:
            return best_loss, f"v7\n({best_variant}\n诗级CV)"

    final_candidates = [
        os.path.join("outputs", "v7", "v7_longctx_final_metrics.json"),
        os.path.join("outputs", "v7", "v7_base_final_metrics.json"),
        os.path.join("outputs", "v7", "v7_mid_final_metrics.json"),
        os.path.join("outputs", "v7", "v7_reg_final_metrics.json"),
    ]
    for path in final_candidates:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        vals = metrics.get("eval_val_loss") or metrics.get("eval_train_loss") or []
        if vals:
            return min(vals), "v7\n(最终模型)"
    return None, "v7\n(待训练)"


def _load_v8_version_summary() -> tuple[float | None, str]:
    """Load the headline v8 loss (best final holdout) for the version figure.

    重要：v8 文本多了 14 个韵部 token，序列分布与 v1–v7 不同，holdout loss
    **不能**与 v1–v7 直接比较。本函数仅返回选定的最优 final（v8_base_final）
    的 holdout loss，用于在版本图中以"独立口径"的方式单独标注。
    """
    report_path = os.path.join("outputs", "v8_cv_report.json")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        finals = [r for r in report.get("runs", []) if str(r.get("fold")) == "final"
                  and r.get("holdout_loss") is not None]
        if finals:
            best = min(finals, key=lambda r: r["holdout_loss"])
            return float(best["holdout_loss"]), f"v8\n({best.get('variant', 'final')}\n韵律口径*)"
    return None, "v8\n(待训练)"


def _load_v9_version_summary() -> tuple[float | None, str]:
    """Load the headline v9 loss (best final holdout) for the version figure.

    重要：v9 文本含韵部 + 平仄谱 + 标题 token，序列分布与 v1–v8 都不同，holdout
    loss **不能**与其他版本直接比较。仅返回选定最优 final（v9_base_final）的
    holdout loss，用于在版本图中以"独立口径"的方式单独标注。
    """
    report_path = os.path.join("outputs", "v9_cv_report.json")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        finals = [r for r in report.get("runs", []) if str(r.get("fold")) == "final"
                  and r.get("holdout_loss") is not None]
        if finals:
            best = min(finals, key=lambda r: r["holdout_loss"])
            return float(best["holdout_loss"]), f"v9\n({best.get('variant', 'final')}\n+平仄谱+标题*)"
    return None, "v9\n(待训练)"


def fig_versions_compare(out_path: str):
    """模型迭代版本对比柱状图（v1–v9）

    注意：loss 落在很窄区间，为看清版本间差异，y 轴采用非零起点（放大视图）。
    v8/v9 因文本多了条件 token，序列分布与 v1–v7 不同，**loss 口径不可直接比较**，
    因此 v8/v9 柱用阴影填充 + 独立色，并在图注与柱顶以星号(*)显式声明。
    """
    versions = ["v1\n基线", "v2\n+RoPE\n+RMSNorm", "v3\n+BOS/EOS\n+滤低频",
                "v4\n+清洗扩充", "v5\n16k步\nblock=128", "v6\n+格式token"]
    # 统一保留 4 位小数，避免人工估值（2 位）与实测值（完整浮点）混排
    val_losses = [round(x, 4) for x in
                  [4.36, 4.31, 4.41, 4.31, 4.191237926483154, 4.170532703399658]]
    v7_loss, v7_label = _load_v7_version_summary()
    if v7_loss is not None:
        versions.append(v7_label)
        val_losses.append(round(float(v7_loss), 4))
    n_comparable = len(val_losses)  # v1..v7 同口径，可直接比较

    # v8 单独追加（不同口径，仅作"自由探索新增能力"的标注，不参与下降幅度计算）
    v8_loss, v8_label = _load_v8_version_summary()
    if v8_loss is not None:
        versions.append(v8_label)
        val_losses.append(round(float(v8_loss), 4))

    # v9 单独追加（再一层口径：含平仄谱+标题 token，同样不参与下降幅度计算）
    v9_loss, v9_label = _load_v9_version_summary()
    if v9_loss is not None:
        versions.append(v9_label)
        val_losses.append(round(float(v9_loss), 4))

    ppl = [math.exp(x) for x in val_losses]
    # 顺序蓝表示版本递进，v7 用强调色突出"当前最优(同口径)"，v8/v9 用紫/品红+阴影区分口径
    colors_v = SEQUENTIAL_BLUES[:n_comparable]
    if len(colors_v) == n_comparable:
        colors_v[n_comparable - 1] = PALETTE["accent"]
    if v8_loss is not None:
        colors_v.append(OKABE_ITO["purple"])
    if v9_loss is not None:
        colors_v.append(OKABE_ITO["vermillion"])
    n_diff_caliber = (1 if v8_loss is not None else 0) + (1 if v9_loss is not None else 0)
    hatches = [None] * n_comparable + ["//"] * n_diff_caliber

    # 下降幅度只在同口径 v1..v7 上计算，避免把 v8 的不可比 loss 算进去
    span = max(val_losses) - min(val_losses)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))

    bars = ax1.bar(versions, val_losses, color=colors_v, alpha=0.95, edgecolor="white", linewidth=0.6)
    for i, (bar, v) in enumerate(zip(bars, val_losses)):
        if hatches[i]:
            bar.set_hatch(hatches[i])
        star = "*" if (i >= n_comparable) else ""
        ax1.text(bar.get_x() + bar.get_width() / 2, v + span * 0.04, f"{v:.3f}{star}",
                 ha="center", fontsize=10, fontweight="bold")
    # 趋势注记：仅 v1→v7（同口径）。用顶部居中的无框文字，避开各柱顶数值标签。
    ax1.text(0.5, 0.97, f"v1 → v7 整体下降 {val_losses[0] - val_losses[n_comparable - 1]:.3f}（同口径）",
             transform=ax1.transAxes, ha="center", va="top",
             fontsize=FS["annot"], color=PALETTE["accent"], fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["accent"], alpha=0.85))
    ax1.set_ylabel("最佳验证/测试损失 (val loss)")
    ax1.set_title(f"版本迭代的验证/测试损失\n注意：y 轴非 0 起点（放大视图，全距仅 {span:.3f}）")
    y0 = min(val_losses) - span * 0.15
    ax1.set_ylim(y0, max(val_losses) + span * 0.42)
    # 在底部标出"轴非零起点"的断裂提示
    ax1.text(0.01, 0.02, f"y 轴自 {y0:.2f} 起", transform=ax1.transAxes,
             fontsize=FS["note"], color=PALETTE["note"], va="bottom")
    ax1.grid(axis="y", alpha=0.3)
    ax1.tick_params(axis="x", labelsize=FS["note"])

    bars2 = ax2.bar(versions, ppl, color=colors_v, alpha=0.95, edgecolor="white", linewidth=0.6)
    ppl_span = max(ppl) - min(ppl)
    for i, (bar, v) in enumerate(zip(bars2, ppl)):
        if hatches[i]:
            bar.set_hatch(hatches[i])
        star = "*" if (i >= n_comparable) else ""
        ax2.text(bar.get_x() + bar.get_width() / 2, v + ppl_span * 0.04, f"{v:.1f}{star}",
                 ha="center", fontsize=10, fontweight="bold")
    ax2.set_ylabel("困惑度 (perplexity)")
    ax2.set_title(f"版本迭代的困惑度\n注意：y 轴非 0 起点（放大视图）")
    py0 = min(ppl) - ppl_span * 0.15
    ax2.set_ylim(py0, max(ppl) + ppl_span * 0.25)
    ax2.text(0.01, 0.02, f"y 轴自 {py0:.1f} 起", transform=ax2.transAxes,
             fontsize=FS["note"], color=PALETTE["note"], va="bottom")
    ax2.grid(axis="y", alpha=0.3)
    ax2.tick_params(axis="x", labelsize=FS["note"])

    note = ("v1–v4 为早期估值，v5/v6 为实测 val loss，v7 取选定 final 模型 holdout loss")
    if v8_loss is not None:
        note += "；v8(*) 含韵部 token"
    if v9_loss is not None:
        note += "；v9(*) 含韵部+平仄谱+标题 token，口径均不同于 v1–v7，不可直接比较（阴影柱）"
    add_source_note(fig, note)
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def _iter_poems_with_genre(data_path: str):
    """遍历语料，产出 (清洗后诗文, 体裁标签)。体裁优先用格式前缀 token，
    否则用规则在线分类，便于按体裁着色长度分布。"""
    from tokenizer import (BOS_TOKEN, EOS_TOKEN, FMT_5JJ, FMT_7JJ, FMT_5LV, FMT_7LV)
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()
    fmt_names = {FMT_5JJ: "五言绝句", FMT_7JJ: "七言绝句",
                 FMT_5LV: "五言律诗", FMT_7LV: "七言律诗"}
    has_fmt = any(t in text for t in fmt_names)
    skip = SPECIAL_CHARS - {"□"}
    classify = None
    rev = None
    if not has_fmt:
        import sys as _sys
        _here = os.path.dirname(os.path.abspath(__file__))
        if _here not in _sys.path:
            _sys.path.insert(0, _here)
        from prepare_data_v6 import classify_poem as classify
        rev = {FMT_5JJ: "五言绝句", FMT_7JJ: "七言绝句",
               FMT_5LV: "五言律诗", FMT_7LV: "七言律诗", "": "其他/词/长诗"}
    splitter = EOS_TOKEN if EOS_TOKEN in text else "\n"
    for chunk in text.split(splitter):
        p = chunk.replace(BOS_TOKEN, "")
        if not p:
            continue
        if has_fmt:
            genre = fmt_names.get(p[0], "其他/词/长诗")
        else:
            genre = rev[classify(p)]
        clean = "".join(ch for ch in p if ch not in skip)
        if clean:
            yield len(clean), genre


def fig_data_distribution(data_path: str, out_path: str):
    """语料长度分布（左：按体裁分层堆叠直方图；右：累积分布）"""
    genre_order = ["五言绝句", "七言绝句", "五言律诗", "七言律诗", "其他/词/长诗"]
    genre_colors = {g: CATEGORICAL[i] for i, g in enumerate(genre_order)}
    by_genre = {g: [] for g in genre_order}
    lengths = []
    for L, g in _iter_poems_with_genre(data_path):
        lengths.append(L)
        by_genre.setdefault(g, []).append(L)
    if not lengths:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    # 左：按体裁分层的堆叠直方图（统一 bin）
    hi = int(np.percentile(lengths, 99.5))
    bins = np.linspace(0, max(hi, 8), 45)
    stack_data = [by_genre[g] for g in genre_order]
    stack_colors = [genre_colors[g] for g in genre_order]
    ax1.hist(stack_data, bins=bins, stacked=True, color=stack_colors,
             label=genre_order, edgecolor="white", linewidth=0.2)
    ax1.axvline(np.mean(lengths), color=PALETTE["note"], linestyle="--", linewidth=1.5,
                label=f"总体均值 {np.mean(lengths):.1f}")
    ax1.axvline(np.median(lengths), color="black", linestyle=":", linewidth=1.5,
                label=f"总体中位数 {np.median(lengths):.0f}")
    ax1.set_xlabel("每首诗的字符数")
    ax1.set_ylabel("频次")
    ax1.set_title(f"语料诗作长度分布（按体裁分层，共 {len(lengths):,} 首）")
    ax1.legend(fontsize=FS["note"])
    ax1.grid(axis="y", alpha=0.3)

    # 右：总体累积分布
    sorted_lens = sorted(lengths)
    cum_pct = np.arange(1, len(sorted_lens) + 1) / len(sorted_lens) * 100
    ax2.plot(sorted_lens, cum_pct, color=PALETTE["grad"], linewidth=2.2)
    for q, lab in [(25, "P25"), (50, "P50"), (75, "P75"), (95, "P95")]:
        xv = np.percentile(lengths, q)
        ax2.axvline(xv, color=PALETTE["gray"] if "gray" in PALETTE else "#999999",
                    linestyle=":", alpha=0.6)
        ax2.annotate(f"{lab}={xv:.0f}", xy=(xv, q), xytext=(4, -2),
                     textcoords="offset points", fontsize=FS["note"], color="#555555")
    ax2.set_xlabel("诗作长度（字符数，已排序）")
    ax2.set_ylabel("累积诗作占比 (%)")
    ax2.set_title("诗作长度的累积分布（按首计）")
    ax2.grid(alpha=0.3)

    add_source_note(fig, f"来源: {os.path.basename(data_path)}；体裁由格式前缀 token 或规则分类得到")
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def fig_genre_distribution(data_path: str, out_path: str):
    """语料体裁分布（五绝/七绝/五律/七律/其他）——基于格式前缀 token 或在线分类"""
    from tokenizer import (BOS_TOKEN, EOS_TOKEN, FMT_5JJ, FMT_7JJ,
                           FMT_5LV, FMT_7LV)
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()
    fmt_names = {FMT_5JJ: "五言绝句", FMT_7JJ: "七言绝句",
                 FMT_5LV: "五言律诗", FMT_7LV: "七言律诗"}

    counts = {"五言绝句": 0, "七言绝句": 0, "五言律诗": 0, "七言律诗": 0, "其他/词/长诗": 0}
    has_fmt_token = any(t in text for t in fmt_names)
    if has_fmt_token:
        # v6 数据：直接读格式前缀
        for chunk in text.split(EOS_TOKEN):
            p = chunk.replace(BOS_TOKEN, "")
            if not p:
                continue
            label = fmt_names.get(p[0], "其他/词/长诗")
            counts[label] += 1
    else:
        # v4/v5 数据：用规则在线分类
        import sys as _sys
        _here = os.path.dirname(os.path.abspath(__file__))
        if _here not in _sys.path:
            _sys.path.insert(0, _here)
        from prepare_data_v6 import classify_poem
        rev = {FMT_5JJ: "五言绝句", FMT_7JJ: "七言绝句",
               FMT_5LV: "五言律诗", FMT_7LV: "七言律诗", "": "其他/词/长诗"}
        for chunk in text.split(EOS_TOKEN):
            p = chunk.replace(BOS_TOKEN, "")
            if not p:
                continue
            counts[rev[classify_poem(p)]] += 1

    labels = list(counts.keys())
    values = [counts[k] for k in labels]
    total = sum(values)
    # 与图 09 长度分布保持同一套体裁配色
    genre_order = ["五言绝句", "七言绝句", "五言律诗", "七言律诗", "其他/词/长诗"]
    gmap = {g: CATEGORICAL[i] for i, g in enumerate(genre_order)}
    colors_g = [gmap.get(k, OKABE_ITO["gray"]) for k in labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    # 饼图
    wedges, _, autotexts = ax1.pie(
        values, labels=labels, colors=colors_g, autopct="%1.1f%%",
        startangle=90, textprops={"fontsize": FS["tick"]}, pctdistance=0.8,
        wedgeprops=dict(edgecolor="white", linewidth=1.0),
    )
    for at in autotexts:
        at.set_fontsize(FS["note"])
    ax1.set_title(f"训练语料体裁分布（共 {total:,} 首）")
    # 柱状图
    bars = ax2.bar(labels, values, color=colors_g, alpha=0.95, edgecolor="white", linewidth=0.5)
    for bar, v in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + total * 0.005,
                 f"{v:,}", ha="center", fontsize=FS["annot"], fontweight="bold")
    ax2.set_ylabel("诗作数量")
    ax2.set_title("各体裁诗作数量")
    ax2.tick_params(axis="x", labelsize=FS["note"], rotation=20)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def _load_v7_final_quality(report_path: str = "outputs/v7_cv_report.json",
                           model_name: str = "v7_longctx_final") -> dict | None:
    """从 v7 评测报告中取出最终模型的 full100 质量 summary"""
    if not os.path.exists(report_path):
        return None
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)
    for run in report.get("runs", []):
        if run.get("model_name") == model_name:
            return run.get("quality_summary")
    # 回退：任意 final
    for run in report.get("runs", []):
        if str(run.get("fold")) == "final":
            return run.get("quality_summary")
    return None


def fig_v7_format_quality(quality_summary: dict, out_path: str):
    """v7 最终模型分格式质量：格式合规率 / 押韵率（中华新韵重算）/ 重复字率（每格式 100 首）。

    押韵率改用 outputs/v7_rhyme_recompute.json 的中华新韵口径（RhymeDetector，
    按短句取偶句末字、分母为可判定样本），取代旧 check_rhyme 粗口径（绝句恒 0、
    律诗高估）。与报告 9.3 更正表一致；旧口径图已弃用。
    """
    from format_poem import FORMAT_SPEC
    fmt_keys = list(FORMAT_SPEC.keys())
    fmt_labels = [f"{k}\n{FORMAT_SPEC[k][0]}言{'绝句' if FORMAT_SPEC[k][1]==4 else '律诗'}"
                  for k in fmt_keys]
    fb = quality_summary["format_breakdown"]
    fmt_rate = [fb[k]["format_rate"] * 100 for k in fmt_keys]
    rep = [fb[k]["avg_rep_rate"] * 100 for k in fmt_keys]

    # 押韵率优先用中华新韵重算结果；缺失时回退到 summary 旧值并在副标题注明
    rhyme_caliber = "中华新韵"
    recompute_path = "outputs/v7_rhyme_recompute.json"
    if os.path.exists(recompute_path):
        rr = json.load(open(recompute_path, encoding="utf-8")).get("by_format", {})
        rhyme = [rr.get(k, {}).get("new_rhyme_rate", fb[k]["rhyme_rate"]) * 100 for k in fmt_keys]
    else:
        rhyme = [fb[k]["rhyme_rate"] * 100 for k in fmt_keys]
        rhyme_caliber = "旧近似（已弃用）"

    x = np.arange(len(fmt_keys))
    width = 0.27
    fig, ax = plt.subplots(figsize=(10.5, 6))
    b1 = ax.bar(x - width, fmt_rate, width, label="格式合规率（越高越好）", color=OKABE_ITO["blue"], edgecolor="white", linewidth=0.4)
    b2 = ax.bar(x, rhyme, width, label=f"押韵率·{rhyme_caliber}（越高越好）", color=OKABE_ITO["orange"], edgecolor="white", linewidth=0.4)
    b3 = ax.bar(x + width, rep, width, label="重复字率（越低越好）", color=OKABE_ITO["green"], edgecolor="white", linewidth=0.4)
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
                    f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=FS["note"])
    ax.set_xticks(x)
    ax.set_xticklabels(fmt_labels)
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 112)
    ax.set_title(f"v7 最终模型分格式质量（v7_longctx_final，每格式 100 首；押韵率={rhyme_caliber}）")
    # 图例标签较长且柱子接近 100%，放到子图下方横排，避免压住柱子
    ax.legend(fontsize=FS["note"], loc="upper center", bbox_to_anchor=(0.5, -0.10),
              ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    add_source_note(fig, "来源: v7_cv_report.json（格式合规/重复字率）+ v7_rhyme_recompute.json（中华新韵押韵率）")
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


# ============================================================
# 合并图（精简冗余：把同主题的多张图并入一张多子图）
# ============================================================
def fig_corpus_stats(data_path: str, out_path: str, top_n: int = 30):
    """合并图：字符级语料统计（左=字符频率 Top-N；右=词表覆盖度曲线）。

    合并自原图 07（字符频率）与图 08（词表覆盖度），同属"语料字符层面"统计，
    并排便于对照"高频字"与"长尾覆盖"。
    """
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()
    cnt = Counter(ch for ch in text if ch not in SPECIAL_CHARS and not ch.isspace())
    n_valid = sum(cnt.values())
    top = cnt.most_common(top_n)
    chars = [c for c, _ in top]
    counts = [v for _, v in top]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.6))

    # 左：字符频率 Top-N（数字标签竖排，避免相邻柱顶重叠）
    bars = ax1.bar(range(len(chars)), counts, color=PALETTE["train"], alpha=0.9,
                   edgecolor="white", linewidth=0.5)
    ax1.set_xticks(range(len(chars)))
    ax1.set_xticklabels(chars, fontsize=11)
    ax1.set_xlabel("汉字")
    ax1.set_ylabel("出现次数")
    ax1.set_title(f"字符频率前 {top_n} 名（有效汉字 {n_valid:,}，词表 {len(cnt):,} 字）")
    ax1.set_ylim(0, max(counts) * 1.14)
    for bar, v in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + max(counts) * 0.012,
                 f"{v:,}", ha="center", va="bottom", fontsize=FS["note"], rotation=90)
    ax1.grid(axis="y", alpha=0.3)

    # 右：词表覆盖度（对数横轴 + 关键阈值红点 + 右下角汇总）
    items = cnt.most_common()
    total = sum(v for _, v in items)
    cum = 0
    xs, ys = [], []
    for i, (_, v) in enumerate(items, 1):
        cum += v
        xs.append(i)
        ys.append(cum / total * 100)
    ax2.plot(xs, ys, color=PALETTE["lr"], linewidth=2.2)
    ax2.set_xscale("log")
    ax2.set_ylim(0, 105)
    summary_lines = []
    for thresh in [50, 80, 90, 95, 99]:
        for k, y in zip(xs, ys):
            if y >= thresh:
                ax2.scatter([k], [y], color=PALETTE["accent"], zorder=5, s=30)
                ax2.annotate(f"{thresh}%", xy=(k, y), xytext=(0, 7),
                             textcoords="offset points", ha="center",
                             fontsize=FS["annot"], color=PALETTE["accent"], fontweight="bold")
                summary_lines.append(f"前 {k} 字覆盖 {thresh}%")
                break
    ax2.text(0.97, 0.05, "\n".join(summary_lines), transform=ax2.transAxes,
             ha="right", va="bottom", fontsize=FS["annot"], color="#7f2d0b", linespacing=1.5,
             bbox=dict(boxstyle="round,pad=0.4", fc="#fff7ed", ec=PALETTE["accent"], alpha=0.9))
    ax2.set_xlabel("使用前 K 个最高频字符（对数刻度）")
    ax2.set_ylabel("语料字符覆盖率 (%)")
    ax2.set_title(f"字符级词表覆盖度曲线（词表 {len(items):,}）")
    ax2.grid(alpha=0.3, which="both")

    add_source_note(fig, f"来源: {os.path.basename(data_path)}（统计前剔除特殊 token / 空白 / 占位符 □）")
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def fig_step_diagnostics(metrics: dict, out_path: str, source: str = ""):
    """合并图：逐步训练诊断（上=单步损失；下=梯度范数）。

    合并自原图 03（逐步损失）与图 04（梯度范数），横轴同为训练步数、同用
    "滑动平均主线 + 10–90 分位带"，上下叠放便于对照 loss 下降与梯度稳定性。
    """
    steps = metrics["train_loss_step"]
    losses = metrics["train_loss_value"]
    gn = metrics.get("grad_norm") or []
    if not steps:
        return
    win = 50
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 8.4), sharex=True)

    # 上：逐步损失
    ma = smooth(losses, window=win)
    q10 = rolling_quantile(losses, win, 0.10)
    q90 = rolling_quantile(losses, win, 0.90)
    ax1.fill_between(steps, q10, q90, color=PALETTE["train"], alpha=0.18,
                     linewidth=0, label="单步损失 10–90 分位带")
    ax1.plot(steps, ma, color=PALETTE["train"], linewidth=2.2, label=f"滑动平均 (window={win})")
    ax1.set_ylabel("交叉熵损失")
    ax1.set_title("逐步训练损失（滑动平均 + 分位带）")
    ax1.grid(alpha=0.3)
    ax1.legend()

    # 下：梯度范数 + 裁剪阈值
    if gn:
        mag = smooth(gn, window=win)
        g10 = rolling_quantile(gn, win, 0.10)
        g90 = rolling_quantile(gn, win, 0.90)
        ax2.fill_between(steps, g10, g90, color=PALETTE["grad"], alpha=0.18,
                         linewidth=0, label="单步梯度范数 10–90 分位带")
        ax2.plot(steps, mag, color=PALETTE["grad"], linewidth=2.2, label=f"滑动平均 (window={win})")
        clip = metrics.get("config", {}).get("train", {}).get("grad_clip", 0)
        if clip > 0:
            ax2.axhline(clip, color=PALETTE["accent"], linestyle="--", alpha=0.8,
                        label=f"梯度裁剪阈值 = {clip}")
    ax2.set_xlabel("训练步数 (step)")
    ax2.set_ylabel("梯度 L2 范数")
    ax2.set_title("梯度范数随训练步数变化（诊断梯度爆炸 / 消失）")
    ax2.grid(alpha=0.3)
    ax2.legend()

    if source:
        add_source_note(fig, source)
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def fig_version_curves(metrics_v4: dict, metrics_v5: dict, metrics_v6: dict, out_path: str):
    """合并图：关键版本训练曲线对比（左=v4 vs v5 按进度归一化；右=v5 vs v6）。

    合并自原图 13（v4 vs v5）与图 16（v5 vs v6）。v4/v5 总步数不同，左图按训练
    进度（step/总步数）归一化以公平对比收敛形态；v5/v6 同规模同语料、唯一差异为
    格式前缀 token，右图按绝对步数直接对比。
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6))

    # 左：v4 vs v5（按训练进度归一化）
    v4_steps = metrics_v4["eval_step"]
    v4_loss = metrics_v4["eval_val_loss"]
    v5_steps = metrics_v5["eval_step"]
    v5_loss = metrics_v5["eval_val_loss"]
    v4_max = max(v4_steps) or 1
    v5_max = max(v5_steps) or 1
    ax1.plot([s / v4_max * 100 for s in v4_steps], v4_loss,
             color=PALETTE["train"], marker="o", linewidth=2, label="v4 (8000 步, 块=96)")
    ax1.plot([s / v5_max * 100 for s in v5_steps], v5_loss,
             color=PALETTE["val"], marker="s", linewidth=2, label="v5 (16000 步, 块=128)")
    ax1.set_xlabel("训练进度 (step / 总步数, %)")
    ax1.set_ylabel("验证损失 (val loss)")
    ax1.set_title("v4 vs v5：按训练进度归一化\n（同规模 ~5.7M，公平口径）")
    ax1.grid(alpha=0.3)
    ax1.legend()

    # 右：v5 vs v6（绝对步数）
    ax2.plot(metrics_v5["eval_step"], metrics_v5["eval_val_loss"],
             color=PALETTE["train"], marker="o", linewidth=2,
             label=f"v5 (无格式 token, best={min(metrics_v5['eval_val_loss']):.3f})")
    ax2.plot(metrics_v6["eval_step"], metrics_v6["eval_val_loss"],
             color=PALETTE["val"], marker="s", linewidth=2,
             label=f"v6 (格式条件, best={min(metrics_v6['eval_val_loss']):.3f})")
    ax2.set_xlabel("训练步数 (step)")
    ax2.set_ylabel("验证损失 (val loss)")
    ax2.set_title("v5 vs v6：唯一差异=格式前缀 token\n（5.6M 参数 / 相同语料）")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.suptitle("关键版本训练曲线对比")
    add_source_note(fig, "v4/v5 总步数不同，左图按进度归一化；v5/v6 同规模同语料，仅差格式 token")
    plt.tight_layout(rect=(0, 0.04, 1, 0.95))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def fig_attention_full(ckpt_path: str, tok_path: str, out_path: str,
                       prompt: str = "春风又绿江南岸，明月何时照我还。"):
    """合并图：注意力可视化（左=最后一层多头平均；右=同层分头网格）。

    合并自原图 10（平均注意力，定性总览）与图 19（分头模式，看功能分化）。
    用左右两个 subfigure 组织：左为平均热力图，右为各头小图网格 + 共享 colorbar。
    """
    model, tokenizer, mcfg, device = _load_model_for_attn(ckpt_path, tok_path)
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    if ids.size(1) > mcfg.block_size:
        ids = ids[:, -mcfg.block_size:]
    layers = _attention_weights_per_layer(model, ids, device)
    heads = layers[-1]              # (n_head, T, T)
    avg = heads.mean(axis=0)        # (T, T)
    n_head = heads.shape[0]
    chars = list(prompt)
    L = len(chars)

    fig = plt.figure(figsize=(17, 7.2))
    subfigs = fig.subfigures(1, 2, width_ratios=[1.0, 1.25], wspace=0.05)

    # 左：多头平均热力图
    axL = subfigs[0].subplots(1, 1)
    imL = axL.imshow(avg, cmap="viridis", aspect="auto", vmin=0)
    axL.set_xticks(range(L)); axL.set_xticklabels(chars, fontsize=10)
    axL.set_yticks(range(L)); axL.set_yticklabels(chars, fontsize=10)
    axL.set_xlabel("被关注的 token (key)")
    axL.set_ylabel("查询 token (query)")
    axL.set_title(f"最后一层 {n_head} 头平均注意力")
    cb = subfigs[0].colorbar(imL, ax=axL, fraction=0.046, pad=0.04)
    cb.set_label("注意力权重", fontsize=FS["tick"])

    # 右：分头网格
    ncol = 4
    nrow = math.ceil(n_head / ncol)
    axesR = subfigs[1].subplots(nrow, ncol)
    axesR = np.atleast_1d(axesR).ravel()
    vmax = float(heads.max())
    imR = None
    for h in range(n_head):
        ax = axesR[h]
        imR = ax.imshow(heads[h], cmap="viridis", aspect="equal", vmin=0, vmax=vmax)
        ax.set_title(f"头 {h+1}", fontsize=FS["annot"])
        ax.set_xticks(range(L)); ax.set_yticks(range(L))
        ax.set_xticklabels(chars, fontsize=5)
        ax.set_yticklabels(chars, fontsize=5)
        ax.tick_params(length=0)
    for j in range(n_head, len(axesR)):
        axesR[j].axis("off")
    subfigs[1].suptitle(f"最后一层各头独立模式（共 {n_head} 头）", fontsize=FS["title"])
    cbR = subfigs[1].colorbar(imR, ax=axesR.tolist(), fraction=0.025, pad=0.02)
    cbR.set_label("注意力权重", fontsize=FS["tick"])

    fig.suptitle(f"注意力可视化　输入:「{prompt}」", fontsize=FS["suptitle"])
    add_source_note(fig, "来源: v7 最终模型 mini_gpt_v7.pt；左=多头平均，右=各头独立 softmax（下三角因果掩码）")
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


# ============================================================
# 跨版本统一图（消除"每个版本各画一张"的碎片化）
# ============================================================
def _load_candidates(report_path: str, prefer_metric: str = "val_loss"):
    """从某版本 CV 报告读出各候选的 CV loss/规模信息。

    返回 [(variant, mean, std, n_runs, params_M, block, is_final), ...]，
    按 mean 升序。三个版本（v7/v8/v9）的 cv_report 结构一致，可共用。
    """
    if not os.path.exists(report_path):
        return []
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)
    by_variant = report.get("by_variant", {})
    finals = {run["variant"] for run in report.get("runs", [])
              if str(run.get("fold")) == "final"}
    # 每候选的规模信息取自任一该候选的 run
    pp = {}
    for run in report.get("runs", []):
        v = run.get("variant")
        if v not in pp:
            mc = run.get("model_config", {})
            pp[v] = (run.get("n_params", 0) / 1e6, mc.get("block_size", 0))
    rows = []
    for v, info in by_variant.items():
        cv = info.get("cv_only", {})
        if not cv.get("n_runs"):
            continue
        m = cv.get(prefer_metric, {})
        params_M, block = pp.get(v, (np.nan, 0))
        rows.append((v, m.get("mean"), m.get("std", 0) or 0,
                     cv.get("n_runs"), params_M, block, v in finals))
    rows.sort(key=lambda r: (r[1] if r[1] is not None else 99))
    return rows


# 每个版本的训练口径标签（loss 不可跨版本直接比较，需注明）
_VERSION_CALIBER = {
    "v7": "v7 口径（无条件 token）",
    "v8": "v8 口径（+韵部 token）",
    "v9": "v9 口径（+韵部/平仄谱/标题 token）",
}
_VERSION_COLOR = {
    "v7": OKABE_ITO["blue"],
    "v8": OKABE_ITO["purple"],
    "v9": OKABE_ITO["vermillion"],
}


def fig_candidate_analysis_all(out_path: str,
                               reports: dict | None = None):
    """合并图：v7/v8/v9 候选交叉验证选优（左）+ 跨版本规模-效果散点（右）。

    取代旧"图09 仅 v7 候选"与"图19 左栏 仅 v9 候选"——把三个版本同构的
    "4 候选 × K 折 CV"分析合并为一张，并补上原先只有表格、没有图的 v8 候选。
    左栏：按版本分组的候选 CV val loss（误差棒=折间 std，红框=进入 final 的候选）。
         注意各版本因条件 token 不同，loss 口径不可跨版本直接比，仅看"同版本内候选相对优劣"。
    右栏：跨版本"参数量/上下文 vs CV holdout loss"散点，按版本着色、点大小∝block。
    """
    if reports is None:
        reports = {
            "v7": "outputs/v7_cv_report.json",
            "v8": "outputs/v8_cv_report.json",
            "v9": "outputs/v9_cv_report.json",
        }
    data = {ver: _load_candidates(path, "val_loss") for ver, path in reports.items()}
    data = {ver: rows for ver, rows in data.items() if rows}
    if not data:
        print(f"[skip] {out_path}（无任何候选 CV 报告）")
        return

    fig, (ax1, axr) = plt.subplots(1, 2, figsize=(16, 6.0))

    # ---- 左：按版本分组的候选 CV val loss ----
    x = 0
    xticks, xticklabels = [], []
    group_centers = {}
    all_means = []
    for ver in [v for v in ["v7", "v8", "v9"] if v in data]:
        rows = data[ver]
        xs = []
        for (variant, mean, std, n, _pm, _bk, is_final) in rows:
            color = _VERSION_COLOR[ver] if is_final else "#c7c7c7"
            ax1.bar(x, mean, width=0.8, color=color, edgecolor="white", linewidth=0.5,
                    yerr=std, capsize=3, error_kw={"ecolor": "#444", "elinewidth": 1.0},
                    zorder=3)
            if is_final:  # 进入 final 的候选加红框强调
                ax1.bar(x, mean, width=0.8, fill=False, edgecolor=PALETTE["accent"],
                        linewidth=1.8, zorder=4)
            ax1.text(x, mean + (std or 0) + 0.006,
                     f"{mean:.3f}", ha="center", va="bottom", fontsize=FS["note"], rotation=90)
            short = variant.replace(f"{ver}_", "")
            xticks.append(x)
            xticklabels.append(short)
            xs.append(x)
            all_means.append(mean)
            x += 1
        group_centers[ver] = sum(xs) / len(xs)
        x += 1  # 版本之间留空列

    lo, hi = min(all_means), max(all_means)
    span = hi - lo
    ax1.set_ylim(lo - span * 0.18, hi + span * 0.42)
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xticklabels, fontsize=FS["note"])
    ax1.set_ylabel("CV 验证 loss（越低越好）")
    # 版本组标签（置于柱上方留白区，低于子图标题，避免与说明文字重叠）
    for ver, cx in group_centers.items():
        ax1.text(cx, hi + span * 0.24, ver, ha="center", va="bottom",
                 fontsize=FS["title"], fontweight="bold", color=_VERSION_COLOR[ver])
    ax1.text(0.01, 0.02, "y 轴非 0 起点（放大视图）", transform=ax1.transAxes,
             fontsize=FS["note"], color=PALETTE["note"], va="bottom")
    # 说明文字放进子图标题（在坐标轴之外），避免压住柱顶/版本标签
    ax1.set_title("各版本候选交叉验证选优（v7 / v8 / v9）\n"
                  "loss 口径随版本递增（条件 token 不同），仅比较同版本内候选；红框=进入 final",
                  fontsize=FS["title"])
    ax1.grid(axis="y", alpha=0.25)

    # ---- 右：跨版本规模-效果散点（参数量 vs CV holdout loss）----
    data_ho = {ver: _load_candidates(path, "holdout_loss")
               for ver, path in reports.items()}
    seen_labels = set()
    # 先收集所有点，再对"同版本且参数量相同"的点做标签竖向错落，避免标签互相重叠
    pts = []
    for ver in [v for v in ["v7", "v8", "v9"] if v in data_ho and data_ho[v]]:
        for (variant, mean, std, n, params_M, block, is_final) in data_ho[ver]:
            if mean is None or not params_M:
                continue
            pts.append((ver, variant, mean, std, params_M, block, is_final))
    for ver, variant, mean, std, params_M, block, is_final in pts:
        lbl = ver if ver not in seen_labels else None
        seen_labels.add(ver)
        axr.errorbar(params_M, mean, yerr=std, fmt="none", ecolor=_VERSION_COLOR[ver],
                     elinewidth=1.0, capsize=3, alpha=0.6, zorder=2)
        axr.scatter(params_M, mean, s=80 + block, color=_VERSION_COLOR[ver],
                    edgecolor="white", linewidth=1.0, zorder=3,
                    marker="*" if is_final else "o", label=lbl)
    # 标签错落：按 (版本, 参数量四舍五入) 分组，组内多点时竖向分散标签
    from collections import defaultdict as _dd
    groups = _dd(list)
    for i, (ver, variant, mean, std, params_M, block, is_final) in enumerate(pts):
        groups[(ver, round(params_M, 1))].append(i)
    for key, idxs in groups.items():
        idxs = sorted(idxs, key=lambda j: pts[j][2])  # 按 loss 升序
        m = len(idxs)
        base = (m - 1) / 2.0
        for rank, j in enumerate(idxs):
            ver, variant, mean, std, params_M, block, is_final = pts[j]
            dy = (rank - base) * 13 if m > 1 else 5
            axr.annotate(variant.replace(f"{ver}_", ""), xy=(params_M, mean),
                         xytext=(8, dy), textcoords="offset points",
                         fontsize=6.5, color=_VERSION_COLOR[ver], va="center",
                         arrowprops=(dict(arrowstyle="-", color="#bbbbbb", lw=0.5)
                                     if m > 1 else None))
    axr.set_xlabel("可训练参数量 (百万)")
    axr.set_ylabel("CV holdout loss（越低越好）")
    axr.set_title("跨版本规模/上下文 vs 效果\n（★=进入 final；点大小∝block；按版本着色）")
    axr.margins(x=0.20, y=0.20)
    axr.grid(alpha=0.3)
    axr.legend(title="版本（口径不同）", fontsize=FS["note"], title_fontsize=FS["note"],
               loc="upper right")

    fig.suptitle("图 09　各版本候选选优与规模-效果分析", fontsize=FS["suptitle"])
    add_source_note(fig, "来源: outputs/{v7,v8,v9}_cv_report.json（CV 折均值；loss 口径随版本变化，已注明）")
    plt.tight_layout(rect=(0, 0.03, 1, 0.95))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def _load_quality_evolution():
    """汇总 v5→v9 的"格式合规率"与"押韵/合律质量"（口径随版本演进，已逐版注明）。

    全部取真实产物，不硬编码：
      v5  outputs/quality_report_v5.json（无格式 token，旧近似押韵口径）
      v6  outputs/quality_report_v6.json（格式条件，旧近似押韵口径）
      v7  v7_cv_report final 的格式合规 + v7_rhyme_recompute.json（中华新韵重算）
      v8  v8_full100_report v8_base_final（中华新韵）
      v9  v9_finalists_rerank v9_base_final（平水韵，约束解码后）
    返回 list[dict(version, fmt, rhyme, caliber)]。
    """
    out = []

    def _final_q(path, name):
        if not os.path.exists(path):
            return None
        rep = json.load(open(path, encoding="utf-8"))
        for r in rep.get("runs", []):
            if r.get("model_name") == name:
                return r.get("quality_summary")
        return None

    # v5
    if os.path.exists("outputs/quality_report_v5.json"):
        s = json.load(open("outputs/quality_report_v5.json", encoding="utf-8"))["summary"]
        fc = s.get("format_compliance_rate", {})
        fmt = (sum(fc.values()) / len(fc)) if isinstance(fc, dict) and fc else 0.0
        out.append({"version": "v5", "fmt": fmt * 100,
                    "rhyme": s.get("rhyme_rate", 0) * 100, "caliber": "旧近似"})
    # v6
    if os.path.exists("outputs/quality_report_v6.json"):
        s = json.load(open("outputs/quality_report_v6.json", encoding="utf-8"))["summary"]
        out.append({"version": "v6",
                    "fmt": s.get("requested_format_compliance_rate", 0) * 100,
                    "rhyme": s.get("rhyme_rate", 0) * 100, "caliber": "旧近似"})
    # v7（格式合规取 final=1.0；押韵取中华新韵重算）
    v7q = _load_v7_final_quality()
    if v7q and os.path.exists("outputs/v7_rhyme_recompute.json"):
        rr = json.load(open("outputs/v7_rhyme_recompute.json", encoding="utf-8"))
        out.append({"version": "v7",
                    "fmt": v7q.get("requested_format_compliance_rate", 0) * 100,
                    "rhyme": rr["overall"]["new_rhyme_rate"] * 100, "caliber": "中华新韵"})
    # v8
    v8q = _final_q("outputs/v8_full100_report.json", "v8_base_final")
    if v8q:
        out.append({"version": "v8",
                    "fmt": v8q.get("requested_format_compliance_rate", 0) * 100,
                    "rhyme": v8q.get("rhyme_rate", 0) * 100, "caliber": "中华新韵"})
    # v9（约束解码后，平水韵）
    v9q = _final_q("outputs/v9_finalists_rerank.json", "v9_base_final")
    if v9q:
        out.append({"version": "v9",
                    "fmt": v9q.get("requested_format_compliance_rate", 0) * 100,
                    "rhyme": v9q.get("rhyme_rate", 0) * 100, "caliber": "平水韵"})
    return out


_CALIBER_COLOR = {
    "旧近似": OKABE_ITO["gray"],
    "中华新韵": OKABE_ITO["skyblue"],
    "平水韵": OKABE_ITO["green"],
}


def fig_quality_evolution(out_path: str):
    """合并图：v5→v9 生成质量演进（左=格式合规率，统一口径；右=押韵/合律质量，口径逐版注明）。

    取代旧"图13 仅 v5/v6/v7 质量"——提供报告原先缺失的"单一视图看完 v5→v9 质量演进"。
    左栏格式合规率口径一致，可直接逐版比较；右栏押韵质量因韵书口径随版本演进
    （旧近似→中华新韵→平水韵），按口径着色并显式标注，避免被误读为同尺子。
    """
    rows = _load_quality_evolution()
    if not rows:
        print(f"[skip] {out_path}（缺少质量产物）")
        return
    versions = [r["version"] for r in rows]
    x = np.arange(len(versions))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    # 左：格式合规率（统一口径，可直接比较）
    fmt = [r["fmt"] for r in rows]
    bars = ax1.bar(x, fmt, width=0.6, color=PALETTE["train"], edgecolor="white", linewidth=0.5)
    for b, v in zip(bars, fmt):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=FS["annot"], fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(versions)
    ax1.set_ylabel("请求格式合规率 (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("格式合规率演进（统一口径，可逐版比较）\nv5 无格式 token 仅偶然命中；v6 起引入格式前缀 token 后达到 100%")
    ax1.grid(axis="y", alpha=0.3)

    # 右：押韵/合律质量（口径逐版注明，按口径着色）
    rhyme = [r["rhyme"] for r in rows]
    calibers = [r["caliber"] for r in rows]
    colors = [_CALIBER_COLOR.get(c, OKABE_ITO["gray"]) for c in calibers]
    bars2 = ax2.bar(x, rhyme, width=0.6, color=colors, edgecolor="white", linewidth=0.5)
    for b, v, c in zip(bars2, rhyme, calibers):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=FS["annot"], fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(versions)
    ax2.set_ylabel("押韵率 (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("押韵/合律质量演进（柱色=评测口径）\n口径随版本演进，跨口径柱高不宜直接相减")
    ax2.grid(axis="y", alpha=0.3)
    # 口径图例
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=_CALIBER_COLOR[c], edgecolor="white", label=c)
               for c in ["旧近似", "中华新韵", "平水韵"] if c in calibers]
    ax2.legend(handles=handles, title="评测口径", loc="upper left",
               fontsize=FS["note"], title_fontsize=FS["note"])

    fig.suptitle("图 13　生成质量演进 v5 → v9（格式合规 + 押韵/合律）", fontsize=FS["suptitle"])
    add_source_note(fig, "来源: quality_report_v5/v6 · v7_rhyme_recompute · v8_full100_report · v9_finalists_rerank")
    plt.tight_layout(rect=(0, 0.03, 1, 0.93))
    _save(out_path)
    plt.close()
    print(f"[ok] {out_path}")


def main():
    figures_dir = "figures"
    outputs_dir = "outputs"
    os.makedirs(figures_dir, exist_ok=True)

    # ---- 训练曲线：默认使用 v7 最终模型 v7_longctx_final ----
    # 该模型在 cv_train 全量上重训、无验证集；带验证集的图改用一个完整的
    # v7_longctx 交叉验证折（fold3，同架构/同 batch/同设备跑满 20k 步）。
    v7_final_metrics_path = os.path.join(outputs_dir, "v7", "v7_longctx_final_metrics.json")
    v7_cvfold_metrics_path = os.path.join(outputs_dir, "v7", "v7_longctx_fold3_metrics.json")
    metrics_v6_path = os.path.join(outputs_dir, "metrics_v6.json")
    metrics_v5_path = os.path.join(outputs_dir, "metrics_v5.json")
    metrics_v4_path = os.path.join(outputs_dir, "metrics.json")

    train_metrics_path = None
    for cand in (v7_final_metrics_path, metrics_v6_path, metrics_v5_path, metrics_v4_path):
        if os.path.exists(cand):
            train_metrics_path = cand
            break
    if train_metrics_path is None:
        print("[error] 找不到任何训练指标文件")
        return
    with open(train_metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    # v7 metrics 的 config 结构略不同，补一个 n_params/device/variant 顶层视图给 fig_loss
    if "config" in metrics and "model" in metrics["config"]:
        cfg = metrics["config"]
        metrics["config"] = {
            "n_params": cfg.get("n_params", 0),
            "device": cfg.get("device", ""),
            "variant": cfg.get("variant", ""),
            "train": cfg.get("train", {}),
        }
    print(f"[visualize] 训练曲线来源: {train_metrics_path}")

    # 带验证集的曲线优先使用 CV 折（最终模型无 val）
    cv_metrics = None
    if os.path.exists(v7_cvfold_metrics_path):
        with open(v7_cvfold_metrics_path, encoding="utf-8") as f:
            cv_metrics = json.load(f)
        if "config" in cv_metrics and "model" in cv_metrics["config"]:
            c = cv_metrics["config"]
            cv_metrics["config"] = {
                "n_params": c.get("n_params", 0),
                "device": c.get("device", ""),
                "variant": c.get("variant", "") + " (CV fold)",
                "train": c.get("train", {}),
            }

    # 人类可读的数据来源标注（用于在图底统一标注，避免误读为同一次训练）
    def _src_label(path, metrics_obj):
        base = os.path.basename(path).replace("_metrics.json", "")
        cfg2 = metrics_obj.get("config", {})
        dev = cfg2.get("device", "")
        return f"数据来源: {base}" + (f" · 设备 {dev}" if dev else "")

    train_src = _src_label(train_metrics_path, metrics)
    cv_src = (_src_label(v7_cvfold_metrics_path, cv_metrics) + " · 含验证集") if cv_metrics else train_src

    loss_src = cv_metrics if cv_metrics else metrics

    # ============================================================
    # 当前编号方案（01–15 由本脚本生成；16 由 update_v8、17–18 由 update_v9 生成）
    #   数据层： 01 字符级语料统计 · 02 长度分布 · 03 体裁分布
    #   训练过程：04 损失/困惑度 · 05 学习率 · 06 逐步诊断 · 07 单步耗时 · 08 过拟合诊断
    #   模型分析：09 各版本候选选优(v7/v8/v9 合并 + 跨版本规模散点) · 10 v1–v9 版本演进
    #             11 关键版本曲线(v4v5/v5v6) · 12 注意力(平均+分头)
    #   质量/性能：13 v5→v9 质量演进 · 14 v7 分格式质量(中华新韵口径) · 15 设备吞吐
    # ============================================================

    # ---- 数据相关：优先使用 v7 语料（cv_train + holdout） ----
    v7_data = "data/v7/cv_train.txt"
    if os.path.exists(v7_data):
        data_path = v7_data
    elif os.path.exists("data/poetry_v6.txt"):
        data_path = "data/poetry_v6.txt"
    else:
        data_path = "data/poetry.txt"
    if os.path.exists(data_path):
        print(f"[visualize] 数据图来源: {data_path}")
        # 01：字符级语料统计（合并 字符频率 + 词表覆盖度）
        fig_corpus_stats(data_path, os.path.join(figures_dir, "01_corpus_stats.png"))
        # 02：诗作长度分布
        fig_data_distribution(data_path, os.path.join(figures_dir, "02_data_length.png"))

    # 03：体裁分布（优先 v7 语料）
    genre_data = v7_data if os.path.exists(v7_data) else data_path
    if os.path.exists(genre_data):
        fig_genre_distribution(genre_data, os.path.join(figures_dir, "03_genre_distribution.png"))

    # ---- 训练过程曲线 ----
    # 04/08 使用带验证集的 CV 折；05-07 使用最终模型 run —— 二者来源不同，分别标注
    fig_loss(loss_src, os.path.join(figures_dir, "04_loss_ppl.png"), source=cv_src)
    fig_lr(metrics, os.path.join(figures_dir, "05_lr_schedule.png"), source=train_src)
    # 06：逐步训练诊断（合并 逐步损失 + 梯度范数）
    fig_step_diagnostics(metrics, os.path.join(figures_dir, "06_step_diagnostics.png"), source=train_src)
    fig_iter_time(metrics, os.path.join(figures_dir, "07_iter_time.png"), source=train_src)
    fig_overfit_gap(cv_metrics if cv_metrics else metrics,
                    os.path.join(figures_dir, "08_overfit_gap.png"), source=cv_src)

    # ---- 模型分析 ----
    # 09：各版本候选选优与规模-效果分析（合并 v7/v8/v9 候选 CV + 跨版本规模散点）
    fig_candidate_analysis_all(os.path.join(figures_dir, "09_candidate_analysis.png"))
    # 10：v1–v9 版本迭代对比（九版本 loss 演进的唯一来源）
    fig_versions_compare(os.path.join(figures_dir, "10_versions_compare.png"))

    # 11：关键版本训练曲线对比（合并 v4vsv5 + v5vsv6）
    if (os.path.exists(metrics_v4_path) and os.path.exists(metrics_v5_path)
            and os.path.exists(metrics_v6_path)):
        with open(metrics_v4_path) as f:
            m4 = json.load(f)
        with open(metrics_v5_path) as f:
            m5 = json.load(f)
        with open(metrics_v6_path) as f:
            m6 = json.load(f)
        fig_version_curves(m4, m5, m6, os.path.join(figures_dir, "11_version_curves.png"))

    # ---- 模型行为：注意力（合并 平均 + 分头），用 v7 最终模型 ----
    if os.path.exists("checkpoints/mini_gpt_v7.pt") and os.path.exists("checkpoints/tokenizer_v7.json"):
        ckpt_path, tok_path = "checkpoints/mini_gpt_v7.pt", "checkpoints/tokenizer_v7.json"
    elif os.path.exists("checkpoints/mini_gpt_v6.pt"):
        ckpt_path, tok_path = "checkpoints/mini_gpt_v6.pt", "checkpoints/tokenizer_v6.json"
    else:
        ckpt_path, tok_path = "checkpoints/mini_gpt_v5.pt", "checkpoints/tokenizer.json"
    if os.path.exists(ckpt_path) and os.path.exists(tok_path):
        print(f"[visualize] 注意力图来源: {ckpt_path}")
        # 12：注意力可视化（平均热力图 + 分头网格）
        fig_attention_full(ckpt_path, tok_path, os.path.join(figures_dir, "12_attention.png"))

    # ---- 质量与性能 ----
    # 13：v5→v9 生成质量演进（统一视图：格式合规 + 押韵/合律，口径逐版注明）
    fig_quality_evolution(os.path.join(figures_dir, "13_quality_evolution.png"))
    # 14：v7 分格式质量（押韵率改用中华新韵重算口径）
    v7_quality = _load_v7_final_quality()
    if v7_quality:
        fig_v7_format_quality(v7_quality, os.path.join(figures_dir, "14_v7_format_quality.png"))
    # 15：设备训练吞吐对比（M4 / 4070 / 5090，实测 v7 架构）
    fig_perf_compare(os.path.join(figures_dir, "15_perf_compare.png"))

    # 16：v8 最优模型分格式韵律质量 —— 由 scripts/update_v8_artifacts.py 生成，
    #     仅保留最优模型 v8_base_final，本脚本不重复绘制。

    print("\n[done] 所有图表已生成到 figures/ 目录")


if __name__ == "__main__":
    main()
