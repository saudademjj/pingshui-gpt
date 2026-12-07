#!/usr/bin/env python3
"""Pure-code pixel-crisp rough-sketch SVG generator (Star-History aesthetic).

Design tokens strictly follow minimal-frontend-design:
- 90% neutral (#FFFFFF / #181818 / #6A6A6A / #E5E5E5 in light; #0D1117 / #F0F0F0 / #8B949E / #262C36 in dark)
- 10% single accent (#0066CC light / #3B9EFF dark) matching saudademjj profile badges
- Zero nested cards, zero gradients, zero drop shadows, zero marketing subtitles
- Strict 4px spacing grid with generous 1.5x whitespace
- Deterministic double-stroke rough Bezier paths + 45-deg hachure fills (no external image models)
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "rough"
OUT.mkdir(parents=True, exist_ok=True)

FONT_STACK = "'Geist', -apple-system, BlinkMacSystemFont, 'Inter', 'PingFang SC', 'Hiragino Sans GB', sans-serif"

THEMES = {
    "light": {
        "bg": "#FFFFFF",
        "ink": "#181818",
        "muted": "#6A6A6A",
        "grid": "#E8E8E8",
        "axis": "#181818",
        "neutral_stroke": "#8A8A8A",
        "neutral_fill": "#C8C8C8",
        "accent": "#0066CC",
        "accent_soft": "#CCE0F5",
        "surface": "#FAFAFA",
    },
    "dark": {
        "bg": "#0D1117",
        "ink": "#F0F0F0",
        "muted": "#8B949E",
        "grid": "#242A33",
        "axis": "#E6EDF3",
        "neutral_stroke": "#7D8590",
        "neutral_fill": "#484F58",
        "accent": "#3B9EFF",
        "accent_soft": "#163354",
        "surface": "#161B22",
    },
}


# =============================================================================
# Core Rough.js-style Hand-Drawn Vector Primitives (100% Pure Code)
# =============================================================================

class RoughCanvas:
    def __init__(self, width: int, height: int, bg: str, seed: int = 42) -> None:
        self.w = width
        self.h = height
        self.bg = bg
        self.rng = random.Random(seed)
        self.elems: list[str] = []

    def _jit(self, amp: float) -> float:
        return self.rng.uniform(-amp, amp)

    def rough_line(
        self,
        x1: float, y1: float, x2: float, y2: float,
        stroke: str, sw: float = 1.8, roughness: float = 1.2,
        double: bool = True, dash: str = "", opacity: float = 1.0,
    ) -> None:
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1e-3:
            return
        max_off = min(roughness * 1.4, length * 0.04)
        passes = 2 if double else 1
        for p in range(passes):
            a = max_off * (1.0 if p == 0 else 0.7)
            sx = x1 + self._jit(a * 0.4)
            sy = y1 + self._jit(a * 0.4)
            ex = x2 + self._jit(a * 0.4)
            ey = y2 + self._jit(a * 0.4)
            # Midpoint bow + slight cubic perturbation (classic rough.js look)
            c1x = sx + (ex - sx) * 0.35 + self._jit(a)
            c1y = sy + (ey - sy) * 0.35 + self._jit(a)
            c2x = sx + (ex - sx) * 0.68 + self._jit(a)
            c2y = sy + (ey - sy) * 0.68 + self._jit(a)
            d = f"M {sx:.1f} {sy:.1f} C {c1x:.1f} {c1y:.1f}, {c2x:.1f} {c2y:.1f}, {ex:.1f} {ey:.1f}"
            op = opacity * (1.0 if p == 0 else 0.62)
            w = sw if p == 0 else sw * 0.85
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            self.elems.append(
                f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{w:.2f}" '
                f'stroke-linecap="round" stroke-linejoin="round" stroke-opacity="{op:.2f}"{dash_attr}/>'
            )

    def rough_polyline(
        self, pts: list[tuple[float, float]], stroke: str, sw: float = 2.4,
        roughness: float = 1.1, dash: str = "",
    ) -> None:
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            self.rough_line(x1, y1, x2, y2, stroke=stroke, sw=sw, roughness=roughness, double=True, dash=dash)

    def rough_rect(
        self, x: float, y: float, w: float, h: float,
        stroke: str, fill: str = "none", sw: float = 1.8,
        roughness: float = 1.2, r: float = 12.0, hachure: str = "", hachure_gap: float = 8.0,
    ) -> None:
        if fill != "none":
            self.elems.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
                f'rx="{r:.1f}" ry="{r:.1f}" fill="{fill}" stroke="none"/>'
            )
        if hachure:
            # 45-degree hand-drawn hachure lines clipped cleanly inside rect
            step = hachure_gap
            d_max = w + h
            pos = step * 0.6
            while pos < d_max:
                # Line x_local + y_local = pos
                xa = max(0.0, pos - h)
                ya = pos - xa
                xb = min(w, pos)
                yb = pos - xb
                if math.hypot(xb - xa, yb - ya) > 2.0:
                    self.rough_line(
                        x + xa, y + ya, x + xb, y + yb,
                        stroke=hachure, sw=1.25, roughness=0.85, double=False, opacity=0.72
                    )
                pos += step

        if r <= 2.0:
            self.rough_line(x, y, x + w, y, stroke=stroke, sw=sw, roughness=roughness)
            self.rough_line(x + w, y, x + w, y + h, stroke=stroke, sw=sw, roughness=roughness)
            self.rough_line(x + w, y + h, x, y + h, stroke=stroke, sw=sw, roughness=roughness)
            self.rough_line(x, y + h, x, y, stroke=stroke, sw=sw, roughness=roughness)
        else:
            # Double-pass hand-sketched rounded rectangle
            for p in range(2):
                j = roughness * (0.55 if p == 0 else 0.9)
                ox, oy = self._jit(j), self._jit(j)
                op = 1.0 if p == 0 else 0.52
                pw = sw if p == 0 else sw * 0.8
                self.elems.append(
                    f'<rect x="{x + ox:.1f}" y="{y + oy:.1f}" width="{w + self._jit(j):.1f}" '
                    f'height="{h + self._jit(j):.1f}" rx="{r:.1f}" ry="{r:.1f}" fill="none" '
                    f'stroke="{stroke}" stroke-width="{pw:.2f}" stroke-opacity="{op:.2f}"/>'
                )

    def rough_circle(
        self, cx: float, cy: float, radius: float,
        stroke: str, fill: str = "none", sw: float = 2.0,
    ) -> None:
        if fill != "none":
            self.elems.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" fill="{fill}" stroke="none"/>'
            )
        for p in range(2):
            rx = radius + self._jit(0.6)
            ry = radius + self._jit(0.6)
            ox, oy = self._jit(0.5), self._jit(0.5)
            op = 1.0 if p == 0 else 0.6
            self.elems.append(
                f'<ellipse cx="{cx + ox:.1f}" cy="{cy + oy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" '
                f'fill="none" stroke="{stroke}" stroke-width="{sw * (1.0 if p == 0 else 0.8):.2f}" '
                f'stroke-opacity="{op:.2f}"/>'
            )

    def rough_arrow(self, x1: float, y1: float, x2: float, y2: float, stroke: str, sw: float = 1.8) -> None:
        self.rough_line(x1, y1, x2, y2, stroke=stroke, sw=sw, roughness=0.9)
        ang = math.atan2(y2 - y1, x2 - x1)
        head = 8.5
        for delta in (2.6, -2.6):
            hx = x2 + head * math.cos(ang + delta)
            hy = y2 + head * math.sin(ang + delta)
            self.rough_line(x2, y2, hx, hy, stroke=stroke, sw=sw, roughness=0.4, double=False)

    def text(
        self, x: float, y: float, content: str, fill: str,
        size: int = 14, weight: int = 400, anchor: str = "start",
        baseline: str = "alphabetic",
    ) -> None:
        self.elems.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-family="{FONT_STACK}" '
            f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
            f'dominant-baseline="{baseline}">{escape(content)}</text>'
        )

    def render(self) -> str:
        body = "\n  ".join(self.elems)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}">\n'
            f'  <rect width="100%" height="100%" fill="{self.bg}" rx="12" ry="12"/>\n'
            f'  {body}\n'
            f'</svg>\n'
        )


# =============================================================================
# Chart 1: Minimalist Hand-Drawn Pipeline Architecture (Flat, Zero Nesting)
# =============================================================================
def build_architecture(lang: str, mode: str) -> str:
    t = THEMES[mode]
    W, H = 960, 296
    c = RoughCanvas(W, H, bg=t["bg"], seed=101)

    title = "Pingshui-GPT v11 / v12-Modern Architecture" if lang == "en" else "Pingshui-GPT v11 / v12-Modern 架构"
    c.text(48, 52, title, fill=t["ink"], size=18, weight=700)

    if lang == "en":
        nodes = [
            ("Prefix Tokens", ["[FMT] 5jj · 7jj · 5lv · 7lv · ci", "[TONE] 4 tone patterns", "[TITLE] · [CIPAI] 16 forms"], False),
            ("Backbone 29M / 103M", ["v11: 10L · 8H · 448D · ctx 256", "v12: 18L · 16Q:4KV · 704D", "RoPE · SwiGLU · QK-Norm"], True),
            ("DPO + GRPO Align", ["30K+ pairs · Qwen2.5-32B judge", "Multi-step GRPO (mu=2)", "Inner-tone & Cipai reward"], False),
            ("Decode v3 + Rerank", ["8,079-char Pingshui table", "2/4/6 inner tone · 0 sanping", "100% strict · OOD 0.0005"], False),
        ]
    else:
        nodes = [
            ("条件前缀", ["[FMT] 五绝/七绝/五律/七律/词", "[TONE] 平仄四谱", "[TITLE] 诗题 · [CIPAI] 16词牌"], False),
            ("主干 29M / 103M", ["v11: 10层 · 8头 · 448维", "v12: 18层 · 16Q:4KV · 704维", "RoPE · SwiGLU · Muon"], True),
            ("DPO + GRPO 对齐", ["30K+ 偏好对 · 大模型裁判", "多步 GRPO (mu=2)", "句内平仄与词牌复合奖励"], False),
            ("约束解码 v3 + 重排", ["8,079 字静态平水韵表", "句内 2/4/6 平仄 · 零三平调", "100% 合律 · OOD 0.0005"], False),
        ]

    box_w = 196
    box_h = 160
    gap = 28
    start_x = 46
    start_y = 88

    for i, (head, lines, is_accent) in enumerate(nodes):
        bx = start_x + i * (box_w + gap)
        stroke = t["accent"] if is_accent else t["ink"]
        fill = t["accent_soft"] if is_accent else t["surface"]
        c.rough_rect(bx, start_y, box_w, box_h, stroke=stroke, fill=fill, sw=2.0 if is_accent else 1.6, roughness=1.1, r=12)

        # Step index & title (strict 4px multiples)
        c.text(bx + 16, start_y + 32, head, fill=t["accent"] if is_accent else t["ink"], size=15, weight=700)
        for j, line in enumerate(lines):
            c.text(bx + 16, start_y + 68 + j * 28, line, fill=t["muted"], size=12, weight=400)

        if i < len(nodes) - 1:
            ax1 = bx + box_w + 4
            ax2 = bx + box_w + gap - 6
            ay = start_y + box_h / 2
            c.rough_arrow(ax1, ay, ax2, ay, stroke=t["ink"], sw=1.8)

    return c.render()


# =============================================================================
# Chart 2: Star-History Style Hand-Drawn Scaling Curve (v9 -> v10 -> v12-Modern)
# =============================================================================
def build_scaling(lang: str, mode: str) -> str:
    t = THEMES[mode]
    W, H = 960, 416
    c = RoughCanvas(W, H, bg=t["bg"], seed=202)

    title = "Scaling & WSD Annealing (v9 -> v12-Modern)" if lang == "en" else "参数扩展与 WSD 退火曲线（v9 → v12-Modern）"
    c.text(48, 52, title, fill=t["ink"], size=18, weight=700)

    # Legend (top-right, minimal, no box)
    lx1 = 480
    c.rough_line(lx1, 46, lx1 + 24, 46, stroke=t["neutral_stroke"], sw=2.2, dash="6 4")
    c.text(lx1 + 32, 51, "v9 · 4.07M" if lang == "en" else "v9 · 407万字", fill=t["muted"], size=12, weight=500)
    lx2 = 608
    c.rough_line(lx2, 46, lx2 + 24, 46, stroke=t["ink"], sw=2.2)
    c.text(lx2 + 32, 51, "v10 AdamW" if lang == "en" else "v10 AdamW", fill=t["ink"], size=12, weight=500)
    lx3 = 736
    c.rough_line(lx3, 46, lx3 + 24, 46, stroke=t["accent"], sw=2.6)
    c.text(lx3 + 32, 51, "v12 Muon+GQA+WSD", fill=t["accent"], size=12, weight=600)

    # Plot area (4px grid)
    px0, py0 = 88, 96
    pw, ph = 816, 244
    px1, py1 = px0 + pw, py0 + ph

    x_min, x_max = 0.0, 112.0
    y_min, y_max = 3.35, 3.85

    def sx(v: float) -> float:
        return px0 + (v - x_min) / (x_max - x_min) * pw

    def sy(v: float) -> float:
        return py1 - (v - y_min) / (y_max - y_min) * ph

    # Horizontal grid + Y ticks
    for yv in (3.40, 3.50, 3.60, 3.70, 3.80):
        yy = sy(yv)
        c.rough_line(px0, yy, px1, yy, stroke=t["grid"], sw=1.1, roughness=0.6, double=False)
        c.text(px0 - 12, yy + 4, f"{yv:.2f}", fill=t["muted"], size=12, anchor="end")

    # X ticks
    for xv in (0, 20, 40, 60, 80, 100):
        xx = sx(xv)
        c.rough_line(xx, py1, xx, py1 + 6, stroke=t["axis"], sw=1.4, roughness=0.4, double=False)
        c.text(xx, py1 + 24, f"{xv}M", fill=t["muted"], size=12, anchor="middle")

    # Hand-drawn L-axes
    c.rough_line(px0, py0, px0, py1, stroke=t["axis"], sw=2.0, roughness=1.0)
    c.rough_line(px0, py1, px1, py1, stroke=t["axis"], sw=2.0, roughness=1.0)

    # Axis labels
    c.text(px0 + pw / 2, H - 16, "Parameters" if lang == "en" else "模型参数量", fill=t["muted"], size=13, weight=500, anchor="middle")
    c.text(px0, py0 - 12, "Holdout Loss (lower is better)" if lang == "en" else "验证集 Loss（越低越好）", fill=t["muted"], size=12, weight=500)

    # Series 1: v9 (4.07M chars) — neutral dashed
    v9_data = [(5.65, 3.7590), (7.90, 3.8003), (14.30, 3.8001)]
    v9_pts = [(sx(x), sy(y)) for x, y in v9_data]
    c.rough_polyline(v9_pts, stroke=t["neutral_stroke"], sw=2.2, roughness=1.0, dash="6 4")
    for cx, cy in v9_pts:
        c.rough_circle(cx, cy, 4.5, stroke=t["neutral_stroke"], fill=t["bg"], sw=1.8)
    c.text(sx(14.30) + 10, sy(3.8001) + 4, "v9_deep · 3.800", fill=t["muted"], size=12)
    c.text(sx(5.65) + 8, sy(3.7590) + 18, "v9_base · 3.759", fill=t["muted"], size=12)

    # Series 2: v10 AdamW (22.33M chars) — neutral dark solid
    v10_data = [(18.45, 3.7003), (29.39, 3.6699), (46.06, 3.6767)]
    v10_pts = [(sx(x), sy(y)) for x, y in v10_data]
    c.rough_polyline(v10_pts, stroke=t["ink"], sw=2.4, roughness=1.0)
    for idx, (cx, cy) in enumerate(v10_pts):
        c.rough_circle(cx, cy, 5.0, stroke=t["ink"], fill=t["bg"], sw=2.0)

    # v10 HQ vertical drop
    hq10_x, hq10_y = sx(29.39), sy(3.6162)
    c.rough_line(sx(29.39), sy(3.6699) + 6, hq10_x, hq10_y - 6, stroke=t["ink"], sw=1.6, dash="4 4", double=False)
    c.rough_circle(hq10_x, hq10_y, 5.5, stroke=t["ink"], fill=t["ink"], sw=2.0)

    c.text(sx(29.39), sy(3.6699) - 12, "v10_sm · 3.670", fill=t["ink"], size=12, weight=600, anchor="middle")
    c.text(sx(46.06) + 10, sy(3.6767) + 4, "v10_m · 3.677 (AdamW wall)" if lang == "en" else "v10_m · 3.677（AdamW 瓶颈）", fill=t["muted"], size=12)
    c.text(hq10_x + 12, hq10_y + 18, "v10_sm_hq · 3.616 (PPL 37.2)", fill=t["ink"], size=12, weight=600)

    # Series 3: v12-Modern (103.16M, Muon + GQA + Z-Loss + WSD + EMA) — single accent
    v12_base_x, v12_base_y = sx(103.16), sy(3.5430)
    v12_hq_x, v12_hq_y = sx(103.16), sy(3.4051)
    c.rough_line(sx(29.39) + 6, sy(3.6699) + 2, v12_base_x - 6, v12_base_y - 2, stroke=t["accent"], sw=2.4, dash="7 5", roughness=0.9)
    c.rough_line(v12_base_x, v12_base_y + 7, v12_hq_x, v12_hq_y - 7, stroke=t["accent"], sw=2.6, roughness=0.7)
    c.rough_circle(v12_base_x, v12_base_y, 6.0, stroke=t["accent"], fill=t["bg"], sw=2.2)
    c.rough_circle(v12_hq_x, v12_hq_y, 7.0, stroke=t["accent"], fill=t["accent"], sw=2.2)

    c.text(v12_base_x - 14, v12_base_y + 18, "v12_base (103.2M) · 3.543 (PPL 34.6)", fill=t["accent"], size=12, weight=600, anchor="end")
    c.text(v12_hq_x - 14, v12_hq_y + 4, "v12_hq + EMA · 3.405 (PPL 30.1)", fill=t["accent"], size=13, weight=700, anchor="end")

    return c.render()


# =============================================================================
# Chart 3: Star-History Style Hand-Drawn Bar Benchmark (v10/v11/v12 vs Qwen2.5-32B)
# =============================================================================
def build_benchmark(lang: str, mode: str) -> str:
    t = THEMES[mode]
    W, H = 960, 424
    c = RoughCanvas(W, H, bg=t["bg"], seed=303)

    title = "Unconstrained Baseline: Pingshui-GPT vs. Qwen2.5-32B" if lang == "en" else "无约束直出评测：Pingshui-GPT vs. Qwen2.5-32B"
    c.text(48, 44, title, fill=t["ink"], size=18, weight=700)

    # Legend row cleanly below title (strict 4px multiples)
    legend_y = 76
    items = [
        ("Qwen2.5-32B (32.8B)", t["neutral_stroke"], t["bg"], "", t["muted"], 500),
        ("v10_sm_hq (29.4M)", t["ink"], t["bg"], t["neutral_fill"], t["muted"], 500),
        ("v11_sm_grpo (29.4M)", t["accent"], t["accent_soft"], t["accent"], t["accent"], 700),
        ("v12_modern_grpo (103.2M)", t["accent"], t["accent"], "", t["accent"], 700),
    ]
    lx = 48
    for label, st, fl, hc, tc, wt in items:
        c.rough_rect(lx, legend_y - 12, 16, 16, stroke=st, fill=fl, sw=1.5, roughness=0.5, r=2, hachure=hc, hachure_gap=5)
        c.text(lx + 24, legend_y + 1, label, fill=tc, size=12, weight=wt)
        lx += 220

    px0, py0 = 80, 116
    pw, ph = 832, 224
    px1, py1 = px0 + pw, py0 + ph

    def sy(pct: float) -> float:
        return py1 - (pct / 100.0) * ph

    for pct in (0, 25, 50, 75, 100):
        yy = sy(pct)
        if pct > 0:
            c.rough_line(px0, yy, px1, yy, stroke=t["grid"], sw=1.1, roughness=0.6, double=False)
        c.text(px0 - 12, yy + 4, f"{pct}%", fill=t["muted"], size=12, anchor="end")

    c.rough_line(px0, py0, px0, py1, stroke=t["axis"], sw=2.0, roughness=1.0)
    c.rough_line(px0, py1, px1, py1, stroke=t["axis"], sw=2.0, roughness=1.0)

    if lang == "en":
        groups = [
            ("Strict Prosody ↑", [52.0, 72.0, 93.5, 89.5]),
            ("Inner-Line Tone ↑", [84.7, 93.0, 99.8, 99.0]),
            ("Out-of-Rhyme ↓", [41.0, 15.5, 1.0, 2.0]),
            ("Composite R_rule ↑", [75.2, 87.0, 98.0, 96.1]),
        ]
    else:
        groups = [
            ("严口径合律 ↑", [52.0, 72.0, 93.5, 89.5]),
            ("句内平仄 ↑", [84.7, 93.0, 99.8, 99.0]),
            ("严口径出韵 ↓", [41.0, 15.5, 1.0, 2.0]),
            ("综合规则分 ↑", [75.2, 87.0, 98.0, 96.1]),
        ]

    n = len(groups)
    slot = pw / n
    bar_w = 34
    bar_gap = 8
    total_gw = 4 * bar_w + 3 * bar_gap

    bar_styles = [
        (t["neutral_stroke"], t["bg"], "", t["muted"], 500),
        (t["ink"], t["bg"], t["neutral_fill"], t["muted"], 600),
        (t["accent"], t["accent_soft"], t["accent"], t["accent"], 700),
        (t["accent"], t["accent"], "", t["accent"], 700),
    ]

    for i, (label, vals) in enumerate(groups):
        cx = px0 + slot * (i + 0.5)
        gx0 = cx - total_gw / 2

        for j, val in enumerate(vals):
            bx = gx0 + j * (bar_w + bar_gap)
            bh = max(3.0, (val / 100.0) * ph)
            st, fl, hc, tc, wt = bar_styles[j]
            c.rough_rect(bx, py1 - bh, bar_w, bh, stroke=st, fill=fl, sw=1.7, roughness=0.8, r=2, hachure=hc, hachure_gap=6.5)
            c.text(bx + bar_w / 2, py1 - bh - 8, f"{val:.1f}", fill=tc, size=11, weight=wt, anchor="middle")

        c.text(cx, py1 + 28, label, fill=t["ink"], size=13, weight=600, anchor="middle")

    foot = "All metrics measured without decoding constraints (docs/v9_to_v12_comparison.json & qwen32b_showdown.json)" if lang == "en" else "全部指标均为无约束直出基线（见 docs/v9_to_v12_comparison.json 与 qwen32b_showdown.json）"
    c.text(px0, H - 16, foot, fill=t["muted"], size=11, weight=400)

    return c.render()


# =============================================================================
# Chart 4: GitHub Social Preview (1280 x 640, pure-code minimalist rough SVG)
# =============================================================================
def build_social_preview() -> str:
    t = THEMES["light"]
    W, H = 1280, 640
    c = RoughCanvas(W, H, bg=t["bg"], seed=404)

    # Outer subtle hairline frame (4px grid)
    c.rough_rect(24, 24, W - 48, H - 48, stroke=t["grid"], fill="none", sw=1.4, roughness=0.7, r=16)

    # Left column: Title, crisp technical line, 3 key numbers (no slogan, no nested cards)
    lx = 88
    c.text(lx, 176, "Pingshui-GPT", fill=t["ink"], size=56, weight=700)
    c.text(lx, 232, "Chinese classical poetry GPT (29.4M / 103.2M)", fill=t["muted"], size=22, weight=400)
    c.text(lx, 268, "RoPE · SwiGLU · QK-Norm · GQA · Muon · GRPO", fill=t["muted"], size=18, weight=400)

    # Divider stroke
    c.rough_line(lx, 320, lx + 512, 320, stroke=t["grid"], sw=1.6, roughness=0.7, double=False)

    # 3 metric columns (flat, pure typography + spacing)
    metrics = [
        ("93.5%", "Unconstrained Prosody"),
        ("100%", "Decode v3 + Rerank"),
        ("30.1", "v12 Holdout PPL"),
    ]
    for i, (num, label) in enumerate(metrics):
        mx = lx + i * 180
        c.text(mx, 396, num, fill=t["accent"] if i == 0 else t["ink"], size=34, weight=700)
        c.text(mx, 428, label, fill=t["muted"], size=14, weight=400)

    # Minimal bottom-left repo path
    c.text(lx, 548, "github.com/saudademjj/pingshui-gpt", fill=t["muted"], size=16, weight=500)

    # Right column: Compact Star-History style rough scaling plot (real v9/v10/v12 numbers)
    px0, py0 = 688, 148
    pw, ph = 496, 336
    px1, py1 = px0 + pw, py0 + ph

    x_min, x_max = 0.0, 112.0
    y_min, y_max = 3.35, 3.85

    def sx(v: float) -> float:
        return px0 + (v - x_min) / (x_max - x_min) * pw

    def sy(v: float) -> float:
        return py1 - (v - y_min) / (y_max - y_min) * ph

    c.text(px0, py0 - 20, "Holdout Loss: v9 -> v10 -> v12-Modern", fill=t["ink"], size=18, weight=700)

    for yv in (3.40, 3.50, 3.60, 3.70, 3.80):
        yy = sy(yv)
        c.rough_line(px0, yy, px1, yy, stroke=t["grid"], sw=1.1, roughness=0.5, double=False)
        c.text(px0 - 12, yy + 5, f"{yv:.2f}", fill=t["muted"], size=13, anchor="end")

    for xv in (0, 20, 40, 60, 80, 100):
        xx = sx(xv)
        c.rough_line(xx, py1, xx, py1 + 6, stroke=t["axis"], sw=1.5, roughness=0.4, double=False)
        c.text(xx, py1 + 28, f"{xv}M", fill=t["muted"], size=13, anchor="middle")

    c.rough_line(px0, py0, px0, py1, stroke=t["axis"], sw=2.2, roughness=1.0)
    c.rough_line(px0, py1, px1, py1, stroke=t["axis"], sw=2.2, roughness=1.0)

    # v9 curve
    v9_pts = [(sx(5.65), sy(3.7590)), (sx(7.90), sy(3.8003)), (sx(14.30), sy(3.8001))]
    c.rough_polyline(v9_pts, stroke=t["neutral_stroke"], sw=2.4, roughness=1.0, dash="6 4")
    for cx, cy in v9_pts:
        c.rough_circle(cx, cy, 5.0, stroke=t["neutral_stroke"], fill=t["bg"], sw=1.8)
    c.text(sx(14.30) + 12, sy(3.8001) + 4, "v9 · 3.800", fill=t["muted"], size=13, weight=500)

    # v10 curve
    v10_pts = [(sx(18.45), sy(3.7003)), (sx(29.39), sy(3.6699)), (sx(46.06), sy(3.6767))]
    c.rough_polyline(v10_pts, stroke=t["ink"], sw=2.6, roughness=1.0)
    for cx, cy in v10_pts:
        c.rough_circle(cx, cy, 5.5, stroke=t["ink"], fill=t["bg"], sw=2.0)

    hq10_x, hq10_y = sx(29.39), sy(3.6162)
    c.rough_line(sx(29.39), sy(3.6699) + 7, hq10_x, hq10_y - 7, stroke=t["ink"], sw=1.8, dash="4 4", double=False)
    c.rough_circle(hq10_x, hq10_y, 6.0, stroke=t["ink"], fill=t["ink"], sw=2.0)
    c.text(hq10_x + 4, hq10_y + 24, "v10_sm_hq · PPL 37.2", fill=t["ink"], size=13, weight=600)

    # v12-Modern Muon+GQA+WSD drop
    v12_bx, v12_by = sx(103.16), sy(3.5430)
    v12_hx, v12_hy = sx(103.16), sy(3.4051)
    c.rough_line(sx(29.39) + 7, sy(3.6699) + 2, v12_bx - 7, v12_by - 2, stroke=t["accent"], sw=2.6, dash="7 5", roughness=0.9)
    c.rough_line(v12_bx, v12_by + 7, v12_hx, v12_hy - 7, stroke=t["accent"], sw=2.8, roughness=0.7)
    c.rough_circle(v12_bx, v12_by, 6.5, stroke=t["accent"], fill=t["bg"], sw=2.2)
    c.rough_circle(v12_hx, v12_hy, 7.5, stroke=t["accent"], fill=t["accent"], sw=2.2)
    c.text(v12_bx - 14, v12_by + 20, "v12_base · PPL 34.6", fill=t["accent"], size=13, weight=600, anchor="end")
    c.text(v12_hx - 14, v12_hy + 5, "v12_hq+EMA · PPL 30.1", fill=t["accent"], size=14, weight=700, anchor="end")

    return c.render()


def main() -> None:
    builders = {
        "architecture": build_architecture,
        "scaling": build_scaling,
        "benchmark": build_benchmark,
    }
    for name, fn in builders.items():
        for lang in ("en", "zh"):
            for mode in ("light", "dark"):
                suffix = "" if lang == "en" else "-zh"
                path = OUT / f"{name}{suffix}-{mode}.svg"
                path.write_text(fn(lang, mode), encoding="utf-8")
                print(f"[ok] {path.relative_to(ROOT)}")

    assets_dir = ROOT / "docs" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    sp_svg = assets_dir / "social-preview.svg"
    sp_svg.write_text(build_social_preview(), encoding="utf-8")
    print(f"[ok] {sp_svg.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
