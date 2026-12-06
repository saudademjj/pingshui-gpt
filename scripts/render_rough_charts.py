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

    title = "Pingshui-GPT v10 Architecture" if lang == "en" else "Pingshui-GPT v10 架构"
    c.text(48, 52, title, fill=t["ink"], size=18, weight=700)

    if lang == "en":
        nodes = [
            ("Prefix Tokens", ["[FMT]  5jj · 7jj · 5lv · 7lv · ci", "[TONE] 4 tone patterns", "[TITLE] topic / [CIPAI]"], False),
            ("MiniGPT  29.4M", ["10L · 8H · 448D · ctx 256", "RoPE · RMSNorm · SwiGLU", "QK-Norm · Prosody Head"], True),
            ("Pingshui Decode", ["8,079-char static table", "First-line rhyme lock", "Polyphone intersection"], False),
            ("Multi-Dim Rerank", ["Logic mutex check", "31 synonym fields", "Bigram OOD · Structure"], False),
        ]
    else:
        nodes = [
            ("条件前缀", ["[FMT] 五绝 / 七绝 / 五律 / 七律", "[TONE] 平仄四谱", "[TITLE] 诗题 · [CIPAI] 词牌"], False),
            ("MiniGPT  29.4M", ["10层 · 8头 · 448维 · ctx 256", "RoPE · RMSNorm · SwiGLU", "QK-Norm · 格律辅助头"], True),
            ("平水韵约束解码", ["8,079 字静态平水韵表", "首句韵部预定 + 交集锁韵", "多音字候选集 + 阶梯兜底"], False),
            ("多维重排序", ["昼夜 / 晴雨 / 季节一致", "31 语义场合掌检测", "雅俗 OOD · 起承转合"], False),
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
# Chart 2: Star-History Style Hand-Drawn Scaling Curve (v9 vs v10)
# =============================================================================
def build_scaling(lang: str, mode: str) -> str:
    t = THEMES[mode]
    W, H = 960, 400
    c = RoughCanvas(W, H, bg=t["bg"], seed=202)

    title = "Validation Loss vs. Model Size" if lang == "en" else "参数量与验证集 Loss"
    c.text(48, 52, title, fill=t["ink"], size=18, weight=700)

    # Legend (top-right, minimal, no box)
    lx = 608
    c.rough_line(lx, 46, lx + 28, 46, stroke=t["neutral_stroke"], sw=2.4, dash="6 4")
    c.text(lx + 36, 51, "v9 · 4.07M chars" if lang == "en" else "v9 · 407 万字", fill=t["muted"], size=13, weight=500)
    lx2 = 776
    c.rough_line(lx2, 46, lx2 + 28, 46, stroke=t["accent"], sw=2.6)
    c.text(lx2 + 36, 51, "v10 · 22.33M chars" if lang == "en" else "v10 · 2,233 万字", fill=t["accent"], size=13, weight=600)

    # Plot area (4px grid)
    px0, py0 = 88, 92
    pw, ph = 816, 236
    px1, py1 = px0 + pw, py0 + ph

    x_min, x_max = 0.0, 50.0
    y_min, y_max = 3.58, 3.84

    def sx(v: float) -> float:
        return px0 + (v - x_min) / (x_max - x_min) * pw

    def sy(v: float) -> float:
        return py1 - (v - y_min) / (y_max - y_min) * ph

    # Horizontal grid + Y ticks
    for yv in (3.60, 3.65, 3.70, 3.75, 3.80):
        yy = sy(yv)
        c.rough_line(px0, yy, px1, yy, stroke=t["grid"], sw=1.1, roughness=0.6, double=False)
        c.text(px0 - 12, yy + 4, f"{yv:.2f}", fill=t["muted"], size=12, anchor="end")

    # X ticks
    for xv in (0, 10, 20, 30, 40, 50):
        xx = sx(xv)
        c.rough_line(xx, py1, xx, py1 + 6, stroke=t["axis"], sw=1.4, roughness=0.4, double=False)
        c.text(xx, py1 + 24, f"{xv}M", fill=t["muted"], size=12, anchor="middle")

    # Hand-drawn L-axes (classic Star History axes)
    c.rough_line(px0, py0, px0, py1, stroke=t["axis"], sw=2.0, roughness=1.0)
    c.rough_line(px0, py1, px1, py1, stroke=t["axis"], sw=2.0, roughness=1.0)

    # Axis labels
    c.text(px0 + pw / 2, H - 16, "Parameters" if lang == "en" else "模型参数量", fill=t["muted"], size=13, weight=500, anchor="middle")
    c.text(px0, py0 - 12, "Loss (lower is better)" if lang == "en" else "Loss（越低越好）", fill=t["muted"], size=12, weight=500)

    # Series 1: v9 (4.07M chars) — neutral grey dashed rough curve
    v9_data = [(5.65, 3.7590, "v9_base 5.65M"), (7.90, 3.8003, "v9_mid"), (14.30, 3.8001, "v9_deep 14.3M")]
    v9_pts = [(sx(x), sy(y)) for x, y, _ in v9_data]
    c.rough_polyline(v9_pts, stroke=t["neutral_stroke"], sw=2.4, roughness=1.1, dash="7 5")
    for (x, y, lb), (cx, cy) in zip(v9_data, v9_pts):
        c.rough_circle(cx, cy, 5.0, stroke=t["neutral_stroke"], fill=t["bg"], sw=2.0)
        if x == 5.65:
            c.text(cx + 8, cy + 16, "v9_base (3.759)", fill=t["muted"], size=12)
        elif x == 14.30:
            c.text(cx + 10, cy - 8, "v9_deep (3.800)", fill=t["muted"], size=12)

    # Series 2: v10 (22.33M chars) — single accent solid rough curve
    v10_data = [(18.45, 3.7003), (29.39, 3.6699), (46.06, 3.6767)]
    v10_pts = [(sx(x), sy(y)) for x, y in v10_data]
    c.rough_polyline(v10_pts, stroke=t["accent"], sw=2.8, roughness=1.1)
    for (x, y), (cx, cy) in zip(v10_data, v10_pts):
        is_best = (x == 29.39)
        c.rough_circle(cx, cy, 6.5 if is_best else 5.0, stroke=t["accent"], fill=t["accent"] if is_best else t["bg"], sw=2.2)

    # Labels for v10 points (well-spaced)
    c.text(sx(18.45), sy(3.7003) - 14, "v10_s · 3.700", fill=t["muted"], size=12, anchor="middle")
    c.text(sx(29.39) + 12, sy(3.6699) - 12, "v10_sm · 3.670 (PPL 39.25)", fill=t["accent"], size=13, weight=700)
    c.text(sx(46.06) - 8, sy(3.6767) - 14, "v10_m · 3.677", fill=t["muted"], size=12, anchor="end")

    # HQ fine-tuned holdout point connected vertically
    hq_x, hq_y = sx(29.39), sy(3.6162)
    c.rough_line(sx(29.39), sy(3.6699) + 7, hq_x, hq_y - 7, stroke=t["accent"], sw=1.8, dash="4 4", double=False)
    c.rough_circle(hq_x, hq_y, 6.5, stroke=t["accent"], fill=t["accent"], sw=2.2)
    hq_label = "v10_sm_hq Holdout · 3.616 (PPL 37.20)" if lang == "en" else "v10_sm_hq Holdout · 3.616 (PPL 37.20)"
    c.text(hq_x + 14, hq_y + 4, hq_label, fill=t["accent"], size=13, weight=700)

    return c.render()


# =============================================================================
# Chart 3: Star-History Style Hand-Drawn Bar Benchmark (v9 vs v10_sm_hq)
# =============================================================================
def build_benchmark(lang: str, mode: str) -> str:
    t = THEMES[mode]
    W, H = 960, 400
    c = RoughCanvas(W, H, bg=t["bg"], seed=303)

    title = "Strict Pingshui Prosody: v9 vs. v10_sm_hq" if lang == "en" else "平水韵严口径评测：v9 vs. v10_sm_hq"
    c.text(48, 52, title, fill=t["ink"], size=18, weight=700)

    # Legend (top-right)
    c.rough_rect(648, 36, 16, 16, stroke=t["neutral_stroke"], fill=t["bg"], sw=1.5, roughness=0.6, r=2, hachure=t["neutral_fill"], hachure_gap=5)
    c.text(672, 49, "v9 (5.65M)", fill=t["muted"], size=13, weight=500)
    c.rough_rect(772, 36, 16, 16, stroke=t["accent"], fill=t["accent_soft"], sw=1.6, roughness=0.6, r=2, hachure=t["accent"], hachure_gap=5)
    c.text(796, 49, "v10_sm_hq (29.4M)", fill=t["accent"], size=13, weight=600)

    px0, py0 = 88, 96
    pw, ph = 816, 224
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
            ("Baseline\nStrict Prosody ↑", 55.0, 75.0),
            ("Baseline\nOut-of-Rhyme ↓", 27.5, 5.0),
            ("Constrained\nStrict Prosody ↑", 97.5, 100.0),
            ("Rerank (N=5)\nStrict Prosody ↑", 100.0, 100.0),
        ]
    else:
        groups = [
            ("Baseline 直出\n严口径合律 ↑", 55.0, 75.0),
            ("Baseline 直出\n严口径出韵 ↓", 27.5, 5.0),
            ("约束解码\n严口径合律 ↑", 97.5, 100.0),
            ("多维重排序 (N=5)\n严口径合律 ↑", 100.0, 100.0),
        ]

    n = len(groups)
    slot = pw / n
    bar_w = 56
    bar_gap = 16

    for i, (label, v9, v10) in enumerate(groups):
        cx = px0 + slot * (i + 0.5)
        x9 = cx - bar_gap / 2 - bar_w
        x10 = cx + bar_gap / 2

        h9 = (v9 / 100.0) * ph
        h10 = (v10 / 100.0) * ph

        c.rough_rect(x9, py1 - h9, bar_w, h9, stroke=t["neutral_stroke"], fill=t["bg"], sw=1.8, roughness=0.9, r=2, hachure=t["neutral_fill"], hachure_gap=7.5)
        c.rough_rect(x10, py1 - h10, bar_w, h10, stroke=t["accent"], fill=t["accent_soft"], sw=2.0, roughness=0.9, r=2, hachure=t["accent"], hachure_gap=7.5)

        c.text(x9 + bar_w / 2, py1 - h9 - 8, f"{v9:.1f}%", fill=t["muted"], size=12, weight=600, anchor="middle")
        c.text(x10 + bar_w / 2, py1 - h10 - 8, f"{v10:.1f}%", fill=t["accent"], size=12, weight=700, anchor="middle")

        lines = label.split("\n")
        for li, ltxt in enumerate(lines):
            c.text(cx, py1 + 24 + li * 18, ltxt, fill=t["ink"] if li == 0 else t["muted"], size=12, weight=500 if li == 0 else 400, anchor="middle")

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
    c.text(lx, 232, "29.4M character-level Chinese poetry GPT", fill=t["muted"], size=22, weight=400)
    c.text(lx, 268, "RoPE · RMSNorm · SwiGLU · QK-Norm · Pingshui Decode", fill=t["muted"], size=18, weight=400)

    # Divider stroke
    c.rough_line(lx, 320, lx + 480, 320, stroke=t["grid"], sw=1.6, roughness=0.7, double=False)

    # 3 metric columns (flat, pure typography + spacing)
    metrics = [
        ("29.4M", "Parameters"),
        ("320,756", "Training Poems"),
        ("100%", "Strict Prosody"),
    ]
    for i, (num, label) in enumerate(metrics):
        mx = lx + i * 172
        c.text(mx, 396, num, fill=t["accent"] if i == 2 else t["ink"], size=34, weight=700)
        c.text(mx, 428, label, fill=t["muted"], size=15, weight=400)

    # Minimal bottom-left repo path
    c.text(lx, 548, "github.com/saudademjj/pingshui-gpt", fill=t["muted"], size=16, weight=500)

    # Right column: Compact Star-History style rough scaling plot (real v9/v10 numbers)
    px0, py0 = 688, 148
    pw, ph = 496, 336
    px1, py1 = px0 + pw, py0 + ph

    x_min, x_max = 0.0, 50.0
    y_min, y_max = 3.58, 3.84

    def sx(v: float) -> float:
        return px0 + (v - x_min) / (x_max - x_min) * pw

    def sy(v: float) -> float:
        return py1 - (v - y_min) / (y_max - y_min) * ph

    c.text(px0, py0 - 20, "Validation Loss vs. Parameters", fill=t["ink"], size=18, weight=700)

    for yv in (3.60, 3.65, 3.70, 3.75, 3.80):
        yy = sy(yv)
        c.rough_line(px0, yy, px1, yy, stroke=t["grid"], sw=1.1, roughness=0.5, double=False)
        c.text(px0 - 12, yy + 5, f"{yv:.2f}", fill=t["muted"], size=13, anchor="end")

    for xv in (0, 10, 20, 30, 40, 50):
        xx = sx(xv)
        c.rough_line(xx, py1, xx, py1 + 6, stroke=t["axis"], sw=1.5, roughness=0.4, double=False)
        c.text(xx, py1 + 28, f"{xv}M", fill=t["muted"], size=13, anchor="middle")

    c.rough_line(px0, py0, px0, py1, stroke=t["axis"], sw=2.2, roughness=1.0)
    c.rough_line(px0, py1, px1, py1, stroke=t["axis"], sw=2.2, roughness=1.0)

    # v9 curve
    v9_pts = [(sx(5.65), sy(3.7590)), (sx(7.90), sy(3.8003)), (sx(14.30), sy(3.8001))]
    c.rough_polyline(v9_pts, stroke=t["neutral_stroke"], sw=2.6, roughness=1.1, dash="7 5")
    for cx, cy in v9_pts:
        c.rough_circle(cx, cy, 5.5, stroke=t["neutral_stroke"], fill=t["bg"], sw=2.0)
    c.text(sx(14.30) + 12, sy(3.8001) + 4, "v9 · 4.07M chars", fill=t["muted"], size=13, weight=500)

    # v10 curve
    v10_pts = [(sx(18.45), sy(3.7003)), (sx(29.39), sy(3.6699)), (sx(46.06), sy(3.6767))]
    c.rough_polyline(v10_pts, stroke=t["accent"], sw=3.0, roughness=1.1)
    for idx, (cx, cy) in enumerate(v10_pts):
        is_best = idx == 1
        c.rough_circle(cx, cy, 7.0 if is_best else 5.5, stroke=t["accent"], fill=t["accent"] if is_best else t["bg"], sw=2.2)

    hq_x, hq_y = sx(29.39), sy(3.6162)
    c.rough_line(sx(29.39), sy(3.6699) + 8, hq_x, hq_y - 8, stroke=t["accent"], sw=2.0, dash="4 4", double=False)
    c.rough_circle(hq_x, hq_y, 7.0, stroke=t["accent"], fill=t["accent"], sw=2.2)
    c.text(sx(29.39) + 14, sy(3.6699) - 14, "v10_sm · PPL 39.25", fill=t["accent"], size=14, weight=700)
    c.text(hq_x + 14, hq_y + 5, "v10_sm_hq · PPL 37.20", fill=t["accent"], size=14, weight=700)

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
