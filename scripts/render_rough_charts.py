#!/usr/bin/env python3
"""Pure-code pixel-crisp rough-sketch SVG generator (Star-History aesthetic).

Design tokens strictly follow minimal-frontend-design:
- 90% neutral (#FFFFFF / #181818 / #6A6A6A / #E8E8E8 in light; #0D1117 / #F0F0F0 / #8B949E / #242A33 in dark)
- 10% single accent (#0066CC light / #3B9EFF dark) matching saudademjj profile badges
- Zero nested cards, zero gradients, zero drop shadows, zero marketing subtitles
- Strict 4px spacing grid with generous whitespace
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
        "accent_soft": "#EBF4FF",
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
        "accent_soft": "#12263F",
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
            step = hachure_gap
            d_max = w + h
            pos = step * 0.6
            while pos < d_max:
                xa = max(0.0, pos - h)
                ya = pos - xa
                xb = min(w, pos)
                yb = pos - xb
                if math.hypot(xb - xa, yb - ya) > 2.0:
                    self.rough_line(
                        x + xa, y + ya, x + xb, y + yb,
                        stroke=hachure, sw=1.25, roughness=0.85, double=False, opacity=0.72,
                    )
                pos += step

        if r <= 2.0:
            self.rough_line(x, y, x + w, y, stroke=stroke, sw=sw, roughness=roughness)
            self.rough_line(x + w, y, x + w, y + h, stroke=stroke, sw=sw, roughness=roughness)
            self.rough_line(x + w, y + h, x, y + h, stroke=stroke, sw=sw, roughness=roughness)
            self.rough_line(x, y + h, x, y, stroke=stroke, sw=sw, roughness=roughness)
        else:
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
        head = 8.0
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
# Chart 1: Minimalist Hand-Drawn Pipeline Architecture (v20-Apex-Ultra)
# =============================================================================
def build_architecture(lang: str, mode: str) -> str:
    t = THEMES[mode]
    W, H = 960, 320
    c = RoughCanvas(W, H, bg=t["bg"], seed=101)

    title = (
        "Pingshui-GPT v20-Apex-Ultra Architecture"
        if lang == "en"
        else "Pingshui-GPT v20-Apex-Ultra 架构"
    )
    c.text(36, 48, title, fill=t["ink"], size=18, weight=700)

    if lang == "en":
        nodes = [
            (
                "1 · Prefix Tokens",
                [
                    "[FMT] 5/7jj · 5/7lv · ci",
                    "[TONE] 4 metrical forms",
                    "[TITLE] · 16 Song Ci",
                    "11,137 chars · ctx 384",
                ],
                False,
            ),
            (
                "2 · v20 Backbone",
                [
                    "185M total · 102M active",
                    "16L Diff-Gated-GQA",
                    "DS3 2+8 MoE · 4-mHC",
                    "Bigram Engram · MTP-2",
                ],
                True,
            ),
            (
                "3 · 6-Stage Align",
                [
                    "5-Teacher On-Policy GKD",
                    "Decode-v3 Balanced DPO",
                    "DAPO + Qwen3 Seq-GSPO",
                    "Pure rule verifiers",
                ],
                False,
            ),
            (
                "4 · Decode v3",
                [
                    "8,079-char Pingshui",
                    "Cilin · Antithesis rank",
                    "2/4/6 tone · 0 sanping",
                    "100% strict · OOD 0.0009",
                ],
                False,
            ),
        ]
        foot = "Same 11,137-char tokenizer also powers v11 (29.4M CPU, 93.5% Shi) and v20-Frontier (132.5M Dense BF16, PPL 33.44)."
    else:
        nodes = [
            (
                "1 · 条件前缀",
                [
                    "[FMT] 五/七绝 · 律诗 · 词",
                    "[TONE] 平仄四谱控制",
                    "[TITLE] 诗题 · 16 词牌",
                    "11,137 字表 · 上下文 384",
                ],
                False,
            ),
            (
                "2 · v20 融合主干",
                [
                    "185M 总参 · 102M 激活",
                    "16 层 Diff-Gated-GQA",
                    "DS3 2+8 MoE · 4 流 mHC",
                    "双哈希 Engram · MTP-2",
                ],
                True,
            ),
            (
                "3 · 六阶段对齐",
                [
                    "5 教师集成 GKD 蒸馏",
                    "Decode-v3 均衡 DPO",
                    "DAPO + Qwen3 序列 GSPO",
                    "纯规则与词林裁判对齐",
                ],
                False,
            ),
            (
                "4 · 约束解码 v3",
                [
                    "8,079 字平水 + 词林正韵",
                    "句内 2/4/6 平仄 · 零三平",
                    "颔颈联对仗 · 多维重排",
                    "100% 合律 · OOD 0.0009",
                ],
                False,
            ),
        ]
        foot = "同词表另提供轻量 CPU 冠军 v11（29.4M，93.5% 合律）与低 PPL 稠密版 v20-Frontier（132.5M BF16，PPL 33.44）。"

    box_w = 204
    box_h = 180
    gap = 24
    start_x = 36
    start_y = 84

    for i, (head, lines, is_accent) in enumerate(nodes):
        bx = start_x + i * (box_w + gap)
        stroke = t["accent"] if is_accent else t["ink"]
        fill = t["accent_soft"] if is_accent else t["surface"]
        c.rough_rect(
            bx, start_y, box_w, box_h,
            stroke=stroke, fill=fill, sw=2.0 if is_accent else 1.6, roughness=1.0, r=12,
        )
        c.text(bx + 16, start_y + 32, head, fill=t["accent"] if is_accent else t["ink"], size=14, weight=700)
        for j, line in enumerate(lines):
            c.text(bx + 16, start_y + 66 + j * 28, line, fill=t["muted"], size=12, weight=400)

        if i < len(nodes) - 1:
            ax1 = bx + box_w + 4
            ax2 = bx + box_w + gap - 5
            ay = start_y + box_h / 2
            c.rough_arrow(ax1, ay, ax2, ay, stroke=t["ink"], sw=1.8)

    c.text(36, H - 18, foot, fill=t["muted"], size=11, weight=400)
    return c.render()


# =============================================================================
# Chart 2: Star-History Style Hand-Drawn Evolution Curve (v10 -> v20-Ultra)
# =============================================================================
EVOLUTION_POINTS = [
    # (short_label, params_label, shi_strict, song_ci_exact)
    ("v10", "29M", 72.0, 3.1),
    ("v11", "29M", 93.5, 18.8),
    ("v12", "103M", 89.5, 26.6),
    ("v13", "124M", 80.0, 60.9),
    ("v14", "133M", 86.0, 64.1),
    ("v15", "167M", 77.5, 65.6),
    ("v16", "151M", 88.0, 70.3),
    ("v20", "185M", 90.0, 71.9),
]


def build_scaling(lang: str, mode: str) -> str:
    t = THEMES[mode]
    W, H = 960, 444
    c = RoughCanvas(W, H, bg=t["bg"], seed=202)

    title = (
        "Frontier Evolution: Regulated Shi & Song Ci (v10 → v20-Ultra)"
        if lang == "en"
        else "前沿演进曲线：近体诗与宋词无约束准确率（v10 → v20-Ultra）"
    )
    c.text(48, 44, title, fill=t["ink"], size=18, weight=700)

    # Legend cleanly on row y=76
    ly = 76
    c.rough_line(48, ly - 4, 76, ly - 4, stroke=t["ink"], sw=2.4)
    c.rough_circle(62, ly - 4, 4.0, stroke=t["ink"], fill=t["bg"], sw=1.8)
    c.text(
        84, ly,
        "Regulated Shi Strict ↑" if lang == "en" else "近体诗严合律 ↑",
        fill=t["ink"], size=12, weight=600,
    )

    lx2 = 276
    c.rough_line(lx2, ly - 4, lx2 + 28, ly - 4, stroke=t["accent"], sw=2.8)
    c.rough_circle(lx2 + 14, ly - 4, 4.5, stroke=t["accent"], fill=t["accent"], sw=1.8)
    c.text(
        lx2 + 36, ly,
        "Song Ci 16-Cipai Exact ↑" if lang == "en" else "宋词 16 词牌精确合谱 ↑",
        fill=t["accent"], size=12, weight=700,
    )

    lx3 = 524
    c.rough_line(lx3, ly - 4, lx3 + 28, ly - 4, stroke=t["neutral_stroke"], sw=1.8, dash="6 4", double=False)
    c.text(
        lx3 + 36, ly,
        "Qwen2.5-32B (32.8B): 56.3% Ci / 52.0% Shi"
        if lang == "en"
        else "Qwen2.5-32B (32.8B)：宋词 56.3% / 近体 52.0%",
        fill=t["muted"], size=12, weight=500,
    )

    px0, py0 = 80, 112
    pw, ph = 824, 244
    px1, py1 = px0 + pw, py0 + ph

    n = len(EVOLUTION_POINTS)

    def sx(idx: int) -> float:
        return px0 + 36 + idx * (pw - 72) / (n - 1)

    def sy(pct: float) -> float:
        return py1 - (pct / 100.0) * ph

    # Horizontal grid + Y ticks
    for pct in (0, 25, 50, 75, 100):
        yy = sy(pct)
        if pct > 0:
            c.rough_line(px0, yy, px1, yy, stroke=t["grid"], sw=1.1, roughness=0.5, double=False)
        c.text(px0 - 12, yy + 4, f"{pct}%", fill=t["muted"], size=12, anchor="end")

    # Qwen2.5-32B dashed reference line (56.25% Song Ci)
    qy = sy(56.25)
    c.rough_line(px0, qy, px1, qy, stroke=t["neutral_stroke"], sw=1.6, roughness=0.6, double=False, dash="6 5")
    c.text(
        px0 + 14, qy - 8,
        "Qwen2.5-32B Song Ci (56.3%)" if lang == "en" else "Qwen2.5-32B 宋词基线 (56.3%)",
        fill=t["muted"], size=11, weight=500,
    )

    # Axes
    c.rough_line(px0, py0, px0, py1, stroke=t["axis"], sw=2.0, roughness=1.0)
    c.rough_line(px0, py1, px1, py1, stroke=t["axis"], sw=2.0, roughness=1.0)

    # X ticks + labels
    for i, (gen, pstr, _, _) in enumerate(EVOLUTION_POINTS):
        xx = sx(i)
        c.rough_line(xx, py1, xx, py1 + 6, stroke=t["axis"], sw=1.4, roughness=0.4, double=False)
        is_last = i == n - 1
        c.text(xx, py1 + 24, gen, fill=t["accent"] if is_last else t["ink"], size=12, weight=700 if is_last else 600, anchor="middle")
        c.text(xx, py1 + 40, pstr, fill=t["muted"], size=11, weight=400, anchor="middle")

    # Series 1: Regulated Shi Strict (neutral dark ink)
    shi_pts = [(sx(i), sy(pt[2])) for i, pt in enumerate(EVOLUTION_POINTS)]
    c.rough_polyline(shi_pts, stroke=t["ink"], sw=2.3, roughness=0.95)
    for i, (cx, cy) in enumerate(shi_pts):
        is_last = i == n - 1
        c.rough_circle(cx, cy, 5.0 if is_last else 4.5, stroke=t["ink"], fill=t["ink"] if is_last else t["bg"], sw=1.9)
        val = EVOLUTION_POINTS[i][2]
        # Place cleanly above every point (except v11 at 93.5% sits comfortably at y=128 -> label y=116)
        label_y = cy - 11
        anchor = "end" if is_last else "middle"
        label_x = cx + 4 if is_last else cx
        c.text(label_x, label_y, f"{val:.1f}%", fill=t["ink"], size=11, weight=700 if is_last else 600, anchor=anchor)

    # Series 2: Song Ci Exact (single accent)
    ci_pts = [(sx(i), sy(pt[3])) for i, pt in enumerate(EVOLUTION_POINTS)]
    c.rough_polyline(ci_pts, stroke=t["accent"], sw=2.8, roughness=0.95)
    for i, (cx, cy) in enumerate(ci_pts):
        is_last = i == n - 1
        c.rough_circle(cx, cy, 6.0 if is_last else 4.8, stroke=t["accent"], fill=t["accent"], sw=2.0)
        val = EVOLUTION_POINTS[i][3]
        if i == 0:
            c.text(cx, cy - 11, f"{val:.1f}%", fill=t["accent"], size=11, weight=700, anchor="middle")
        elif i == 3:
            # Place v13 (60.9%) cleanly below the 56.3% dashed reference line to avoid crossing it
            c.text(cx, qy + 17, f"{val:.1f}%", fill=t["accent"], size=11, weight=700, anchor="middle")
        elif is_last:
            c.text(cx, cy + 19, f"{val:.1f}%", fill=t["accent"], size=12, weight=700, anchor="middle")
            sub = "95.8% on 12 cipai" if lang == "en" else "12 词牌 95.8%"
            c.text(cx + 10, qy + 17, sub, fill=t["accent"], size=11, weight=600, anchor="end")
        else:
            c.text(cx, cy + 19, f"{val:.1f}%", fill=t["accent"], size=11, weight=700, anchor="middle")

    foot = (
        "Unconstrained zero-shot on identical 200 Shi + 64 Song Ci prompts. Song Ci jumped 23x from v10 (3.1%) to v20-Ultra (71.9%; 46/48 = 95.8% on 12 corpus-consistent cipai)."
        if lang == "en"
        else "全部在相同 200 首近体诗 + 64 首宋词上无约束直出评测。宋词精确合谱自 v10（3.1%）跃升 23 倍至 v20-Ultra（71.9%；12 语料一致词牌达 95.8%）。"
    )
    c.text(48, H - 16, foot, fill=t["muted"], size=11, weight=400)
    return c.render()


# =============================================================================
# Chart 3: Star-History Style Hand-Drawn Bar Benchmark (v20 vs v16 vs v12 vs Qwen32B)
# =============================================================================
def build_benchmark(lang: str, mode: str) -> str:
    t = THEMES[mode]
    W, H = 960, 440
    c = RoughCanvas(W, H, bg=t["bg"], seed=303)

    title = (
        "Unconstrained Benchmark: Pingshui-GPT v20 vs. Qwen2.5-32B"
        if lang == "en"
        else "无约束直出评测：Pingshui-GPT v20 vs. Qwen2.5-32B"
    )
    c.text(48, 44, title, fill=t["ink"], size=18, weight=700)

    # Legend cleanly spaced across 960px
    legend_y = 76
    items = [
        ("Qwen2.5-32B (32.8B)", t["neutral_stroke"], t["bg"], "", t["muted"], 500, 48),
        ("v12_grpo (103M)", t["ink"], t["bg"], t["neutral_fill"], t["muted"], 500, 272),
        ("v16_mhc_dapo (151M)", t["accent"], t["accent_soft"], t["accent"], t["accent"], 600, 464),
        ("v20_ultra_gspo_r1 (185M)", t["accent"], t["accent"], "", t["accent"], 700, 692),
    ]
    for label, st, fl, hc, tc, wt, lx in items:
        c.rough_rect(lx, legend_y - 12, 16, 16, stroke=st, fill=fl, sw=1.5, roughness=0.5, r=2, hachure=hc, hachure_gap=5)
        c.text(lx + 24, legend_y + 1, label, fill=tc, size=12, weight=wt)

    px0, py0 = 80, 118
    pw, ph = 832, 232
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
            ("Strict Shi ↑", [52.0, 89.5, 88.0, 90.0]),
            ("Inner-Line Tone ↑", [84.7, 99.0, 98.1, 98.9]),
            ("Out-of-Rhyme ↓", [41.0, 2.0, 4.0, 1.5]),
            ("Song Ci Exact ↑", [56.3, 26.6, 70.3, 71.9]),
        ]
        foot = "Unconstrained zero-shot (200 Shi + 64 Song Ci). On 12 corpus-consistent cipai, v20_ultra reaches 95.8% (46/48); Decode v3 + Rerank hits 100%."
    else:
        groups = [
            ("近体严合律 ↑", [52.0, 89.5, 88.0, 90.0]),
            ("句内平仄 ↑", [84.7, 99.0, 98.1, 98.9]),
            ("严口径出韵 ↓", [41.0, 2.0, 4.0, 1.5]),
            ("宋词精确合谱 ↑", [56.3, 26.6, 70.3, 71.9]),
        ]
        foot = "全部为无约束直出基线（200 首近体 + 64 首宋词）。12 语料一致词牌 v20 达 95.8%（46/48）；叠加 Decode v3 重排全 100%。"

    n = len(groups)
    slot = pw / n
    bar_w = 34
    bar_gap = 10
    total_gw = 4 * bar_w + 3 * bar_gap

    bar_styles = [
        (t["neutral_stroke"], t["bg"], "", t["muted"], 500),
        (t["ink"], t["bg"], t["neutral_fill"], t["muted"], 600),
        (t["accent"], t["accent_soft"], t["accent"], t["accent"], 600),
        (t["accent"], t["accent"], "", t["accent"], 700),
    ]

    for i, (label, vals) in enumerate(groups):
        cx = px0 + slot * (i + 0.5)
        gx0 = cx - total_gw / 2

        for j, val in enumerate(vals):
            bx = gx0 + j * (bar_w + bar_gap)
            bh = max(4.0, (val / 100.0) * ph)
            st, fl, hc, tc, wt = bar_styles[j]
            c.rough_rect(bx, py1 - bh, bar_w, bh, stroke=st, fill=fl, sw=1.7, roughness=0.75, r=2, hachure=hc, hachure_gap=6.5)
            c.text(bx + bar_w / 2, py1 - bh - 8, f"{val:.1f}", fill=tc, size=11, weight=wt, anchor="middle")

        c.text(cx, py1 + 28, label, fill=t["ink"], size=13, weight=600, anchor="middle")

    c.text(48, H - 16, foot, fill=t["muted"], size=11, weight=400)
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

    # Left column: Title, concise specs, 3 headline metrics
    lx = 80
    c.text(lx, 168, "Pingshui-GPT", fill=t["ink"], size=56, weight=700)
    c.text(lx, 224, "From-scratch classical poetry GPTs (29M – 185M)", fill=t["muted"], size=20, weight=400)
    c.text(lx, 260, "Diff-Gated-GQA · DS3 MoE · 4-mHC · Engram · GSPO", fill=t["muted"], size=17, weight=400)

    c.rough_line(lx, 312, lx + 520, 312, stroke=t["grid"], sw=1.6, roughness=0.7, double=False)

    metrics = [
        ("90.0%", "Unconstrained Shi"),
        ("71.9%", "Song Ci (95.8% / 12)"),
        ("0.9995", "Decode v3 R_rule"),
    ]
    for i, (num, label) in enumerate(metrics):
        mx = lx + i * 180
        c.text(mx, 392, num, fill=t["accent"] if i == 0 else t["ink"], size=34, weight=700)
        c.text(mx, 424, label, fill=t["muted"], size=14, weight=400)

    c.text(lx, 552, "github.com/saudademjj/pingshui-gpt  ·  v20.0", fill=t["muted"], size=16, weight=500)

    # Right column: Compact v10 -> v20 dual-curve evolution plot
    px0, py0 = 684, 152
    pw, ph = 508, 324
    px1, py1 = px0 + pw, py0 + ph

    c.text(px0, py0 - 44, "v10 → v20-Ultra Unconstrained Accuracy", fill=t["ink"], size=18, weight=700)
    # Compact legend
    c.rough_line(px0, py0 - 18, px0 + 22, py0 - 18, stroke=t["ink"], sw=2.2)
    c.text(px0 + 30, py0 - 14, "Strict Shi", fill=t["ink"], size=12, weight=600)
    c.rough_line(px0 + 124, py0 - 18, px0 + 146, py0 - 18, stroke=t["accent"], sw=2.6)
    c.text(px0 + 154, py0 - 14, "Song Ci Exact", fill=t["accent"], size=12, weight=700)
    c.rough_line(px0 + 276, py0 - 18, px0 + 298, py0 - 18, stroke=t["neutral_stroke"], sw=1.6, dash="5 4", double=False)
    c.text(px0 + 306, py0 - 14, "Qwen2.5-32B (56.3%)", fill=t["muted"], size=12, weight=500)

    n = len(EVOLUTION_POINTS)

    def sx(idx: int) -> float:
        return px0 + 24 + idx * (pw - 48) / (n - 1)

    def sy(pct: float) -> float:
        return py1 - (pct / 100.0) * ph

    for pct in (0, 25, 50, 75, 100):
        yy = sy(pct)
        if pct > 0:
            c.rough_line(px0, yy, px1, yy, stroke=t["grid"], sw=1.1, roughness=0.5, double=False)
        c.text(px0 - 10, yy + 4, f"{pct}%", fill=t["muted"], size=12, anchor="end")

    # Qwen2.5-32B dashed reference
    qy = sy(56.25)
    c.rough_line(px0, qy, px1, qy, stroke=t["neutral_stroke"], sw=1.6, roughness=0.5, double=False, dash="6 5")

    c.rough_line(px0, py0, px0, py1, stroke=t["axis"], sw=2.2, roughness=1.0)
    c.rough_line(px0, py1, px1, py1, stroke=t["axis"], sw=2.2, roughness=1.0)

    for i, (gen, _, _, _) in enumerate(EVOLUTION_POINTS):
        xx = sx(i)
        c.rough_line(xx, py1, xx, py1 + 6, stroke=t["axis"], sw=1.4, roughness=0.4, double=False)
        is_last = i == n - 1
        c.text(xx, py1 + 26, gen, fill=t["accent"] if is_last else t["muted"], size=12, weight=700 if is_last else 500, anchor="middle")

    shi_pts = [(sx(i), sy(pt[2])) for i, pt in enumerate(EVOLUTION_POINTS)]
    c.rough_polyline(shi_pts, stroke=t["ink"], sw=2.4, roughness=0.9)
    for i, (cx, cy) in enumerate(shi_pts):
        is_last = i == n - 1
        c.rough_circle(cx, cy, 5.5 if is_last else 4.5, stroke=t["ink"], fill=t["ink"] if is_last else t["bg"], sw=1.9)
    c.text(shi_pts[-1][0] + 4, shi_pts[-1][1] - 12, "90.0%", fill=t["ink"], size=13, weight=700, anchor="end")

    ci_pts = [(sx(i), sy(pt[3])) for i, pt in enumerate(EVOLUTION_POINTS)]
    c.rough_polyline(ci_pts, stroke=t["accent"], sw=2.9, roughness=0.9)
    for i, (cx, cy) in enumerate(ci_pts):
        is_last = i == n - 1
        c.rough_circle(cx, cy, 6.5 if is_last else 4.8, stroke=t["accent"], fill=t["accent"], sw=2.0)
    c.text(ci_pts[0][0], ci_pts[0][1] - 12, "3.1%", fill=t["accent"], size=12, weight=700, anchor="middle")
    c.text(ci_pts[-1][0] + 4, ci_pts[-1][1] + 22, "71.9%", fill=t["accent"], size=13, weight=700, anchor="end")
    c.text(ci_pts[-1][0] + 4, qy + 18, "95.8% / 12 cipai", fill=t["accent"], size=11, weight=600, anchor="end")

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
