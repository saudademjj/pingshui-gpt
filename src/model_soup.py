#!/usr/bin/env python3
"""Pareto Model Soup / Weight Interpolation utility for Pingshui-GPT v20-Apex.

Blends multiple same-architecture SafeTensors checkpoints (e.g. GKD + DPO + GSPO rounds)
using arbitrary normalized weights to achieve the exact Pareto optimum between Holdout PPL,
Unconstrained Regulated Shi Strict %, and Unconstrained 16-Cipai Song Ci Exact %.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from checkpoint import load_checkpoint, save_safetensors


def main() -> None:
    ap = argparse.ArgumentParser(description="Weighted Model Soup for same-architecture SafeTensors checkpoints")
    ap.add_argument("--ckpt", action="append", required=True, help="weight=path.safetensors (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="v20_apex_soup")
    args = ap.parse_args()

    items: list[tuple[float, str]] = []
    for spec in args.ckpt:
        w_s, p = spec.split("=", 1)
        items.append((float(w_s), p))
    w_sum = sum(w for w, _ in items)
    assert w_sum > 0, "Sum of weights must be positive"
    items = [(w / w_sum, p) for w, p in items]

    base_ck = load_checkpoint(items[0][1], device="cpu")
    base_cfg = base_ck["model_config"]
    keys = list(base_ck["model_state"].keys())
    acc = {k: (base_ck["model_state"][k].float() * items[0][0] if base_ck["model_state"][k].is_floating_point() else base_ck["model_state"][k].clone()) for k in keys}

    for w, p in items[1:]:
        ck = load_checkpoint(p, device="cpu")
        assert set(ck["model_state"].keys()) == set(keys), f"Key mismatch in {p}"
        for k in keys:
            v = ck["model_state"][k]
            if v.is_floating_point():
                acc[k].add_(v.float(), alpha=w)

    out_state = {k: (acc[k].to(base_ck["model_state"][k].dtype) if base_ck["model_state"][k].is_floating_point() else acc[k]) for k in keys}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_safetensors(
        out_state,
        args.out,
        metadata={
            "model_config": json.dumps(base_cfg, ensure_ascii=False, separators=(",", ":")),
            "variant": Path(args.out).stem,
            "soup_sources": json.dumps([{"w": round(w, 4), "path": p} for w, p in items], ensure_ascii=False),
            "stage": args.stage,
        },
    )
    print(f"[soup] blended {len(items)} checkpoints -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
