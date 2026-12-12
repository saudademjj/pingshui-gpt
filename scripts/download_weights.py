#!/usr/bin/env python3
"""Download pre-trained Pingshui-GPT checkpoints from GitHub Releases or Hugging Face Hub.

Usage:
    python scripts/download_weights.py                              # Default: v11_sm_grpo.safetensors (29.4M, 115 MB)
    python scripts/download_weights.py --model v20_ultra_gspo_r1    # Grand Crown 185.1M (~102M active, 715 MB, 90.0% Shi / 71.9% Ci)
    python scripts/download_weights.py --model v20_apex_frontier    # Compact Low-PPL Dense 132.5M (274 MB bf16, PPL 33.44)
    python scripts/download_weights.py --model v12_modern_grpo      # 103.2M GQA+Muon+GRPO (404 MB)
    python scripts/download_weights.py --source hf                  # Download from Hugging Face Hub
    python scripts/download_weights.py --all                        # Download all checkpoints
    python scripts/download_weights.py --mirror https://gh-proxy.com/  # Optional proxy prefix
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

REPO = "saudademjj/pingshui-gpt"
RELEASE_TAG = "v20.0"
GITHUB_RELEASE_BASE = f"https://github.com/{REPO}/releases/download"
HF_REPO = "lixdj/pingshui-gpt"

MODELS: dict[str, dict[str, str]] = {
    "v20_ultra_gspo_r1": {
        "filename": "v20_ultra_gspo_r1.safetensors",
        "sha256": "4f5288a982b699def97e3e64065bda1ed88ba6e2141ed9a3c7a5cf04e0665676",
        "release_tag": "v20.0",
        "desc": "v20-Apex-Ultra Grand Crown FP32 (185.1M / ~102M active, 715 MB, Diff-GQA+DS3-MoE+4-mHC+Engram, 90.0% Shi / 1.5% OOR / 71.88% Ci)",
    },
    "v20_apex_ultra_crown": {
        "filename": "v20_apex_ultra_crown.safetensors",
        "sha256": "db5f2f619565ef52e1df5c0a015f3cec9e0e1b6fde1af64883f8b549da4c53c8",
        "release_tag": "v20.0",
        "desc": "v20-Apex-Ultra Balanced DPO Crown FP32 (185.1M / ~102M active, 715 MB, 89.5% Shi / 70.31% Ci / Decode-v3 0.9995)",
    },
    "v20_apex_frontier": {
        "filename": "v20_apex_frontier.safetensors",
        "sha256": "cb9938f351061a0bbceda43065bfd0941efa728837ff81824beb8229d68e7f0f",
        "release_tag": "v20.0",
        "desc": "v20-Apex Compact Dense Pareto Soup BF16 (132.5M, 274 MB, Holdout PPL 33.44, 67.19% Ci)",
    },
    "v16_mhc_dapo": {
        "filename": "v16_mhc_engram_140m_dapo.safetensors",
        "sha256": "a735f9ae80753efe695f195aa3c3f35a302927dfeec7fd09330f7b2d352e0fce",
        "release_tag": "v20.0",
        "desc": "v16 Dense 4-Stream mHC+Engram Landmark FP32 (150.8M, 585 MB, PPL 34.94, 88.0% Shi / 70.31% Ci)",
    },
    "v11_sm_grpo": {
        "filename": "v11_sm_grpo.safetensors",
        "sha256": "d2239cb4a75ac26c092a91bd2c430be60014b660186b71a093672f1d96333b0c",
        "release_tag": "v12.0",
        "desc": "v11 prosody champion SafeTensors (29.4M, 115 MB, DPO+GRPO, 93.5% unconstrained strict prosody)",
    },
    "v12_modern_grpo": {
        "filename": "v12_modern_100m_grpo.safetensors",
        "sha256": "f601e7026227ae06023677421baf9f12cf32771b1b438cae581c69c1bf5113bc",
        "release_tag": "v12.0",
        "desc": "v12-Modern flagship SafeTensors (103.2M, 404 MB, GQA+Muon+WSD+GRPO, PPL 35.75, 26.6% exact Song Ci)",
    },
    "v10_sm_hq": {
        "filename": "v10_sm_hq.safetensors",
        "sha256": "67af82d5ba3e3b58ef3e875327d0832c080fabc97e6993f03d26a6956657d9ec",
        "release_tag": "v10.0",
        "desc": "v10 SafeTensors baseline (29.4M, 115 MB, SwiGLU+QK-Norm, HQ-finetuned)",
    },
    "v10_sm_dpo": {
        "filename": "v10_sm_dpo.safetensors",
        "sha256": "3b2dab6aac07b63351c2b9e0fe72b69fcced2168a3a1b8a4f52a6b1b850480a4",
        "release_tag": "v10.0",
        "desc": "v10 DPO-aligned SafeTensors variant (29.4M)",
    },
    "v9": {
        "filename": "mini_gpt_v9.safetensors",
        "sha256": "31deb08fb749fa56ceac216b348ce33139c2e54b3768a53fe15a34a5821e1ad9",
        "release_tag": "v10.0",
        "desc": "v9 lightweight SafeTensors baseline (5.65M, 23 MB)",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(
    key: str,
    out_dir: Path,
    source: str = "github",
    mirror: str = "",
    force: bool = False,
) -> None:
    meta = MODELS[key]
    filename = meta["filename"]
    expected = meta["sha256"]
    dst = out_dir / filename
    out_dir.mkdir(parents=True, exist_ok=True)

    if dst.exists() and not force:
        actual = sha256_file(dst)
        if actual == expected:
            print(f"[skip] {dst} already exists and SHA256 matches.")
            return
        print(f"[warn] {dst} checksum mismatch; re-downloading...")

    if source == "hf":
        hf_endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        url = f"{hf_endpoint}/{HF_REPO}/resolve/main/{filename}"
    else:
        tag = meta.get("release_tag", RELEASE_TAG)
        url = f"{GITHUB_RELEASE_BASE}/{tag}/{filename}"
        if mirror:
            url = mirror.rstrip("/") + "/" + url

    print(f"[download] {key} ({meta['desc']})")
    print(f"           {url}")
    tmp = dst.with_suffix(dst.suffix + ".part")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        done = block_num * block_size
        if total_size > 0:
            pct = min(100.0, done * 100.0 / total_size)
            mb_done = done / (1024 * 1024)
            mb_tot = total_size / (1024 * 1024)
            sys.stdout.write(f"\r           {pct:5.1f}% ({mb_done:.1f}/{mb_tot:.1f} MB)")
        else:
            sys.stdout.write(f"\r           {done / (1024 * 1024):.1f} MB")
        sys.stdout.flush()

    try:
        urllib.request.urlretrieve(url, tmp, reporthook=_progress)
        print()
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        raise SystemExit(f"[error] Download failed: {exc}")

    actual = sha256_file(tmp)
    if actual != expected:
        tmp.unlink()
        raise SystemExit(
            f"[error] SHA256 mismatch for {filename}!\n"
            f"  expected: {expected}\n"
            f"  actual:   {actual}"
        )
    tmp.replace(dst)
    print(f"[ok] Saved {dst} (SHA256 verified)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Pingshui-GPT checkpoints.")
    ap.add_argument(
        "--model",
        choices=list(MODELS.keys()),
        default="v11_sm_grpo",
        help="Checkpoint to download (default: v11_sm_grpo)",
    )
    ap.add_argument("--all", action="store_true", help="Download all checkpoints")
    ap.add_argument(
        "--source",
        choices=["github", "hf"],
        default="github",
        help="Download source: github (Releases) or hf (Hugging Face Hub, respects HF_ENDPOINT)",
    )
    ap.add_argument("--out-dir", default="checkpoints", help="Target directory")
    ap.add_argument(
        "--mirror",
        default=os.environ.get("GITHUB_PROXY", ""),
        help="Optional GitHub download mirror prefix (or set GITHUB_PROXY env var)",
    )
    ap.add_argument("--force", action="store_true", help="Re-download even if present")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    keys = list(MODELS.keys()) if args.all else [args.model]
    for k in keys:
        download_one(k, out_dir, source=args.source, mirror=args.mirror, force=args.force)


if __name__ == "__main__":
    main()
