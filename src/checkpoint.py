"""Safe, dependency-free SafeTensors checkpoint loader (with legacy .pt fallback).

Reads standard Hugging Face `.safetensors` files directly via `struct` + `json` +
`torch.frombuffer` without `pickle`, eliminating arbitrary code execution risks.
Metadata (`model_config`, `step`, `val_loss`, `variant`) is stored as JSON strings
under `__metadata__`.
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

import torch

_DTYPE_TO_TORCH = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}

_TORCH_TO_DTYPE = {v: k for k, v in _DTYPE_TO_TORCH.items()}


def load_safetensors(path: str | Path, device: str = "cpu") -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load tensors and string metadata from a `.safetensors` file without pickle."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file (too short): {p}")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header_end = 8 + header_len
    if header_end > len(raw):
        raise ValueError(f"Corrupt safetensors header length in {p}")
    header = json.loads(raw[8:header_end].decode("utf-8"))
    metadata = header.pop("__metadata__", {}) or {}
    buf = memoryview(raw)[header_end:]

    tensors: dict[str, torch.Tensor] = {}
    for name, info in header.items():
        dtype = _DTYPE_TO_TORCH[info["dtype"]]
        start, end = info["data_offsets"]
        shape = tuple(info["shape"])
        if end == start:
            t = torch.empty(shape, dtype=dtype)
        else:
            # Copy into owned contiguous tensor to release full-file buffer
            t = torch.frombuffer(bytearray(buf[start:end]), dtype=dtype).reshape(shape)
        tensors[name] = t.to(device)
    return tensors, metadata


def save_safetensors(
    state_dict: dict[str, torch.Tensor],
    path: str | Path,
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a PyTorch state_dict into standard `.safetensors` format.

    Detects shared storage (e.g. weight tying `head.weight == tok_emb.weight`)
    and omits duplicate tied views while recording `tied_weights` in `__metadata__`,
    matching Hugging Face SafeTensors rules.
    """
    seen_ptrs: dict[tuple[int, tuple[int, ...], torch.dtype], str] = {}
    tied: dict[str, str] = {}
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0

    for name in sorted(state_dict.keys()):
        tensor = state_dict[name].detach().cpu().contiguous()
        key = (state_dict[name].data_ptr(), tuple(tensor.shape), tensor.dtype)
        if key in seen_ptrs:
            tied[name] = seen_ptrs[key]
            continue
        seen_ptrs[key] = name
        dt = _TORCH_TO_DTYPE[tensor.dtype]
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        end = offset + len(raw)
        header[name] = {"dtype": dt, "shape": list(tensor.shape), "data_offsets": [offset, end]}
        chunks.append(raw)
        offset = end

    meta = dict(metadata or {})
    if tied:
        meta["tied_weights"] = json.dumps(tied, ensure_ascii=False)
    if meta:
        header["__metadata__"] = {str(k): str(v) for k, v in meta.items()}

    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for ch in chunks:
            f.write(ch)


def load_checkpoint(
    path: str | Path,
    device: str = "cpu",
    *,
    allow_unsafe_pickle: bool | None = None,
) -> dict[str, Any]:
    """Load a Pingshui-GPT checkpoint (`.safetensors` preferred; `.pt` uses `weights_only=True` by default)."""
    p = Path(path)
    if p.suffix == ".safetensors":
        state, meta = load_safetensors(p, device=device)
        # Restore any tied weights (e.g. head.weight = tok_emb.weight)
        tied_raw = meta.get("tied_weights")
        if tied_raw:
            for alias, target in json.loads(tied_raw).items():
                if target in state and alias not in state:
                    state[alias] = state[target]
        if "head.weight" not in state and "tok_emb.weight" in state:
            state["head.weight"] = state["tok_emb.weight"]

        ckpt: dict[str, Any] = {
            "model_state": state,
            "model_config": json.loads(meta["model_config"]),
        }
        if "step" in meta and meta["step"] not in ("", "None"):
            ckpt["step"] = int(meta["step"])
        if "val_loss" in meta and meta["val_loss"] not in ("", "None"):
            ckpt["val_loss"] = float(meta["val_loss"])
        if "variant" in meta and meta["variant"]:
            ckpt["variant"] = meta["variant"]
        return ckpt

    # Legacy PyTorch checkpoint fallback: prefer safe weights_only=True first.
    if allow_unsafe_pickle is None:
        allow_unsafe_pickle = os.environ.get("PINGSHUI_ALLOW_UNSAFE_PICKLE", "").strip().lower() in (
            "1", "true", "yes",
        )
    try:
        return torch.load(str(p), map_location=device, weights_only=True)
    except Exception as exc:
        if not allow_unsafe_pickle:
            raise RuntimeError(
                f"Refusing unsafe pickle deserialization for legacy checkpoint {p}. "
                "Convert it to `.safetensors` via `scripts/convert_to_safetensors.py` "
                "or set PINGSHUI_ALLOW_UNSAFE_PICKLE=1 if you fully trust this file."
            ) from exc
        return torch.load(str(p), map_location=device, weights_only=False)
