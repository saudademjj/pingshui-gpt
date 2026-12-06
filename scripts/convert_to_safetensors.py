#!/usr/bin/env python3
"""Convert legacy PyTorch `.pt` zip checkpoints to standard `.safetensors` without requiring PyTorch.

Reads the ZIP archive entries (`*/data.pkl` + `*/data/<id>`) using a strict allowlisted
Unpickler, deduplicates tied weights (`head.weight == tok_emb.weight`), and writes a
Hugging Face-compatible `.safetensors` file with JSON metadata.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import pickle
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STORAGE_TO_DTYPE = {
    "FloatStorage": ("F32", 4),
    "HalfStorage": ("F16", 2),
    "BFloat16Storage": ("BF16", 2),
    "DoubleStorage": ("F64", 8),
    "LongStorage": ("I64", 8),
    "IntStorage": ("I32", 4),
    "ShortStorage": ("I16", 2),
    "CharStorage": ("I8", 1),
    "ByteStorage": ("U8", 1),
    "BoolStorage": ("BOOL", 1),
}


@dataclass
class _StorageRef:
    dtype: str
    itemsize: int
    key: str
    numel: int


@dataclass
class _TensorRef:
    storage: _StorageRef
    storage_offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
    return _TensorRef(storage=storage, storage_offset=storage_offset, size=tuple(size), stride=tuple(stride))


def _rebuild_tensor(storage, storage_offset, size, stride):
    return _TensorRef(storage=storage, storage_offset=storage_offset, size=tuple(size), stride=tuple(stride))


class _SafeTorchUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_tensor":
            return _rebuild_tensor
        if module == "torch" and name in STORAGE_TO_DTYPE:
            return name
        if module == "builtins" and name in ("set", "frozenset", "slice", "range"):
            return getattr(__builtins__, name) if isinstance(__builtins__, object) else __builtins__[name]
        raise pickle.UnpicklingError(f"Disallowed global: {module}.{name}")

    def persistent_load(self, pid: Any):
        # Standard PyTorch zip persistent_id: ('storage', storage_type, key, location, numel)
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            storage_name = pid[1] if isinstance(pid[1], str) else getattr(pid[1], "__name__", str(pid[1]))
            dt, itemsize = STORAGE_TO_DTYPE[storage_name]
            return _StorageRef(dtype=dt, itemsize=itemsize, key=str(pid[2]), numel=int(pid[4]))
        raise pickle.UnpicklingError(f"Unsupported persistent id: {pid!r}")


def _is_contiguous(size: tuple[int, ...], stride: tuple[int, ...]) -> bool:
    if not size:
        return True
    expected = 1
    for dim, st in zip(reversed(size), reversed(stride)):
        if dim > 1 and st != expected:
            return False
        expected *= dim
    return True


def convert_pt_to_safetensors(pt_path: Path, out_path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(pt_path, "r") as zf:
        pkl_names = [n for n in zf.namelist() if n.endswith("/data.pkl")]
        if not pkl_names:
            raise ValueError(f"No data.pkl found inside {pt_path}")
        pkl_name = pkl_names[0]
        prefix = pkl_name[: -len("data.pkl")]

        with zf.open(pkl_name) as f:
            ckpt = _SafeTorchUnpickler(io.BytesIO(f.read())).load()

        state = ckpt["model_state"]
        seen_keys: dict[tuple[str, int, tuple[int, ...], str], str] = {}
        tied: dict[str, str] = {}
        header: dict[str, Any] = {}
        chunks: list[bytes] = []
        offset = 0

        for name in sorted(state.keys()):
            tref: _TensorRef = state[name]
            if not isinstance(tref, _TensorRef):
                raise TypeError(f"Unexpected entry {name}: {type(tref)}")
            if not _is_contiguous(tref.size, tref.stride):
                raise ValueError(f"Non-contiguous tensor {name}: size={tref.size}, stride={tref.stride}")

            st = tref.storage
            dedup_id = (st.key, tref.storage_offset, tref.size, st.dtype)
            if dedup_id in seen_keys:
                tied[name] = seen_keys[dedup_id]
                continue
            seen_keys[dedup_id] = name

            numel = 1
            for d in tref.size:
                numel *= d
            byte_start = tref.storage_offset * st.itemsize
            byte_len = numel * st.itemsize

            raw_storage = zf.read(f"{prefix}data/{st.key}")
            slice_bytes = raw_storage[byte_start : byte_start + byte_len]
            if len(slice_bytes) != byte_len:
                raise ValueError(f"Truncated storage for {name}: expected {byte_len}, got {len(slice_bytes)}")

            header[name] = {
                "dtype": st.dtype,
                "shape": list(tref.size),
                "data_offsets": [offset, offset + byte_len],
            }
            chunks.append(slice_bytes)
            offset += byte_len

    meta: dict[str, str] = {
        "format": "pt",
        "model_config": json.dumps(ckpt["model_config"], ensure_ascii=False, separators=(",", ":")),
    }
    if ckpt.get("variant") is not None:
        meta["variant"] = str(ckpt["variant"])
    if ckpt.get("step") is not None:
        meta["step"] = str(ckpt["step"])
    if ckpt.get("val_loss") is not None:
        meta["val_loss"] = str(ckpt["val_loss"])
    if tied:
        meta["tied_weights"] = json.dumps(tied, ensure_ascii=False, separators=(",", ":"))
    header["__metadata__"] = meta

    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as out:
        out.write(struct.pack("<Q", len(header_bytes)))
        out.write(header_bytes)
        for ch in chunks:
            out.write(ch)

    return {
        "tensors": len(header) - 1,
        "tied": tied,
        "bytes": 8 + len(header_bytes) + offset,
        "variant": meta.get("variant"),
        "step": meta.get("step"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert .pt checkpoint to .safetensors")
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    args = ap.parse_args()
    info = convert_pt_to_safetensors(args.src, args.dst)
    print(f"[ok] {args.src.name} -> {args.dst.name}: {info['tensors']} tensors, tied={info['tied']}, {info['bytes']/1e6:.2f} MB")


if __name__ == "__main__":
    main()
