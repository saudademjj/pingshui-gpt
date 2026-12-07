"""Tests for SafeTensors checkpoint serialization and pickle-free loading."""
from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

import _support  # noqa: F401
from checkpoint import load_checkpoint, save_safetensors
from config import ModelConfig
from model import MiniGPT


class TestSafeTensorsRoundTrip(unittest.TestCase):
    def test_save_and_load_preserves_weights_and_tying(self):
        cfg = ModelConfig(
            vocab_size=64,
            block_size=32,
            n_layer=2,
            n_head=2,
            n_embd=32,
            use_swiglu=True,
            use_qk_norm=True,
            use_prosody_head=True,
        )
        model = MiniGPT(cfg).eval()
        idx = torch.randint(0, 64, (2, 12))
        with torch.no_grad():
            expected_logits, _ = model(idx)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tiny.safetensors"
            save_safetensors(
                model.state_dict(),
                path,
                metadata={
                    "model_config": json.dumps(asdict(cfg)),
                    "variant": "v10_sm",
                    "step": "100",
                    "val_loss": "3.6162",
                },
            )
            ckpt = load_checkpoint(path, device="cpu")
            self.assertEqual(ckpt["variant"], "v10_sm")
            self.assertEqual(ckpt["step"], 100)
            self.assertAlmostEqual(ckpt["val_loss"], 3.6162, places=4)

            restored = MiniGPT(ModelConfig(**ckpt["model_config"])).eval()
            restored.load_state_dict(ckpt["model_state"])
            with torch.no_grad():
                actual_logits, _ = restored(idx)
            self.assertTrue(torch.allclose(expected_logits, actual_logits, atol=1e-6))

    def test_gqa_v12_safetensors_round_trip(self):
        cfg = ModelConfig(
            vocab_size=64,
            block_size=32,
            n_layer=2,
            n_head=8,
            n_kv_head=2,
            n_embd=64,
            dropout=0.0,
            use_swiglu=True,
            use_qk_norm=True,
        )
        model = MiniGPT(cfg).eval()
        idx = torch.randint(0, 64, (2, 10))
        with torch.no_grad():
            expected_logits, _ = model(idx)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v12_gqa.safetensors"
            save_safetensors(
                model.state_dict(),
                path,
                metadata={
                    "model_config": json.dumps(asdict(cfg)),
                    "variant": "v12_modern_grpo",
                    "step": "300",
                },
            )
            ckpt = load_checkpoint(path, device="cpu")
            self.assertEqual(ckpt["model_config"]["n_kv_head"], 2)
            restored = MiniGPT(ModelConfig(**ckpt["model_config"])).eval()
            restored.load_state_dict(ckpt["model_state"])
            with torch.no_grad():
                actual_logits, _ = restored(idx)
            self.assertTrue(torch.allclose(expected_logits, actual_logits, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
