"""Unit tests for v11/v12 CLI path resolution, server version detection, and download manifest."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import _support  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import download_weights


class TestDownloadManifest(unittest.TestCase):
    def test_v11_and_v12_champions_registered_with_sha256(self):
        for key in (
            "v20_ultra_gspo_r1",
            "v20_apex_ultra_crown",
            "v20_apex_frontier",
            "v16_mhc_dapo",
            "v11_sm_grpo",
            "v12_modern_grpo",
            "v10_sm_hq",
            "v10_sm_dpo",
            "v9",
        ):
            self.assertIn(key, download_weights.MODELS)
            meta = download_weights.MODELS[key]
            self.assertTrue(meta["filename"].endswith(".safetensors"))
            self.assertEqual(len(meta["sha256"]), 64)
            self.assertIn("release_tag", meta)


try:
    import torch  # noqa: F401
    from config import ModelConfig
    import generate as gen_mod
    import server as srv_mod
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "PyTorch not installed")
class TestVersionAndPathResolution(unittest.TestCase):
    def test_detect_version_v12_gqa_even_with_v11_variant_metadata(self):
        mcfg = ModelConfig(vocab_size=11137, block_size=384, n_layer=18, n_head=16, n_kv_head=4, n_embd=704, use_swiglu=True)
        self.assertEqual(srv_mod._detect_version({"variant": "v11_sm_grpo"}, mcfg, True), "v12")
        self.assertEqual(srv_mod._detect_version({"variant": "v12_modern_grpo"}, mcfg, True), "v12")

    def test_detect_version_v11_and_v10(self):
        mcfg11 = ModelConfig(vocab_size=11137, block_size=256, n_layer=10, n_head=8, n_kv_head=0, n_embd=448, use_swiglu=True)
        self.assertEqual(srv_mod._detect_version({"variant": "v11_sm_grpo"}, mcfg11, True), "v11")
        self.assertEqual(srv_mod._detect_version({"variant": "v10_sm_hq"}, mcfg11, True), "v10")

    def test_detect_version_v20_apex_ultra_and_v16_mhc(self):
        mcfg20 = ModelConfig(
            vocab_size=11137, block_size=384, n_layer=16, n_head=10, n_kv_head=2, n_embd=640,
            use_diff_attn=True, use_gated_attn=True, use_moe=True, use_mhc=True, use_engram=True,
        )
        self.assertEqual(srv_mod._detect_version({"variant": "v20_ultra_gspo_r1"}, mcfg20, True), "v20")
        self.assertEqual(srv_mod._detect_version({}, mcfg20, True), "v20")
        mcfg16 = ModelConfig(
            vocab_size=11137, block_size=384, n_layer=18, n_head=12, n_kv_head=4, n_embd=768,
            use_diff_attn=True, use_gated_attn=True, use_mhc=True, use_engram=True,
        )
        self.assertEqual(srv_mod._detect_version({}, mcfg16, True), "v16")

    def test_generate_resolve_tokenizer_for_v11_and_v12(self):
        cwd = os.getcwd()
        try:
            os.chdir(ROOT)
            _, tok20 = gen_mod._resolve_default_paths("checkpoints/v20_ultra/v20_ultra_gspo_r1.safetensors", None, "checkpoints/mini_gpt_v5.pt")
            _, tok12 = gen_mod._resolve_default_paths("checkpoints/v12/v12_modern_100m_grpo.safetensors", None, "checkpoints/mini_gpt_v5.pt")
            _, tok11 = gen_mod._resolve_default_paths("checkpoints/v11/v11_sm_grpo.safetensors", None, "checkpoints/mini_gpt_v5.pt")
            _, tok9 = gen_mod._resolve_default_paths("checkpoints/mini_gpt_v9.safetensors", None, "checkpoints/mini_gpt_v5.pt")
            self.assertTrue(tok20.endswith("tokenizer_v10.json"))
            self.assertTrue(tok12.endswith("tokenizer_v10.json"))
            self.assertTrue(tok11.endswith("tokenizer_v10.json"))
            self.assertTrue(tok9.endswith("tokenizer_v9.json"))
        finally:
            os.chdir(cwd)

    def test_server_default_ckpt_prefers_available_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            cwd = os.getcwd()
            try:
                os.chdir(td)
                Path("checkpoints").mkdir()
                Path("checkpoints/tokenizer_v10.json").write_text("{}", encoding="utf-8")
                Path("checkpoints/v11_sm_grpo.safetensors").write_bytes(b"")
                c, t = srv_mod._default_ckpt_and_tok()
                self.assertEqual(c, "checkpoints/v11_sm_grpo.safetensors")
                self.assertEqual(t, "checkpoints/tokenizer_v10.json")
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
