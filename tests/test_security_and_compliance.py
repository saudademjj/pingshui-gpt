"""Regression tests for license/compliance hygiene and web/checkpoint security hardening."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import _support  # noqa: F401
from db import PoemDB, now_iso
from prepare_data_v10 import _to_simplified

ROOT = Path(__file__).resolve().parent.parent


class _CustomUnsafePayload:
    """Module-level class used to verify torch.load(weights_only=True) rejects arbitrary pickled objects."""

    def __init__(self, value: int = 1) -> None:
        self.value = value


class TestComplianceHygiene(unittest.TestCase):
    def test_no_gpl_zhconv_in_requirements_or_ci(self):
        for rel in (
            "requirements.txt",
            ".github/workflows/ci.yml",
            "scripts/bootstrap_mi300x_rocm.sh",
            "src/prepare_data_v10.py",
            "src/build_title_map.py",
            "legacy/prepare_data.py",
            "legacy/prepare_data_v6.py",
        ):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("zhconv", text, f"Found GPLv2+ dependency zhconv in {rel}")

    def test_third_party_notices_complete(self):
        lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", lic)
        notices = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        self.assertIn("charlesix59/chinese_word_rhyme", notices)
        self.assertIn("Copyright (c) 2023 Charles 闵", notices)
        self.assertIn("KellerJordan/Muon", notices)
        self.assertIn("Copyright (c) 2024 Keller Jordan", notices)
        self.assertIn("chinese-poetry/chinese-poetry", notices)
        self.assertIn("Improved using Qwen", notices)
        self.assertIn("OpenCC", notices)
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("LICENSE", dockerfile)
        self.assertIn("THIRD_PARTY_NOTICES.md", dockerfile)

    def test_no_exposed_server_ips_or_modern_poem_in_legacy(self):
        ipv4_re = re.compile(r"\b(?!127\.0\.0\.1\b|0\.0\.0\.0\b)\d{1,3}(?:\.\d{1,3}){3}\b")
        for doc_path in sorted((ROOT / "docs").glob("*.md")):
            text = doc_path.read_text(encoding="utf-8")
            self.assertIsNone(ipv4_re.search(text), f"Non-loopback IPv4 found in {doc_path.name}")
            self.assertNotIn("sslip.io", text, f"Dynamic IP domain found in {doc_path.name}")
        legacy_lines = (ROOT / "legacy/prepare_data.py").read_text(encoding="utf-8").splitlines()
        disallowed_sha256 = "e203d3b70a548791ab55c941086aa0c6d9653201317bbd0b2e95f6adbd8823ae"
        for line in legacy_lines:
            cleaned = line.strip().strip('",')
            self.assertNotEqual(
                hashlib.sha256(cleaned.encode("utf-8")).hexdigest(),
                disallowed_sha256,
            )

    def test_to_simplified_uses_opencc_or_falls_back_gracefully(self):
        out = _to_simplified("明月幾時有")
        try:
            import opencc  # noqa: F401
            self.assertEqual(out, "明月几时有")
        except ImportError:
            self.assertEqual(out, "明月幾時有")


class TestDBOwnershipEnforcement(unittest.TestCase):
    def _make_db(self, td: str) -> tuple[PoemDB, int]:
        db = PoemDB(os.path.join(td, "poems.db"))
        pid = db.insert_poem({
            "created_at": now_iso(),
            "client_id": "owner_1",
            "prompt": "孤舟",
            "format": "5jj",
            "format_ok": 1,
            "strategy": "topk",
            "text": "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。",
            "pretty": "白日依山尽，黄河入海流。\n欲穷千里目，更上一层楼。",
            "tokens": 20,
            "elapsed_ms": 12.3,
            "device": "cpu",
            "version": "v12",
            "favorite": 0,
        })
        return db, pid

    def test_favorite_and_delete_require_matching_nonempty_client_id(self):
        with tempfile.TemporaryDirectory() as td:
            db, pid = self._make_db(td)
            try:
                # Missing, blank, or foreign client_id must be rejected
                for bad_cid in (None, "", "   ", "other_user"):
                    self.assertFalse(db.set_favorite(pid, True, client_id=bad_cid))
                    self.assertFalse(db.delete_poem(pid, client_id=bad_cid))
                row = db.get_poem(pid)
                self.assertIsNotNone(row)
                self.assertEqual(row["favorite"], 0)

                # Matching owner succeeds
                self.assertTrue(db.set_favorite(pid, True, client_id="owner_1"))
                self.assertEqual(db.get_poem(pid)["favorite"], 1)
                self.assertTrue(db.delete_poem(pid, client_id="owner_1"))
                self.assertIsNone(db.get_poem(pid))
            finally:
                db.close()


try:
    import torch
    from fastapi import HTTPException
    import checkpoint as ckpt_mod
    import server as srv_mod
    _HAS_STACK = True
except ImportError:
    _HAS_STACK = False


@unittest.skipUnless(_HAS_STACK, "torch/fastapi not installed")
class TestServerAndCheckpointSecurity(unittest.TestCase):
    def test_client_ip_ignores_xff_unless_trust_proxy_enabled(self):
        req = SimpleNamespace(
            headers={"x-forwarded-for": "1.2.3.4, 5.6.7.8"},
            client=SimpleNamespace(host="127.0.0.1"),
        )
        old = os.environ.pop("TRUST_PROXY", None)
        try:
            self.assertEqual(srv_mod._client_ip(req), "127.0.0.1")
            os.environ["TRUST_PROXY"] = "1"
            self.assertEqual(srv_mod._client_ip(req), "1.2.3.4")
        finally:
            if old is None:
                os.environ.pop("TRUST_PROXY", None)
            else:
                os.environ["TRUST_PROXY"] = old

    def test_cors_origins_empty_by_default_and_configurable(self):
        old = os.environ.pop("CORS_ALLOW_ORIGINS", None)
        try:
            self.assertEqual(srv_mod._cors_origins(), [])
            os.environ["CORS_ALLOW_ORIGINS"] = "https://a.example.com, https://b.example.com"
            self.assertEqual(
                srv_mod._cors_origins(),
                ["https://a.example.com", "https://b.example.com"],
            )
        finally:
            if old is None:
                os.environ.pop("CORS_ALLOW_ORIGINS", None)
            else:
                os.environ["CORS_ALLOW_ORIGINS"] = old

    def test_api_history_mutations_reject_missing_client_id(self):
        with self.assertRaises(HTTPException) as ctx1:
            srv_mod.favorite_poem(1, srv_mod.FavoriteRequest(favorite=True, client_id=None))
        self.assertEqual(ctx1.exception.status_code, 400)
        with self.assertRaises(HTTPException) as ctx2:
            srv_mod.delete_poem(1, client_id="   ")
        self.assertEqual(ctx2.exception.status_code, 400)

    def test_legacy_pt_uses_weights_only_and_blocks_unsafe_pickle_by_default(self):
        with tempfile.TemporaryDirectory() as td:
            safe_pt = Path(td) / "safe.pt"
            torch.save({"model_state": {"w": torch.zeros(2)}, "model_config": {"vocab_size": 10}}, safe_pt)
            loaded = ckpt_mod.load_checkpoint(safe_pt, device="cpu")
            self.assertEqual(loaded["model_config"]["vocab_size"], 10)

            unsafe_pt = Path(td) / "unsafe.pt"
            torch.save({"payload": _CustomUnsafePayload(42)}, unsafe_pt)
            old = os.environ.pop("PINGSHUI_ALLOW_UNSAFE_PICKLE", None)
            try:
                with self.assertRaises(RuntimeError):
                    ckpt_mod.load_checkpoint(unsafe_pt, device="cpu")
                loaded_opt_in = ckpt_mod.load_checkpoint(
                    unsafe_pt, device="cpu", allow_unsafe_pickle=True
                )
                self.assertEqual(loaded_opt_in["payload"].value, 42)
            finally:
                if old is None:
                    os.environ.pop("PINGSHUI_ALLOW_UNSAFE_PICKLE", None)
                else:
                    os.environ["PINGSHUI_ALLOW_UNSAFE_PICKLE"] = old


if __name__ == "__main__":
    unittest.main()
