"""MiniGPT 轻量集成 smoke：CPU 上建一个 tiny 模型跑 forward + generate。

目的不是验证训练效果，而是守护"架构改动不破坏前向/采样契约"：
形状正确、loss 有限、generate 尊重 EOS 与 min_new_tokens。几秒内完成。
"""
import unittest

import _support  # noqa: F401

try:
    import torch
    from config import ModelConfig
    from model import MiniGPT
    HAS_TORCH = True
except Exception:  # pragma: no cover
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch 不可用")
class TestModelSmoke(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = ModelConfig(vocab_size=64, block_size=16,
                               n_layer=2, n_head=2, n_embd=32, dropout=0.0)
        self.model = MiniGPT(self.cfg)
        self.model.eval()

    def test_forward_shapes_and_loss(self):
        x = torch.randint(0, self.cfg.vocab_size, (2, 8))
        logits, loss = self.model(x, x, label_smoothing=0.05)
        self.assertEqual(tuple(logits.shape), (2, 8, self.cfg.vocab_size))
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(float(loss.detach()), 0.0)

    def test_forward_without_targets_returns_none_loss(self):
        x = torch.randint(0, self.cfg.vocab_size, (1, 5))
        logits, loss = self.model(x)
        self.assertEqual(tuple(logits.shape), (1, 5, self.cfg.vocab_size))
        self.assertIsNone(loss)

    def test_weight_tying(self):
        # head 与 token embedding 共享权重（同一张量）
        self.assertIs(self.model.head.weight, self.model.tok_emb.weight)

    def test_generate_grows_sequence(self):
        idx = torch.randint(0, self.cfg.vocab_size, (1, 3))
        out = self.model.generate(idx, max_new_tokens=10, temperature=1.0, top_k=5)
        self.assertEqual(out.size(0), 1)
        self.assertEqual(out.size(1), 3 + 10)

    def test_generate_respects_min_new_tokens_before_eos(self):
        # 设一个 eos_id，min_new_tokens 内不允许提前结束
        idx = torch.zeros((1, 2), dtype=torch.long)
        eos = 5
        out = self.model.generate(idx, max_new_tokens=20, temperature=1.0,
                                  top_k=5, eos_id=eos, min_new_tokens=6)
        new_tokens = out[0, 2:].tolist()
        # 前 6 个新 token 不应是 eos
        for t in new_tokens[:6]:
            self.assertNotEqual(t, eos)

    def test_generate_greedy_deterministic(self):
        idx = torch.randint(0, self.cfg.vocab_size, (1, 4))
        a = self.model.generate(idx, max_new_tokens=8, temperature=0.0)
        b = self.model.generate(idx, max_new_tokens=8, temperature=0.0)
        self.assertTrue(torch.equal(a, b))

    def test_num_params_positive(self):
        self.assertGreater(self.model.num_params(), 0)

    def test_gqa_forward_and_kv_cache_equivalence(self):
        gqa_cfg = ModelConfig(
            vocab_size=64, block_size=24, n_layer=2,
            n_head=8, n_kv_head=2, n_embd=64, dropout=0.0,
            use_swiglu=True, use_qk_norm=True,
        )
        m = MiniGPT(gqa_cfg).eval()
        x = torch.randint(0, gqa_cfg.vocab_size, (2, 10))
        with torch.no_grad():
            full_logits, _ = m(x)
            prefix_logits, kvs = m.forward_kv(x[:, :6], past_kvs=None, use_cache=True)
            self.assertEqual(kvs[0][0].shape[1], 2)  # KV cache stores n_kv_head heads
            step_logits = [prefix_logits]
            for pos in range(6, 10):
                lg, kvs = m.forward_kv(x[:, pos:pos + 1], past_kvs=kvs, use_cache=True)
                step_logits.append(lg)
            cached_logits = torch.cat(step_logits, dim=1)
        self.assertTrue(torch.allclose(full_logits, cached_logits, atol=1e-5))
        out = m.generate(x[:1, :4], max_new_tokens=6, temperature=0.0)
        self.assertEqual(tuple(out.shape), (1, 10))


if __name__ == "__main__":
    unittest.main()
