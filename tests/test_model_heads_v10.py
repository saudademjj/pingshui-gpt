"""v10 主线 A/D：模型可选辅助头（平仄/韵部）+ 连贯判别头测试。

关键：默认关闭时与旧 forward 完全一致（向后兼容）；开启时可计辅助损失/连贯 logits。
"""
import unittest

import torch

import _support  # noqa: F401
from config import ModelConfig
from model import MiniGPT


class TestBackwardCompat(unittest.TestCase):
    def test_default_no_heads(self):
        cfg = ModelConfig(vocab_size=500, n_layer=2, n_head=2, n_embd=32, block_size=16)
        m = MiniGPT(cfg)
        self.assertFalse(m.use_prosody_head)
        self.assertFalse(m.use_coherence_head)
        x = torch.randint(0, 500, (2, 16))
        logits, loss = m(x, x)
        self.assertEqual(logits.shape, (2, 16, 500))
        self.assertIsNotNone(loss)


class TestProsodyHead(unittest.TestCase):
    def setUp(self):
        self.cfg = ModelConfig(vocab_size=500, n_layer=2, n_head=2, n_embd=32,
                               block_size=16, use_prosody_head=True)
        self.m = MiniGPT(self.cfg)

    def test_aux_loss_added(self):
        x = torch.randint(0, 500, (2, 16))
        tone = torch.full((2, 16), -100); tone[:, -1] = 1
        rhyme = torch.full((2, 16), -100); rhyme[:, -1] = 5
        _, loss_no_aux = self.m(x, x)
        _, loss_aux, aux = self.m(x, x, tone_targets=tone, rhyme_targets=rhyme, return_aux=True)
        self.assertIn("tone_loss", aux)
        self.assertIn("rhyme_loss", aux)
        # 加了辅助项后总 loss 应 >= 主 loss（lambda>0）
        self.assertGreaterEqual(float(loss_aux.detach()), float(aux["lm_loss"].detach()) - 1e-4)

    def test_aux_none_when_no_targets(self):
        x = torch.randint(0, 500, (2, 16))
        _, loss, aux = self.m(x, x, return_aux=True)
        self.assertNotIn("tone_loss", aux)


class TestCoherenceHead(unittest.TestCase):
    def test_coherence_logits(self):
        cfg = ModelConfig(vocab_size=500, n_layer=2, n_head=2, n_embd=32,
                          block_size=16, use_coherence_head=True)
        m = MiniGPT(cfg)
        x = torch.randint(0, 500, (3, 16))
        out = m.coherence_logits(x)
        self.assertEqual(out.shape, (3, 2))
        mask = torch.ones(3, 16, dtype=torch.bool); mask[:, 8:] = False
        out2 = m.coherence_logits(x, pad_mask=mask)
        self.assertEqual(out2.shape, (3, 2))

    def test_raises_without_head(self):
        cfg = ModelConfig(vocab_size=500, n_layer=2, n_head=2, n_embd=32, block_size=16)
        m = MiniGPT(cfg)
        with self.assertRaises(RuntimeError):
            m.coherence_logits(torch.randint(0, 500, (1, 16)))


class TestGradCheckpoint(unittest.TestCase):
    def test_grad_checkpoint_trains(self):
        cfg = ModelConfig(vocab_size=500, n_layer=4, n_head=4, n_embd=64,
                          block_size=32, grad_checkpoint=True, use_prosody_head=True)
        m = MiniGPT(cfg); m.train()
        x = torch.randint(0, 500, (2, 32)); y = torch.randint(0, 500, (2, 32))
        _, loss = m(x, y)
        loss.backward()
        # 梯度应非零（重计算路径正确反传）
        g = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
        self.assertGreater(g, 0.0)

    def test_grad_checkpoint_eval_matches_shape(self):
        cfg = ModelConfig(vocab_size=500, n_layer=2, n_head=2, n_embd=32,
                          block_size=16, grad_checkpoint=True)
        m = MiniGPT(cfg); m.eval()
        x = torch.randint(0, 500, (2, 16))
        with torch.no_grad():
            logits, _ = m(x)
        self.assertEqual(logits.shape, (2, 16, 500))


if __name__ == "__main__":
    unittest.main()
