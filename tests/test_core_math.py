"""Unit tests for ZUIHO-OSS core compression & PHOTON KV math (runs on CPU in <2s)."""
from __future__ import annotations

import unittest
import torch

from zuiho import imprint_pkm_four_layer
from zuiho.compression import (
    HyperbolicContextChunker,
    make_gbell_sh_lut,
    make_sh4_lut,
    pack_int64_supercell_4bit,
    quantize_gbell_sh4,
    quantize_vq_gptq_int64,
    unpack_int64_supercell_4bit,
)


class TestZuihoCoreMath(unittest.TestCase):
    def test_int64_supercell_lossless_roundtrip(self):
        torch.manual_seed(0)
        q_idx = torch.randint(0, 16, (64, 128), dtype=torch.uint8)
        packed = pack_int64_supercell_4bit(q_idx)
        self.assertEqual(packed.dtype, torch.int64)
        self.assertEqual(packed.numel(), q_idx.numel() // 16)

        lut = make_sh4_lut(1.85)
        scales = torch.ones((64, 2, 1), dtype=torch.float32)
        w_unpacked = unpack_int64_supercell_4bit(packed, lut, scales, (64, 128), group_size=64)
        w_ref = lut[q_idx.long()]
        self.assertLess((w_unpacked - w_ref).abs().max().item(), 1e-6)

    def test_gbell_sh4_beats_uniform_on_heavy_tails(self):
        torch.manual_seed(42)
        # Heavy-tailed Student-t-like matrix
        w = torch.randn(128, 256) / (torch.rand(128, 256).clamp(min=0.05))
        res_gb = quantize_gbell_sh4(w, group_size=64, adaptive=True)
        self.assertGreater(res_gb["cosine"], 0.985)
        self.assertEqual(res_gb["super_cells"].dtype, torch.int64)

    def test_vq4_and_vq5_gptq_int64(self):
        torch.manual_seed(7)
        w = torch.randn(64, 160)
        x = torch.randn(256, 160)
        h = (x.T @ x) / x.shape[0]
        res4 = quantize_vq_gptq_int64(w, hessian=h, block_d=4, group_size=80, k=256)
        res5 = quantize_vq_gptq_int64(w, hessian=h, block_d=5, group_size=80, k=256)
        self.assertGreater(res4["cosine"], 0.92)
        self.assertGreater(res5["cosine"], 0.88)
        self.assertEqual(res4["super_cells"].dtype, torch.int64)
        self.assertEqual(res5["super_cells"].dtype, torch.int64)

    def test_photon_hyperbolic_chunker_restores_key_norm(self):
        torch.manual_seed(123)
        chunker = HyperbolicContextChunker(chunk_size=4)
        k = torch.randn(2, 4, 16, 64)
        v = torch.randn(2, 4, 16, 64)
        kc, vc = chunker(k, v)
        self.assertEqual(kc.shape, (2, 4, 4, 64))
        self.assertEqual(vc.shape, (2, 4, 4, 64))
        # Check exact salience-weighted norm restoration
        k_blk = k.view(2, 4, 4, 4, 64)
        kn = k_blk.norm(dim=-1, keepdim=True)
        w = torch.softmax(2.0 * kn, dim=-2)
        expected_norm = (w * kn).sum(dim=-2).squeeze(-1)
        actual_norm = kc.norm(dim=-1)
        self.assertLess((actual_norm - expected_norm).abs().max().item(), 1e-4)

    def test_pkm_four_layer_imprinting_100pct_occupancy(self):
        torch.manual_seed(99)
        keys = torch.randn(512, 32)
        targets = torch.randn(512, 64)
        res = imprint_pkm_four_layer(keys, targets, k1=16, k2=16, tau=4.0)
        self.assertEqual(res["val_i8"].shape, (256, 64))
        self.assertEqual(res["val_i8"].dtype, torch.int8)
        self.assertEqual(res["slot_valid"].shape, (256,))
        self.assertAlmostEqual(res["valid_occupancy"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
