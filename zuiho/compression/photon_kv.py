"""Phase-Aligned Norm-Restored Hyperbolic Context Chunker (PHOTON_ZUIHO).

Resolves high-frequency RoPE phase cancellation when compressing C=4 KV tokens by:
  1. Computing attention-salience weights w_i = softmax(2 * ||K_i||_2).
  2. Restoring exact post-RoPE key norm: k_c = (sum w_i k_i / ||sum w_i k_i||_2) * sum w_i ||k_i||_2.
  3. Pooling values in the unit Poincare ball B_1^d via exp_0^1 / log_0^1.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class HyperbolicContextChunker(nn.Module):
    """Zero-training C-to-1 KV chunk compressor with exact RoPE norm preservation."""

    def __init__(self, chunk_size: int = 4, eps: float = 1e-6):
        super().__init__()
        self.chunk_size = chunk_size
        self.eps = eps

    @torch.no_grad()
    def forward(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress (B, H, T, D) keys and values into (B, H, T // C, D) coarse chunk tokens."""
        B, H, T, D = k.shape
        C = self.chunk_size
        n_chunks = T // C
        if n_chunks == 0:
            return k[:, :, :0, :], v[:, :, :0, :]

        kc = k[:, :, : n_chunks * C, :].float().view(B, H, n_chunks, C, D)
        vc = v[:, :, : n_chunks * C, :].float().view(B, H, n_chunks, C, D)

        # 1. Salience weights w_i = softmax(2 * ||K_i||_2)
        k_norm = kc.norm(dim=-1, keepdim=True).clamp(min=self.eps)  # (B, H, n_chunks, C, 1)
        w = torch.softmax(2.0 * k_norm, dim=-2)

        # 2. Phase-Aligned Norm-Restored Key pooling
        k_avg = (w * kc).sum(dim=-2)  # (B, H, n_chunks, D)
        target_norm = (w * k_norm).sum(dim=-2)
        k_out = (k_avg / k_avg.norm(dim=-1, keepdim=True).clamp(min=self.eps)) * target_norm

        # 3. Poincare-Disk Value pooling: exp_0^1 -> weighted mean -> log_0^1
        v_scale = vc.norm(dim=-1, keepdim=True).amax(dim=-2, keepdim=True).clamp(min=self.eps)
        vn = vc / v_scale
        vn_norm = vn.norm(dim=-1, keepdim=True).clamp(min=self.eps)
        # exp_0^1(x) = tanh(||x||) * x / ||x||
        u = torch.tanh(vn_norm) * (vn / vn_norm)
        u_avg = (w * u).sum(dim=-2)
        u_norm = u_avg.norm(dim=-1, keepdim=True).clamp(min=self.eps, max=0.99999)
        # log_0^1(u) = atanh(||u||) * u / ||u||
        v_out = (torch.atanh(u_norm) * (u_avg / u_norm)) * v_scale.squeeze(-2)

        return k_out.to(k.dtype), v_out.to(v.dtype)
