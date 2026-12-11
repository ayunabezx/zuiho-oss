"""Parallel Gaussian-Bell + Smooth Hyperbolic Disk Companding & 16-in-1 Orthogonal int64 Super-Cell Packing.

Implements:
  - SH4 Smooth Hyperbolic Disk LUT (beta = 1.85)
  - Parallel GaussBell + SH4 density: rho(x) = sech^2(beta*x) + alpha * exp(-x^2 / (2*sigma^2))
  - Zero-copy 16-weights-per-int64 Super-Cell packing & O(1) bitwise unpacking
"""
from __future__ import annotations

import math
import torch


def make_sh4_lut(beta: float = 1.85, n_levels: int = 16, device: str | torch.device = "cpu") -> torch.Tensor:
    """Compute 1D Poincare Smooth Hyperbolic Disk quantization levels in [-1, 1]."""
    u = torch.linspace(-1.0, 1.0, n_levels, device=device)
    x = torch.atanh((u * math.tanh(beta)).clamp(-0.99999, 0.99999)) / beta
    return x / x.abs().max()


def make_gbell_sh_lut(
    beta: float = 1.2,
    alpha: float = 0.5,
    sigma: float = 0.2,
    n_levels: int = 16,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Compute inverse-CDF quantization levels for parallel density rho(x) = sech^2(beta*x) + alpha*exp(-x^2/(2*sigma^2))."""
    xs = torch.linspace(-1.0, 1.0, 4001, device=device)
    pdf = (1.0 / torch.cosh(beta * xs).pow(2)) + alpha * torch.exp(-0.5 * (xs / sigma).pow(2))
    cdf = torch.cumsum(pdf, dim=0)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0]) * 2.0 - 1.0
    u = torch.linspace(-1.0, 1.0, n_levels, device=device)
    idx = torch.searchsorted(cdf, u).clamp(0, len(xs) - 1)
    lut = xs[idx]
    return lut / lut.abs().max()


def pack_int64_supercell_4bit(q_idx: torch.Tensor) -> torch.Tensor:
    """Pack 16 4-bit codes (values in 0..15) into 1 int64 Super-Cell with zero linear interference."""
    flat = q_idx.reshape(-1).to(torch.uint8)
    assert flat.numel() % 16 == 0, f"Element count {flat.numel()} must be divisible by 16."
    pairs = flat.view(-1, 2)
    packed_u8 = (pairs[:, 0] & 0x0F) | ((pairs[:, 1] & 0x0F) << 4)
    return packed_u8.contiguous().view(torch.int64)


def unpack_int64_supercell_4bit(super_cells: torch.Tensor, lut: torch.Tensor, scales: torch.Tensor, out_shape: tuple[int, int], group_size: int = 64) -> torch.Tensor:
    """Unpack 16-in-1 int64 Super-Cells on-the-fly via O(1) bitwise shifts and LUT indexing."""
    u8 = super_cells.contiguous().view(torch.uint8)
    lo = (u8 & 0x0F).long()
    hi = ((u8 >> 4) & 0x0F).long()
    idx = torch.stack([lo, hi], dim=-1).reshape(out_shape[0], out_shape[1] // group_size, group_size)
    return (lut[idx] * scales.float()).reshape(out_shape)


@torch.no_grad()
def quantize_gbell_sh4(
    weight: torch.Tensor,
    hessian: torch.Tensor | None = None,
    group_size: int = 64,
    adaptive: bool = True,
) -> dict[str, torch.Tensor | float | int]:
    """Quantize a 2D weight matrix using Kurtosis-Adaptive GaussBell + SH4 packed into int64 Super-Cells."""
    out_f, in_f = weight.shape
    gs = min(group_size, in_f)
    while in_f % gs != 0:
        gs //= 2
    n_g = in_f // gs
    w_orig = weight.float()
    device = w_orig.device

    if adaptive:
        kurt = float(((w_orig - w_orig.mean()).pow(4).mean() / w_orig.var().clamp(min=1e-12).pow(2)).item())
        if kurt > 10.0:
            lut = make_gbell_sh_lut(beta=1.2, alpha=0.5, sigma=0.2, device=device)
        else:
            lut = make_gbell_sh_lut(beta=0.5, alpha=0.5, sigma=0.4, device=device)
    else:
        lut = make_sh4_lut(beta=1.85, device=device)

    wg = w_orig.view(out_f, n_g, gs)
    scales = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    wn = wg / scales
    mids = 0.5 * (lut[:-1] + lut[1:])
    q_idx = torch.searchsorted(mids, wn.contiguous())
    w_hat = (lut[q_idx] * scales).view(out_f, in_f)

    if hessian is not None:
        h_gpu = hessian.float().to(device)
        wh = w_hat @ h_gpu
        alpha = ((wh * w_orig).sum(dim=-1, keepdim=True) / (wh * w_hat).sum(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(0.7, 1.4)
        scales = scales * alpha.unsqueeze(-1)
        w_hat = w_hat * alpha

    cos = float(((w_orig * w_hat).sum() / (w_orig.norm() * w_hat.norm()).clamp(min=1e-12)).item())
    super_cells = pack_int64_supercell_4bit(q_idx)
    return {
        "super_cells": super_cells,
        "scales": scales.to(torch.float16),
        "lut": lut.to(torch.float16),
        "w_hat": w_hat,
        "cosine": cos,
        "group_size": gs,
    }
