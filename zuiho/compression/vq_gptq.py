"""Singularity-Free Exact W-Space Hyperbolic VQ (VQ4/VQ5, w_cent) & Zero-Backprop Activation-Hessian Block-GPTQ.

Implements:
  - Radial GaussBell + Smooth Hyperbolic Warping prior to clustering
  - Exact MSE-optimal H-weighted W-space centroids w_cent (eliminating boundary atanh Jacobian blowup)
  - Closed-form Cholesky Block-GPTQ column error propagation + H-space per-row rescaling alpha*
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn


@torch.no_grad()
def collect_activation_hessians(
    model: nn.Module,
    tokenizer,
    calib_texts: list[str],
    device: torch.device,
    max_length: int = 256,
) -> dict[str, torch.Tensor]:
    """Collect empirical input activation Hessians H = (1/N) X^T X via forward passes only (0 backprop)."""
    h_acc: dict[str, torch.Tensor] = {}
    h_cnt: dict[str, int] = {}
    hooks = []
    target_suffixes = (".q_proj", ".o_proj", ".c_fc", ".c_proj")

    def _make_hook(key: str):
        def _hook(_mod, inp):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            xt = x.T @ x
            if key not in h_acc:
                h_acc[key] = xt
                h_cnt[key] = x.shape[0]
            else:
                h_acc[key].add_(xt)
                h_cnt[key] += x.shape[0]
        return _hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and (name.endswith(target_suffixes) or name == "lm_head"):
            hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    for text in calib_texts:
        ids = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)["input_ids"].to(device)
        if ids.shape[1] >= 16:
            _ = model(input_ids=ids, use_cache=False)

    for hk in hooks:
        hk.remove()

    h_map = {k: (mat / max(1, h_cnt[k])).cpu() for k, mat in h_acc.items()}
    # Share q_proj input Hessian with k_proj and v_proj
    for k in list(h_map.keys()):
        if k.endswith(".q_proj"):
            prefix = k[:-len(".q_proj")]
            h_map[f"{prefix}.k_proj"] = h_map[k]
            h_map[f"{prefix}.v_proj"] = h_map[k]
    return h_map


@torch.no_grad()
def fit_gbell_hyp_vq_codebook(
    w_gpu: torch.Tensor,
    h_diag: torch.Tensor,
    block_d: int = 4,
    group_size: int = 128,
    beta: float = 1.0,
    alpha_g: float = 0.5,
    sigma_g: float = 0.5,
    k: int = 256,
    n_iter: int = 14,
) -> torch.Tensor:
    """Fit activation-weighted exact W-space centroids w_cent after GaussBell-Hyperbolic radial warping."""
    out_f, in_f = w_gpu.shape
    n_g = in_f // group_size
    total_blocks = out_f * (in_f // block_d)

    wg = w_gpu.view(out_f, n_g, group_size)
    sc = wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    wn = (wg / sc).view(total_blocks, block_d)

    imp_row = h_diag.clamp(min=1e-8).view(in_f // block_d, block_d)
    imp_all = imp_row.unsqueeze(0).expand(out_f, -1, -1).reshape(total_blocks, block_d)

    r = (wn.norm(dim=-1, keepdim=True) / math.sqrt(block_d)).clamp(min=1e-6)
    f_r = (torch.tanh(beta * r) / beta) + alpha_g * (math.sqrt(math.pi / 2.0) * sigma_g) * torch.erf(r / (math.sqrt(2.0) * sigma_g))
    u_space = wn * (f_r / r)

    n_fit = min(total_blocks, 57344)
    rng = torch.Generator(device=w_gpu.device).manual_seed(42)
    fit_idx = torch.randperm(total_blocks, generator=rng, device=w_gpu.device)[:n_fit]
    u_fit, w_fit, imp_fit = u_space[fit_idx], wn[fit_idx], imp_all[fit_idx]

    cent = u_fit[torch.randperm(n_fit, generator=rng, device=w_gpu.device)[:k]].clone()
    for _ in range(n_iter):
        assign = torch.cdist(u_fit, cent).argmin(dim=1)
        nc = torch.zeros_like(cent)
        cnt = torch.zeros(k, device=w_gpu.device)
        nc.index_add_(0, assign, u_fit)
        cnt.index_add_(0, assign, torch.ones_like(assign, dtype=torch.float32))
        alive = cnt > 0
        cent[alive] = nc[alive] / cnt[alive].unsqueeze(-1)

    assign_fit = torch.cdist(u_fit, cent).argmin(dim=1)
    num, den = torch.zeros_like(cent), torch.zeros_like(cent)
    num.index_add_(0, assign_fit, imp_fit * w_fit)
    den.index_add_(0, assign_fit, imp_fit)
    w_cent = torch.zeros_like(cent)
    alive = den > 1e-12
    w_cent[alive] = num[alive] / den[alive]

    for _ in range(3):
        assign_fit = torch.cdist(w_fit, w_cent).argmin(dim=1)
        num.zero_(); den.zero_()
        num.index_add_(0, assign_fit, imp_fit * w_fit)
        den.index_add_(0, assign_fit, imp_fit)
        alive = den > 1e-12
        w_cent[alive] = num[alive] / den[alive]

    return w_cent


@torch.no_grad()
def quantize_vq_gptq_int64(
    weight: torch.Tensor,
    hessian: torch.Tensor | None = None,
    block_d: int = 4,
    group_size: int = 128,
    k: int = 256,
    damp_ratio: float = 0.02,
) -> dict[str, torch.Tensor | float | int]:
    """Zero-Backprop Block-GPTQ + GaussBell-Hyperbolic Exact VQ4/VQ5 + Closed-Form Row Alpha*."""
    out_f, in_f = weight.shape
    if in_f % block_d != 0:
        block_d = 4
    gs = min(group_size, in_f)
    while in_f % gs != 0 or gs % block_d != 0:
        gs -= block_d
    n_g = in_f // gs
    total_blocks = out_f * (in_f // block_d)

    w_orig = weight.float()
    w_work = w_orig.clone()
    device = w_orig.device

    if hessian is None:
        h_diag = torch.ones(in_f, device=device)
        h_gpu = None
        h_inv = None
    else:
        h_gpu = hessian.float().to(device)
        diag_mean = h_gpu.diag().mean().clamp(min=1e-6)
        h_damped = h_gpu + (damp_ratio * diag_mean) * torch.eye(in_f, device=device)
        h_diag = h_damped.diag().clamp(min=1e-8)
        try:
            L = torch.linalg.cholesky(h_damped)
            h_inv = torch.cholesky_inverse(L)
        except Exception:
            h_damped = h_gpu + (0.10 * diag_mean) * torch.eye(in_f, device=device)
            L = torch.linalg.cholesky(h_damped)
            h_inv = torch.cholesky_inverse(L)

    w_cent = fit_gbell_hyp_vq_codebook(w_orig, h_diag, block_d=block_d, group_size=gs, k=k)
    cb_sq = w_cent.pow(2)

    w_hat = torch.empty_like(w_orig)
    idx_out = torch.empty((out_f, in_f // block_d), dtype=torch.uint8, device=device)
    blk_step = gs if gs <= 160 else (gs // 2)
    while blk_step % block_d != 0 or gs % blk_step != 0:
        blk_step = gs

    g_sc = None
    for c0 in range(0, in_f, blk_step):
        c1 = c0 + blk_step
        w_blk = w_work[:, c0:c1]
        n_sub_g = max(1, blk_step // gs)
        if blk_step >= gs:
            sc = w_blk.view(out_f, n_sub_g, gs).pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            wn = (w_blk.view(out_f, n_sub_g, gs) / sc).reshape(-1, block_d)
        else:
            if c0 % gs == 0:
                g_sc = w_work[:, c0 : c0 + gs].pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            sc = g_sc
            wn = (w_blk / sc).reshape(-1, block_d)

        n_b_strip = blk_step // block_d
        hd_strip = h_diag[c0:c1].view(n_b_strip, block_d)
        wn_3d = wn.view(out_f, n_b_strip, block_d)
        wh_3d = torch.empty_like(wn_3d)
        b_col0 = c0 // block_d
        for bi in range(n_b_strip):
            hd = hd_strip[bi]
            x = wn_3d[:, bi, :]
            scores = (cb_sq @ hd).unsqueeze(0) - 2.0 * ((x * hd.unsqueeze(0)) @ w_cent.T)
            idx = scores.argmin(dim=1)
            idx_out[:, b_col0 + bi] = idx.to(torch.uint8)
            wh_3d[:, bi, :] = w_cent[idx]

        if blk_step >= gs:
            w_blk_hat = (wh_3d.reshape(out_f, n_sub_g, gs) * sc).reshape(out_f, blk_step)
        else:
            w_blk_hat = wh_3d.reshape(out_f, blk_step) * sc
        w_hat[:, c0:c1] = w_blk_hat

        if h_inv is not None and c1 < in_f:
            e_blk = w_blk - w_blk_hat
            h_inv_bb = h_inv[c0:c1, c0:c1]
            try:
                L_bb = torch.linalg.cholesky(h_inv_bb + 1e-8 * torch.eye(blk_step, device=device))
                P = torch.cholesky_solve(h_inv[c0:c1, c1:], L_bb)
                w_work[:, c1:] -= e_blk @ P
            except Exception:
                pass

    if h_gpu is not None:
        wh = w_hat @ h_gpu
        alpha = ((wh * w_orig).sum(dim=-1, keepdim=True) / (wh * w_hat).sum(dim=-1, keepdim=True).clamp(min=1e-8)).clamp(0.5, 2.0)
        w_hat = w_hat * alpha

    cos = float(((w_orig * w_hat).sum() / (w_orig.norm() * w_hat.norm()).clamp(min=1e-12)).item())
    # Pack 8 uint8 VQ codes -> 1 int64 Super-Cell (32w/cell for VQ4, 40w/cell for VQ5)
    flat_u8 = idx_out.reshape(-1)
    pad = (8 - (flat_u8.numel() % 8)) % 8
    if pad:
        flat_u8 = torch.cat([flat_u8, torch.zeros(pad, dtype=torch.uint8, device=device)])
    super_cells = flat_u8.contiguous().view(torch.int64)
    cells_total = super_cells.numel() + ((out_f * n_g + 3) // 4) + ((k * block_d + 3) // 4)
    return {
        "super_cells": super_cells,
        "codebook": w_cent.to(torch.float16),
        "w_hat": w_hat,
        "cosine": cos,
        "stored_cells": cells_total,
        "block_d": block_d,
        "group_size": gs,
    }
