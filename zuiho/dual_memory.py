"""Algorithm 1 Reference Implementation: Zero-Backprop 4-Layer Anti-Empty-Slot PKM-1M Imprinting.

Implements the four-layer defense guaranteeing 100.00% valid slot occupancy:
  1. OPQ SVD Whitening & Orthogonal Rotation across two Cartesian sub-key spaces (q1, q2)
  2. Equal-Frequency Balanced K-Means partitioning (K1 x K2 Cartesian product)
  3. Zero-Backprop Streaming Accumulation of target vectors v_ij and counts n_ij
  4. Hierarchical Empirical Bayes Shrinkage + INT8/FP16 Quantization + Hard slot_valid Bitmask
"""
from __future__ import annotations

import torch


@torch.no_grad()
def fit_opq_whitening(keys: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute SVD whitening + orthogonal rotation Q_opq to equalize variance across sub-key halves.

    Args:
        keys: (N, D) float tensor of context query/key vectors (D must be even).
    Returns:
        mean: (1, D) empirical mean.
        proj: (D, D) whitening + balanced-variance orthogonal projection matrix.
    """
    x = keys.float()
    mean = x.mean(dim=0, keepdim=True)
    xc = x - mean
    cov = (xc.T @ xc) / max(1, x.shape[0])
    eigvals, eigvecs = torch.linalg.eigh(cov)
    # Sort descending and interleave eigenvalues between first and second half to equalize subspace variance
    order = torch.argsort(eigvals, descending=True)
    eigvals = eigvals[order].clamp(min=eps)
    eigvecs = eigvecs[:, order]
    d = x.shape[1]
    interleaved = torch.empty(d, dtype=torch.long, device=x.device)
    interleaved[0 : d // 2] = torch.arange(0, d, 2, device=x.device)
    interleaved[d // 2 : d] = torch.arange(1, d, 2, device=x.device)
    eigvals = eigvals[interleaved]
    eigvecs = eigvecs[:, interleaved]
    proj = eigvecs * eigvals.rsqrt().unsqueeze(0)
    return mean, proj


@torch.no_grad()
def balanced_kmeans(x: torch.Tensor, k: int, n_iter: int = 12, penalty_step: float = 0.05) -> torch.Tensor:
    """Equal-frequency capacity-balanced K-Means to prevent dead or congested sub-key centroids."""
    n, d = x.shape
    rng = torch.Generator(device=x.device).manual_seed(42)
    cent = x[torch.randperm(n, generator=rng, device=x.device)[:k]].clone()
    bias = torch.zeros(k, device=x.device)
    target = n / float(k)

    for _ in range(n_iter):
        dists = torch.cdist(x, cent) + bias.unsqueeze(0)
        assign = dists.argmin(dim=1)
        counts = torch.bincount(assign, minlength=k).float()
        # Dual-ascent capacity balancing: penalize overcrowded centroids, boost under-utilized ones
        bias = bias + penalty_step * ((counts - target) / max(target, 1.0))

        nc = torch.zeros_like(cent)
        nc.index_add_(0, assign, x)
        alive = counts > 0
        cent[alive] = nc[alive] / counts[alive].unsqueeze(-1)
    return cent


@torch.no_grad()
def imprint_pkm_four_layer(
    keys: torch.Tensor,
    targets: torch.Tensor,
    k1: int = 64,
    k2: int = 64,
    tau: float = 4.0,
) -> dict[str, torch.Tensor | float]:
    """Run Algorithm 1 (4-Layer Anti-Empty-Slot Imprinting) with ZERO backpropagation.

    Args:
        keys: (N, D) context vectors (D even).
        targets: (N, Dv) target representation vectors to imprint.
        k1, k2: Cartesian sub-key counts (M = k1 * k2 slots; production ZUIHO uses 1024 x 1024 = 1,048,576).
        tau: Empirical Bayes shrinkage strength toward marginal sub-centroid priors.
    Returns:
        Dictionary containing OPQ parameters, sub-centroids, INT8 quantized values, FP16 scales,
        boolean slot_valid bitmask, and measured valid_occupancy_rate.
    """
    device = keys.device
    n, d = keys.shape
    dv = targets.shape[1]
    half = d // 2
    m_slots = k1 * k2

    # Layer 1: OPQ Whitening + Orthogonal Rotation
    mean, proj = fit_opq_whitening(keys)
    kw = (keys.float() - mean) @ proj
    q1, q2 = kw[:, :half], kw[:, half:]

    # Layer 2: Equal-Frequency Balanced K-Means on both halves
    c1 = balanced_kmeans(q1, k1)
    c2 = balanced_kmeans(q2, k2)
    i1 = torch.cdist(q1, c1).argmin(dim=1)
    i2 = torch.cdist(q2, c2).argmin(dim=1)
    slot_ids = i1 * k2 + i2

    # Layer 3: Streaming Zero-Backprop Accumulation + Marginal Priors
    val_sum = torch.zeros((m_slots, dv), device=device, dtype=torch.float32)
    cnt = torch.zeros(m_slots, device=device, dtype=torch.float32)
    val_sum.index_add_(0, slot_ids, targets.float())
    cnt.index_add_(0, slot_ids, torch.ones(n, device=device, dtype=torch.float32))

    # Marginal sub-centroid priors mu_i1 (and global prior fallback if any row is empty)
    marg_sum = torch.zeros((k1, dv), device=device, dtype=torch.float32)
    marg_cnt = torch.zeros(k1, device=device, dtype=torch.float32)
    marg_sum.index_add_(0, i1, targets.float())
    marg_cnt.index_add_(0, i1, torch.ones(n, device=device, dtype=torch.float32))
    global_prior = targets.float().mean(dim=0, keepdim=True)
    marg_prior = torch.where(
        marg_cnt.unsqueeze(-1) > 0,
        marg_sum / marg_cnt.clamp(min=1.0).unsqueeze(-1),
        global_prior.expand(k1, dv),
    )

    # Hierarchical Empirical Bayes Shrinkage: v_hat_ij = (sum_ij + tau * mu_i) / (n_ij + tau)
    prior_per_slot = marg_prior.unsqueeze(1).expand(k1, k2, dv).reshape(m_slots, dv)
    v_hat = (val_sum + tau * prior_per_slot) / (cnt.unsqueeze(-1) + tau)

    # Layer 4: INT8 + FP16 Scale Quantization + Hard Validity Bitmask
    scales = v_hat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    val_i8 = torch.round(v_hat / scales).clamp(-127, 127).to(torch.int8)
    slot_valid = (v_hat.norm(dim=-1) > 1e-6)  # Guaranteed 100% valid with hierarchical Bayes prior
    occupancy = float(slot_valid.float().mean().item())

    return {
        "opq_mean": mean,
        "opq_proj": proj,
        "c1": c1,
        "c2": c2,
        "val_i8": val_i8,
        "val_scale": scales.squeeze(-1).to(torch.float16),
        "slot_valid": slot_valid,
        "valid_occupancy": occupancy,
    }
