"""Principal vs off-principal weight updates, after Zhu et al. (2025), "The Path Not Taken".

For one weight matrix W0 (start) and W1 (after fine-tuning), all in float32:

    changed_mask        which entries the fine-tuning changed: |W1 - W0| > eta * max(|W0|, |W1|),
                        eta = 1e-3 (their Def. 2.1; in bf16 this equals "the stored bits differ")
    principal_mask      top-alpha fraction of entries of |W0^(k)|, where W0^(k) is W0's
                        rank-k SVD reconstruction (their Sec. 4.2): where W0's dominant
                        directions put weight
    low_magnitude_mask  bottom-alpha fraction of |W0|
    overlap             |reference mask AND changed| / |changed|: of the entries that
                        changed, the share inside the reference mask. A random update would
                        give the reference mask's density (alpha) as the baseline.
    magnitude_null_overlap
                        the overlap a "magnitude only" update would give: changed entries
                        spread at random within bins of |W0|, keeping each bin's changed
                        count. Needed because with bf16 weights small entries change more
                        easily (an update below ~1/256 of a weight rounds away), and
                        small entries are mostly not principal. Real minus null is the
                        part of the overlap the magnitudes alone don't explain.
    principal_angles    angles between the top-k left (or right) singular subspaces of W0 and
                        W1: arccos of the singular values of U0_k^T U1_k (their Sec. 4.1)
    nss                 normalized spectral shift ||s(W1) - s(W0)|| / ||s(W0)|| (their Sec. 4.1)

Zhu et al. do not state the rank k they use, so the script reports several.
"""

import torch


def changed_mask(w0, w1, eta=1e-3):
    """True where an entry changed by more than eta relative to its size (Zhu et al., Def. 2.1)."""
    w0, w1 = w0.float(), w1.float()
    return (w1 - w0).abs() > eta * torch.maximum(w0.abs(), w1.abs())


def svd(w):
    """Thin SVD in float64: U (m x r), singular values (r), Vh (r x n), largest first.

    float64 because small rotations matter here: with a float32 SVD, even identical
    subspaces read as ~0.03 degrees apart.
    """
    return torch.linalg.svd(w.double(), full_matrices=False)


def _top_fraction(scores, alpha):
    """Boolean mask of the alpha fraction of entries with the largest scores (ties broken by order)."""
    flat = scores.flatten()
    n_keep = int(round(alpha * flat.numel()))
    mask = torch.zeros(flat.numel(), dtype=torch.bool)
    if n_keep > 0:
        mask[torch.topk(flat, n_keep).indices] = True
    return mask.view_as(scores)


def principal_mask(U, S, Vh, k, alpha=0.5):
    """Top-alpha entries of |rank-k reconstruction| of W0, from W0's SVD."""
    recon = (U[:, :k] * S[:k]) @ Vh[:k, :]
    return _top_fraction(recon.abs(), alpha)


def low_magnitude_mask(w0, alpha=0.5):
    """Bottom-alpha entries of |W0|."""
    return _top_fraction(-w0.float().abs(), alpha)


def overlap(reference, changed):
    """Share of changed entries that fall inside `reference`; NaN if nothing changed."""
    n = int(changed.sum())
    return float((reference & changed).sum()) / n if n else float("nan")


def magnitude_null_overlap(reference, changed, w0, n_bins=20):
    """Expected overlap if changed entries were spread at random within |W0| bins.

    Bins are quantiles of |W0|. Within a bin, a random placement of that bin's changed
    entries lands in `reference` at the bin's reference density, so the expected
    overlap is sum over bins of (changed in bin x reference density in bin) / changed.
    """
    n = int(changed.sum())
    if n == 0:
        return float("nan")
    mag = w0.float().abs().flatten()
    sample = mag[:: max(1, mag.numel() // 200_000)]  # torch.quantile is limited in size; every n-th entry
    edges = torch.quantile(sample, torch.linspace(0, 1, n_bins + 1))
    bins = torch.bucketize(mag, edges[1:-1])
    ref, chg = reference.flatten(), changed.flatten()
    expected = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        size = int(in_bin.sum())
        if size:
            expected += float(chg[in_bin].sum()) * float(ref[in_bin].sum()) / size
    return expected / n


def principal_angles(A, B, k):
    """Principal angles in degrees between span(A[:, :k]) and span(B[:, :k]); columns orthonormal."""
    # float64: in float32, arccos of a cosine a hair below 1 already reads ~0.02 degrees
    cos = torch.linalg.svdvals(A[:, :k].double().T @ B[:, :k].double()).clamp(-1.0, 1.0)  # A, B from svd(): float64
    return torch.rad2deg(torch.arccos(cos))


def nss(S0, S1):
    """Normalized spectral shift: how much the singular values changed, relative to W0's."""
    return float(torch.linalg.norm(S1 - S0) / torch.linalg.norm(S0))


def analyze_matrix(w0, w1, ranks, alpha=0.5, eta=1e-3, base_svd=None):
    """All metrics for one matrix, one row per rank k. `base_svd` lets the caller reuse W0's SVD."""
    w0, w1 = w0.float(), w1.float()
    U0, S0, Vh0 = base_svd if base_svd is not None else svd(w0)
    U1, S1, Vh1 = svd(w1)
    chg = changed_mask(w0, w1, eta)
    low = low_magnitude_mask(w0, alpha)
    delta = w1 - w0
    common = {
        "frac_changed": float(chg.float().mean()),
        "rel_update_norm": float(delta.norm() / w0.norm()),
        "nss": nss(S0, S1),
        # (no magnitude null here: this mask is defined by magnitude, so the null equals it)
        "overlap_low_magnitude": overlap(low, chg),
        "baseline": alpha,
    }
    rows = []
    for k in ranks:
        k = min(k, S0.numel())
        princ = principal_mask(U0, S0, Vh0, k, alpha)
        ang_u = principal_angles(U0, U1, k)
        ang_v = principal_angles(Vh0.T, Vh1.T, k)
        rows.append({
            **common,
            "k": k,
            "overlap_principal": overlap(princ, chg),
            "null_overlap_principal": magnitude_null_overlap(princ, chg, w0),
            "max_angle_left": float(ang_u.max()),
            "mean_angle_left": float(ang_u.mean()),
            "max_angle_right": float(ang_v.max()),
            "mean_angle_right": float(ang_v.mean()),
        })
    return rows


# Qwen3 linear weights (Zhu et al. analyse Q, K, V, O and the three MLP matrices).
MODULES = {
    "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
    "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
}


def tensor_name(layer, module):
    return f"model.layers.{layer}.{MODULES[module]}.weight"
