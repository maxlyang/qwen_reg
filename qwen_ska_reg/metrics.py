from __future__ import annotations

import torch

from qwen_ska_reg.regularizers import _build_raw_stats, _iter_targets, _sigma_max


def _sample_tensor_rows(x, limit):
    if x.shape[0] <= limit:
        return x
    return x[:limit]


@torch.no_grad()
def measure_health_metrics(ska_model, max_matrices=64):
    cached = ska_model.get_cached_ska_inputs()
    conds = []
    sigmas = []
    ortho = []
    eta_vals = []
    gamma_vals = []

    for _key, module, h in _iter_targets(ska_model.ska_modules, cached):
        G_flat, A_w, _shapes = _build_raw_stats(module, h)
        G_flat = _sample_tensor_rows(G_flat, max_matrices)
        A_w = _sample_tensor_rows(A_w, max_matrices)

        g_svd = torch.linalg.svdvals(G_flat.float())
        cond = g_svd[:, 0] / g_svd[:, -1].clamp_min(1e-12)
        conds.append(cond)

        sigma = _sigma_max(A_w)
        sigmas.append(sigma.flatten())

        W = module.key_proj.weight.float().view(module.H, module.rank, -1)
        diff = W @ W.transpose(-1, -2) - torch.eye(module.rank, device=W.device, dtype=W.dtype)
        ortho.append(torch.linalg.matrix_norm(diff, ord="fro", dim=(-2, -1)))

        eta_vals.append(module.eta.detach().float().reshape(1))
        gamma_vals.append(module.ssn_gamma.detach().float().reshape(1))

    out = {}
    if conds:
        all_cond = torch.cat(conds)
        out["condition_number_mean"] = all_cond.mean().item()
        out["condition_number_max"] = all_cond.max().item()
    if sigmas:
        all_sigma = torch.cat(sigmas)
        out["spectral_radius_mean"] = all_sigma.mean().item()
        out["spectral_radius_max"] = all_sigma.max().item()
    if ortho:
        all_ortho = torch.cat(ortho)
        out["ortho_residual_mean"] = all_ortho.mean().item()
        out["ortho_residual_max"] = all_ortho.max().item()
    if eta_vals:
        out["eta_mean"] = torch.cat(eta_vals).mean().item()
    if gamma_vals:
        out["ssn_gamma_mean"] = torch.cat(gamma_vals).mean().item()
    return out

