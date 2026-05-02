from __future__ import annotations

from typing import Mapping

import torch

from ska_distill.ska import _compute_chunk_stats_and_cholesky


def _build_raw_stats(module, hidden_states):
    B, T, _ = hidden_states.shape
    r = module.rank
    H, P = module.H, module.P
    CS = module.chunk_size

    z = module.key_proj(hidden_states).reshape(B, T, H, r).float()
    zq = module.query_proj(hidden_states).reshape(B, T, H, r).float()
    v = module.value_proj(hidden_states).reshape(B, T, H, P).float()

    max_norm = z.norm(dim=-1, keepdim=True).max(dim=1, keepdim=True)[0].clamp(min=1e-6)
    z = z / max_norm
    zq = zq / max_norm

    G_flat, M_flat, _C_flat, _zq_flat, shapes, _chunks = _compute_chunk_stats_and_cholesky(
        z, zq, v, r, H, P, CS, module.ridge_eps
    )
    L = torch.linalg.cholesky(G_flat)
    Z = torch.linalg.solve_triangular(L, M_flat, upper=False)
    A_w = torch.linalg.solve_triangular(L, Z.mT, upper=False).mT
    return G_flat, A_w, shapes


def _sigma_max(A):
    return torch.linalg.svdvals(A.float())[..., 0]


def _iter_targets(ska_modules: Mapping[str, torch.nn.Module], hidden_states: Mapping[int | str, torch.Tensor]):
    for key, module in ska_modules.items():
        h = hidden_states.get(key)
        if h is None:
            try:
                h = hidden_states.get(int(key))
            except Exception:
                h = None
        if h is not None:
            yield key, module, h


class DistFromOneReg:
    def __init__(self, lambda_=0.01):
        self.lambda_ = lambda_

    def __call__(self, ska_modules, hidden_states):
        loss = None
        count = 0
        for _key, module, h in _iter_targets(ska_modules, hidden_states):
            _G, A_w, _shapes = _build_raw_stats(module, h)
            sigma = _sigma_max(A_w)
            term = ((1.0 - sigma) ** 2).mean()
            loss = term if loss is None else loss + term
            count += 1
        if loss is None:
            return torch.tensor(0.0)
        return self.lambda_ * loss / max(count, 1)


class SigmaMaxReg:
    def __init__(self, lambda_=0.01):
        self.lambda_ = lambda_

    def __call__(self, ska_modules, hidden_states):
        loss = None
        count = 0
        for _key, module, h in _iter_targets(ska_modules, hidden_states):
            _G, A_w, _shapes = _build_raw_stats(module, h)
            sigma = _sigma_max(A_w)
            term = (sigma ** 2).mean()
            loss = term if loss is None else loss + term
            count += 1
        if loss is None:
            return torch.tensor(0.0)
        return self.lambda_ * loss / max(count, 1)


def _projection_names(mode: str):
    if mode == "key":
        return ("key_proj",)
    if mode == "key_query":
        return ("key_proj", "query_proj")
    raise ValueError(f"Unknown ortho_on mode: {mode}")


class SoftOrthoReg:
    def __init__(self, lambda_=0.01, projections=("key_proj",)):
        self.lambda_ = lambda_
        self.projections = tuple(projections)

    def __call__(self, ska_modules, _hidden_states=None):
        total = None
        n_terms = 0
        for module in ska_modules.values():
            for proj_name in self.projections:
                W = getattr(module, proj_name).weight
                W_h = W.view(module.H, module.rank, -1)
                gram = W_h @ W_h.transpose(-1, -2)
                I = torch.eye(module.rank, device=W.device, dtype=W.dtype)
                diff = gram - I
                term = (diff ** 2).mean()
                total = term if total is None else total + term
                n_terms += 1
        if total is None:
            return torch.tensor(0.0)
        return self.lambda_ * total / max(n_terms, 1)


class SRIPReg:
    def __init__(self, lambda_=0.01, projections=("key_proj",)):
        self.lambda_ = lambda_
        self.projections = tuple(projections)

    def __call__(self, ska_modules, _hidden_states=None):
        total = None
        n_terms = 0
        for module in ska_modules.values():
            for proj_name in self.projections:
                W = getattr(module, proj_name).weight
                W_h = W.view(module.H, module.rank, -1)
                gram = W_h @ W_h.transpose(-1, -2)
                I = torch.eye(module.rank, device=W.device, dtype=W.dtype)
                diff = gram - I
                sigma = _sigma_max(diff)
                term = sigma.mean()
                total = term if total is None else total + term
                n_terms += 1
        if total is None:
            return torch.tensor(0.0)
        return self.lambda_ * total / max(n_terms, 1)


def build_regularizers(cfg):
    spec_reg = None
    if cfg.spec_reg == "dist1" and cfg.spec_lambda > 0:
        spec_reg = DistFromOneReg(cfg.spec_lambda)
    elif cfg.spec_reg == "sigmax" and cfg.spec_lambda > 0:
        spec_reg = SigmaMaxReg(cfg.spec_lambda)

    ortho_reg = None
    projections = _projection_names(cfg.ortho_on)
    if cfg.ortho_reg == "soft" and cfg.ortho_lambda > 0:
        ortho_reg = SoftOrthoReg(cfg.ortho_lambda, projections)
    elif cfg.ortho_reg == "srip" and cfg.ortho_lambda > 0:
        ortho_reg = SRIPReg(cfg.ortho_lambda, projections)

    return spec_reg, ortho_reg
