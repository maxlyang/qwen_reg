from __future__ import annotations

from contextlib import nullcontext

import torch

from ska_distill.ska import SKAModule, _compute_chunk_stats_and_cholesky
from ska_implicit import BlockCausalSKAFunction


def _power_sigma(M, L, n_iters=6):
    with torch.no_grad():
        u = torch.randn(*L.shape[:-1], device=L.device, dtype=L.dtype)
        u = torch.nn.functional.normalize(u, dim=-1, eps=1e-6)
        for _ in range(n_iters):
            tmp = torch.linalg.solve_triangular(L.transpose(-1, -2), u.unsqueeze(-1), upper=True).squeeze(-1)
            tmp = (M.transpose(-1, -2) @ tmp.unsqueeze(-1)).squeeze(-1)
            v = torch.linalg.solve_triangular(L, tmp.unsqueeze(-1), upper=False).squeeze(-1)
            v = torch.nn.functional.normalize(v, dim=-1, eps=1e-6)

            tmp = torch.linalg.solve_triangular(L.transpose(-1, -2), v.unsqueeze(-1), upper=True).squeeze(-1)
            tmp = (M @ tmp.unsqueeze(-1)).squeeze(-1)
            u = torch.linalg.solve_triangular(L, tmp.unsqueeze(-1), upper=False).squeeze(-1)
            u = torch.nn.functional.normalize(u, dim=-1, eps=1e-6)

        tmp = torch.linalg.solve_triangular(L.transpose(-1, -2), v.unsqueeze(-1), upper=True).squeeze(-1)
        tmp = (M @ tmp.unsqueeze(-1)).squeeze(-1)
        av = torch.linalg.solve_triangular(L, tmp.unsqueeze(-1), upper=False).squeeze(-1)
        sigma = (u * av).sum(dim=-1).abs().clamp_min(1e-6)
    return sigma


class FlexibleSKAModule(SKAModule):
    """
    Experiment-owned SKA variant with switchable normalization modes.

    Modes:
      none   no operator normalization (alpha = 1)
      std    divide by sigma_max (floor 0.75), no learnable parameter
      rlax   divide by sigma_max (floor 0.75), learnable gamma in [gamma_min, gamma_max]
    """

    def __init__(
        self,
        *args,
        norm_mode="none",
        gamma_min=0.25,
        gamma_max=1.0,
        sigma_floor=0.75,
        power_norm_iters=6,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.norm_mode = norm_mode
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.sigma_floor = float(sigma_floor)
        self.power_norm_iters = int(power_norm_iters)

    def _compute_alpha(self, M_flat, L_flat):
        n = M_flat.shape[0]
        device = M_flat.device
        dtype = M_flat.dtype

        if self.power_K <= 0:
            return torch.ones(n, device=device, dtype=dtype)

        sigma = _power_sigma(M_flat, L_flat, self.power_norm_iters)

        if self.norm_mode == "none":
            return torch.ones(n, device=device, dtype=dtype)

        if self.norm_mode == "std":
            return torch.ones(n, device=device, dtype=dtype) / sigma.clamp_min(self.sigma_floor)

        if self.norm_mode == "rlax":
            # ssn_gamma is kept in fp32 (see flexible_model.load_runtime), so
            # the computation here is fp32 even when sigma is bf16. Cast the
            # output back to dtype so downstream BlockCausalSKAFunction.apply
            # sees a tensor matching the others; gradient still flows through
            # .to() back to the fp32 ssn_gamma.
            gamma = self.gamma_min + (self.gamma_max - self.gamma_min) * torch.sigmoid(self.ssn_gamma)
            return (gamma / sigma.clamp_min(self.sigma_floor)).to(dtype)

        raise ValueError(f"Unknown norm_mode: {self.norm_mode}")

    def forward(self, hidden_states, state=None):
        B, T, _ = hidden_states.shape
        r = self.rank
        H, P = self.H, self.P
        CS = self.chunk_size

        z = self.key_proj(hidden_states).reshape(B, T, H, r)
        zq = self.query_proj(hidden_states).reshape(B, T, H, r)
        v = self.value_proj(hidden_states).reshape(B, T, H, P)

        if state is not None:
            return self._forward_streaming(z, zq, v, hidden_states, state)

        ctx = torch.amp.autocast("cuda", enabled=False) if hidden_states.is_cuda else nullcontext()

        with ctx:
            z_f = z.float()
            zq_f = zq.float()
            v_f = v.float()

            max_norm = z_f.norm(dim=-1, keepdim=True).max(dim=1, keepdim=True)[0].clamp(min=1e-6)
            z_f = z_f / max_norm
            zq_f = zq_f / max_norm

            G_flat, M_flat, C_flat, zq_flat, shapes, _chunks = _compute_chunk_stats_and_cholesky(
                z_f, zq_f, v_f, r, H, P, CS, self.ridge_eps
            )

            L_tmp = torch.linalg.cholesky(G_flat)
            alpha = self._compute_alpha(M_flat, L_tmp)

            y_flat = BlockCausalSKAFunction.apply(G_flat, M_flat, C_flat, zq_flat, alpha, self.power_K)

            B_s, C_s, H_s, P_s, CS_s, T_s, T_pad, pad_len = shapes
            y_hat = y_flat.reshape(B_s, C_s, H_s, CS_s, P_s)
            y_hat = y_hat.permute(0, 1, 3, 2, 4).contiguous()
            y_hat = y_hat.reshape(B_s, T_pad, H_s, P_s)
            if pad_len > 0:
                y_hat = y_hat[:, :T_s]

        # eta is kept in fp32 (see flexible_model.load_runtime), so this
        # multiplication promotes y_hat to fp32. Cast back to hidden_states.dtype
        # so out_proj's bf16 Linear receives matching-dtype input. The .to() is
        # differentiable and gradient still flows back to fp32 eta.
        y_hat = (self.eta * y_hat.to(hidden_states.dtype)).to(hidden_states.dtype)
        return self.out_proj(y_hat.reshape(B, T, H * P))

