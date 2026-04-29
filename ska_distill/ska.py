"""
ska.py -- Structured Kernel Attention for distillation into pretrained transformers.

Adapted from koopman-180m. This version is self-contained (PyTorch-only backend
by default, optional Triton) and designed to match the interface of HuggingFace
attention layers: hidden_states in, hidden_states out.
"""

import math
import torch
import torch.nn as nn
from contextlib import nullcontext

# ============================================================================
# Backend detection
# ============================================================================

_TRITON_AVAILABLE = False
try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except ImportError:
    pass


# ============================================================================
# Shared utilities
# ============================================================================

def _spectral_normalize_power_iter(A, n_iters=6):
    """
    Spectral normalization via power iteration (straight-through estimator).
    Batched over leading dims.
    """
    v = torch.ones(*A.shape[:-1], 1, device=A.device, dtype=A.dtype) / math.sqrt(A.shape[-1])
    with torch.no_grad():
        for _ in range(n_iters):
            Av = A @ v
            u = Av / Av.norm(dim=-2, keepdim=True).clamp(min=1e-8)
            Atu = A.transpose(-1, -2) @ u
            v = Atu / Atu.norm(dim=-2, keepdim=True).clamp(min=1e-8)
        sigma_max = (A @ v).norm(dim=-2, keepdim=False).squeeze(-1)
    scale = torch.clamp(sigma_max, min=1.0).unsqueeze(-1).unsqueeze(-1)
    return A / scale, sigma_max


def _power_spectral_filter(A_w, w_q, power_K=4):
    """Apply A_w^power_K @ w_q by iterating on w_q."""
    result = w_q
    for _ in range(power_K):
        result = A_w @ result
    return result


# ============================================================================
# Shared: batched statistics + cumsum + cholesky
# ============================================================================

def _compute_chunk_stats_and_cholesky(z_f, zq_f, v_f, r, H, P, CS, ridge_eps):
    """
    Shared prefix:
      1. Pad + reshape into chunks
      2. Per-chunk statistics (parallel einsums)
      3. Exclusive prefix sum (causal)
      4. Batched cholesky_ex
    """
    B, T = z_f.shape[:2]
    device = z_f.device
    dtype = z_f.dtype

    n_chunks = (T + CS - 1) // CS
    T_padded = n_chunks * CS
    pad_len = T_padded - T

    if pad_len > 0:
        z_f = torch.nn.functional.pad(z_f, (0, 0, 0, 0, 0, pad_len))
        zq_f = torch.nn.functional.pad(zq_f, (0, 0, 0, 0, 0, pad_len))
        v_f = torch.nn.functional.pad(v_f, (0, 0, 0, 0, 0, pad_len))

    C = n_chunks
    z_c = z_f.reshape(B, C, CS, H, r)
    zq_c = zq_f.reshape(B, C, CS, H, r)
    v_c = v_f.reshape(B, C, CS, H, P)

    # Per-chunk statistics
    G_chunks = torch.einsum('bcthr,bcths->bchrs', z_c, z_c)
    M_chunks = torch.einsum('bcthr,bcths->bchrs', z_c[:, :, 1:], z_c[:, :, :-1])
    C_chunks = torch.einsum('bcthp,bcthr->bchpr', v_c, z_c)

    # Cross-chunk boundary transitions
    if C > 1:
        M_boundary = torch.einsum('bchr,bchs->bchrs',
                                  z_c[:, 1:, 0], z_c[:, :-1, -1])

    # Exclusive prefix sum
    eye_r = torch.eye(r, device=device, dtype=dtype)

    G_cumsum = torch.cumsum(G_chunks, dim=1)
    G_excl = torch.zeros_like(G_cumsum)
    G_excl[:, 1:] = G_cumsum[:, :-1]
    G_excl = G_excl + ridge_eps * eye_r

    M_cumsum = torch.cumsum(M_chunks, dim=1)
    M_excl = torch.zeros_like(M_cumsum)
    M_excl[:, 1:] = M_cumsum[:, :-1]

    if C > 1:
        M_bnd_full = torch.zeros(B, C, H, r, r, device=device, dtype=dtype)
        M_bnd_full[:, 1:] = M_boundary
        M_bnd_inclusive = torch.cumsum(M_bnd_full, dim=1)
        M_excl = M_excl + M_bnd_inclusive

    C_cumsum = torch.cumsum(C_chunks, dim=1)
    C_excl = torch.zeros_like(C_cumsum)
    C_excl[:, 1:] = C_cumsum[:, :-1]

    # Batched Cholesky
    BCH = B * C * H
    G_flat = G_excl.reshape(BCH, r, r)
    G_flat = 0.5 * (G_flat + G_flat.transpose(-1, -2))

    L_flat, info = torch.linalg.cholesky_ex(G_flat)
    G_jittered = G_flat + 1e-4 * eye_r.unsqueeze(0)
    L_jittered, _ = torch.linalg.cholesky_ex(G_jittered)
    needs_fix = (info > 0).unsqueeze(-1).unsqueeze(-1)
    L_flat = torch.where(needs_fix, L_jittered, L_flat)

    M_flat = M_excl.reshape(BCH, r, r)
    C_flat = C_excl.reshape(BCH, P, r)
    zq_flat = zq_c.permute(0, 1, 3, 4, 2).reshape(BCH, r, CS)

    return L_flat, M_flat, C_flat, zq_flat, (B, C, H, P, CS, T, T_padded, pad_len), (z_c, zq_c, v_c)


def _intra_chunk_causal_attention(z_c, zq_c, v_c, shapes):
    """
    Causal dot-product attention WITHIN each chunk.

    This lets tokens attend to earlier tokens in the same chunk,
    which the cross-chunk Koopman operator cannot do (it only uses
    statistics from PREVIOUS chunks).

    Without this, tokens are blind to their nearest 0 to chunk_size-1
    neighbors, causing a massive information gap.

    At inference time (sequential token-by-token), this isn't needed
    because the streaming kernel processes one token at a time and
    the operator always includes all prior tokens.

    Args:
        z_c:  [B, C, CS, H, r]   chunked keys (normalized)
        zq_c: [B, C, CS, H, r]   chunked queries (normalized)
        v_c:  [B, C, CS, H, P]   chunked values
        shapes: tuple of (B, C, H, P, CS, T, T_padded, pad_len)

    Returns:
        y_intra: [B, T, H, P]  intra-chunk attention output
    """
    B, C, H, P, CS, T, T_padded, pad_len = shapes

    # Reshape for attention: [B*C, H, CS, dim]
    BC = B * C
    q = zq_c.reshape(BC, CS, H, -1).permute(0, 2, 1, 3)  # [BC, H, CS, r]
    k = z_c.reshape(BC, CS, H, -1).permute(0, 2, 1, 3)    # [BC, H, CS, r]
    v = v_c.reshape(BC, CS, H, -1).permute(0, 2, 1, 3)    # [BC, H, CS, P]

    r = q.shape[-1]
    scale = 1.0 / math.sqrt(r)

    # Compute attention scores: [BC, H, CS, CS]
    attn = torch.matmul(q, k.transpose(-1, -2)) * scale

    # Causal mask: lower triangular (each token sees itself and earlier tokens)
    causal_mask = torch.triu(
        torch.full((CS, CS), float('-inf'), device=q.device, dtype=q.dtype),
        diagonal=1,
    )
    attn = attn + causal_mask

    attn = torch.softmax(attn, dim=-1)

    # Apply attention to values: [BC, H, CS, P]
    y = torch.matmul(attn, v)

    # Reshape back: [B, T, H, P]
    y = y.permute(0, 2, 1, 3).reshape(B, C, CS, H, P)
    y = y.reshape(B, T_padded, H, P)
    if pad_len > 0:
        y = y[:, :T]
    return y


def _post_cholesky_pytorch(L_flat, M_flat, C_flat, zq_flat, ssn_gamma,
                           power_K, shapes, z_c=None, zq_c=None, v_c=None,
                           intra_weight=0.5):
    """Post-Cholesky operations using batched PyTorch calls.

    If z_c, zq_c, v_c are provided, also computes intra-chunk causal
    attention and combines with the cross-chunk Koopman output:
        y = (1 - intra_weight) * y_koopman + intra_weight * y_intra
    """
    B, C, H, P, CS, T, T_padded, pad_len = shapes

    # Cross-chunk Koopman retrieval (existing code)
    # Whitened Koopman operator: A_w = L^{-1} M L^{-T}
    Z = torch.linalg.solve_triangular(L_flat, M_flat, upper=False)
    A_w = torch.linalg.solve_triangular(L_flat, Z.mT, upper=False).mT
    A_w, _ = _spectral_normalize_power_iter(A_w)
    gamma_safe = torch.clamp(ssn_gamma, min=1.0, max=1.5)
    A_w = A_w * gamma_safe

    Bv_T = torch.cholesky_solve(C_flat.transpose(-1, -2), L_flat)
    B_v = Bv_T.transpose(-1, -2)

    w_q = torch.linalg.solve_triangular(L_flat, zq_flat, upper=False)

    w_f = _power_spectral_filter(A_w, w_q, power_K)
    z_out = L_flat @ w_f
    y_flat = B_v @ z_out

    y_koopman = y_flat.reshape(B, C, H, P, CS).permute(0, 1, 4, 2, 3)
    y_koopman = y_koopman.reshape(B, T_padded, H, P)
    if pad_len > 0:
        y_koopman = y_koopman[:, :T]

    # Intra-chunk causal attention
    if z_c is not None and zq_c is not None and v_c is not None:
        y_intra = _intra_chunk_causal_attention(z_c, zq_c, v_c, shapes)
        y_hat = (1.0 - intra_weight) * y_koopman + intra_weight * y_intra
    else:
        y_hat = y_koopman

    return y_hat


# ============================================================================
# SKA Module
# ============================================================================

class SKAModule(nn.Module):
    """
    Structured Kernel Attention -- drop-in replacement for transformer attention.

    Takes hidden_states [B, T, d_model], returns [B, T, d_model].
    """
    def __init__(self, d_model, n_heads, rank=48, head_dim=None,
                 ridge_eps=1e-3, scale=1.5, power_K=4, chunk_size=64,
                 backend='auto'):
        super().__init__()
        self.rank = rank
        self.ridge_eps = ridge_eps
        self.power_K = power_K
        self.H = n_heads
        self.P = head_dim or (d_model // n_heads)
        self.d_model = d_model
        self.chunk_size = chunk_size

        if backend == 'auto':
            self.backend = 'triton' if _TRITON_AVAILABLE else 'pytorch'
        else:
            self.backend = backend

        self.key_proj = nn.Linear(d_model, n_heads * rank, bias=False)
        self.query_proj = nn.Linear(d_model, n_heads * rank, bias=False)
        self.value_proj = nn.Linear(d_model, n_heads * self.P, bias=False)
        self.out_proj = nn.Linear(n_heads * self.P, d_model, bias=False)

        nn.init.orthogonal_(self.key_proj.weight)
        nn.init.orthogonal_(self.query_proj.weight)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.zeros_(self.out_proj.weight)

        self.eta = nn.Parameter(torch.tensor(scale))
        self.ssn_gamma = nn.Parameter(torch.tensor(1.0))

    def forward(self, hidden_states):
        B, T, _ = hidden_states.shape
        r = self.rank
        H, P = self.H, self.P
        CS = self.chunk_size

        z = self.key_proj(hidden_states).reshape(B, T, H, r)
        zq = self.query_proj(hidden_states).reshape(B, T, H, r)
        v = self.value_proj(hidden_states).reshape(B, T, H, P)

        ctx = torch.amp.autocast('cuda', enabled=False) if hidden_states.is_cuda \
              else nullcontext()

        with ctx:
            z_f = z.float()
            zq_f = zq.float()
            v_f = v.float()

            max_norm = z_f.norm(dim=-1, keepdim=True).max(dim=1, keepdim=True)[0].clamp(min=1e-6)
            z_f = z_f / max_norm
            zq_f = zq_f / max_norm

            L_flat, M_flat, C_flat, zq_flat, shapes, chunks = \
                _compute_chunk_stats_and_cholesky(
                    z_f, zq_f, v_f, r, H, P, CS, self.ridge_eps)
            z_c, zq_c, v_c = chunks

            y_hat = _post_cholesky_pytorch(
                L_flat, M_flat, C_flat, zq_flat,
                self.ssn_gamma, self.power_K, shapes,
                z_c=z_c, zq_c=zq_c, v_c=v_c)

        y_hat = self.eta * y_hat.to(hidden_states.dtype)
        output = self.out_proj(y_hat.reshape(B, T, H * P))
        return output

    def extra_repr(self):
        return (f'd_model={self.d_model}, n_heads={self.H}, rank={self.rank}, '
                f'chunk_size={self.chunk_size}, backend={self.backend}')
