"""
warm_init.py -- Initialize SKA projections from teacher attention weights.

Instead of training from random init, we can warm-start SKA's projections
using the teacher's existing Q/K/V/O matrices. This gives SKA a massive
head start since it already starts in roughly the right subspace.

Strategy:
  - SKA key_proj   ← truncated SVD of teacher K projection (d_model → n_heads*rank)
  - SKA query_proj ← truncated SVD of teacher Q projection (d_model → n_heads*rank)  
  - SKA value_proj ← teacher V projection (dimensions match if head_dim matches)
  - SKA out_proj   ← teacher O projection (dimensions match)

For GQA models (n_kv_heads < n_heads), we expand K/V heads before truncation.
"""

import torch
import torch.nn as nn
from typing import Optional
def _get_model_dims(model):
    cfg = model.config
    d_model = cfg.hidden_size
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, 'head_dim', None) or (d_model // n_heads)
    return d_model, n_heads, head_dim

def _get_layers(model):
    if hasattr(model, 'language_model'):
        lm = model.language_model
        if hasattr(lm, 'model') and hasattr(lm.model, 'layers'):
            return lm.model.layers
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers
    if hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        return model.transformer.h
    raise ValueError(f"Cannot find layers in {type(model).__name__}")

def _get_attn_module(layer):
    for name in ['self_attn', 'attention', 'attn']:
        if hasattr(layer, name):
            return getattr(layer, name)
    raise ValueError(f"Cannot find attention in {type(layer).__name__}")


def _truncated_svd_init(W_full: torch.Tensor, target_dim: int) -> torch.Tensor:
    """
    Given weight matrix W_full [out, in], produce a truncated version [target_dim, in]
    that preserves the top singular vectors.
    
    If target_dim >= out, returns W_full padded with zeros.
    If target_dim < out, returns U[:target_dim] @ S[:target_dim] @ Vh[:target_dim]
    reshaped back into [target_dim, in].
    """
    if target_dim >= W_full.shape[0]:
        # Pad if SKA dim is larger
        pad = torch.zeros(target_dim - W_full.shape[0], W_full.shape[1],
                          device=W_full.device, dtype=W_full.dtype)
        return torch.cat([W_full, pad], dim=0)
    
    # Truncated SVD
    W = W_full.float()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    # Reconstruct with top-k singular values
    W_trunc = U[:target_dim, :] * S[:target_dim].unsqueeze(1)
    # Project back: W_trunc @ Vh gives us [target_dim, in]
    # But we want the weight matrix directly, so:
    # The truncated projection is: x → (U_k S_k) (Vh_k x) = W_trunc (Vh_k x)
    # We want a single [target_dim, in] matrix: (U_k S_k) Vh_k
    result = (U[:target_dim, :target_dim] * S[:target_dim].unsqueeze(0)) @ Vh[:target_dim, :]
    return result.to(W_full.dtype)


def _expand_gqa_weight(W_kv: torch.Tensor, n_kv_heads: int, n_heads: int,
                        head_dim: int) -> torch.Tensor:
    """
    Expand GQA K/V weight [n_kv_heads * head_dim, d_model] to full
    [n_heads * head_dim, d_model] by repeating KV head groups.
    """
    if n_kv_heads == n_heads:
        return W_kv
    
    repeat_factor = n_heads // n_kv_heads
    # Reshape to [n_kv_heads, head_dim, d_model]
    W_grouped = W_kv.reshape(n_kv_heads, head_dim, -1)
    # Repeat each group
    W_expanded = W_grouped.repeat_interleave(repeat_factor, dim=0)
    # Reshape back to [n_heads * head_dim, d_model]
    return W_expanded.reshape(n_heads * head_dim, -1)


def warm_init_ska_from_attention(
    teacher_model: nn.Module,
    ska_modules: nn.ModuleDict,
    distill_indices: list,
    rank: int,
    verbose: bool = True,
    attn_dict: Optional[dict] = None,
):
    """
    Initialize SKA module weights from the teacher's attention weights.

    Args:
        teacher_model: The pretrained teacher (used for config/dims)
        ska_modules: Dict of SKA modules keyed by layer index string
        distill_indices: Which layers have SKA
        rank: SKA rank
        verbose: Print initialization stats
        attn_dict: Optional dict {str(idx): attn_module} to use instead of
                   walking the live model layers (needed when surgery has
                   already replaced layer.self_attn with SKAAttention)
    """
    d_model, n_heads, head_dim = _get_model_dims(teacher_model)
    layers = _get_layers(teacher_model) if attn_dict is None else None

    # Detect GQA
    cfg = teacher_model.config
    n_kv_heads = getattr(cfg, 'num_key_value_heads', n_heads)
    is_gqa = (n_kv_heads != n_heads)

    if verbose:
        print(f"Warm-starting SKA from attention weights:")
        print(f"  d_model={d_model}, n_heads={n_heads}, head_dim={head_dim}")
        print(f"  n_kv_heads={n_kv_heads}, GQA={'yes' if is_gqa else 'no'}")
        print(f"  SKA rank={rank}, target key/query dim={n_heads * rank}")

    for idx in distill_indices:
        if attn_dict is not None:
            attn = attn_dict.get(str(idx))
            if attn is None:
                if verbose:
                    print(f"  Layer {idx}: not found in attn_dict, skipping")
                continue
        else:
            attn = _get_attn_module(layers[idx])
        ska = ska_modules[str(idx)]
        
        # ---- Extract attention weight matrices ----
        # Different architectures store Q/K/V differently
        W_q, W_k, W_v, W_o = _extract_qkvo(attn, d_model, n_heads, n_kv_heads, head_dim)
        
        if W_q is None:
            if verbose:
                print(f"  Layer {idx}: Could not extract attention weights, using random init")
            continue
        
        # ---- Expand GQA if needed ----
        if is_gqa:
            W_k = _expand_gqa_weight(W_k, n_kv_heads, n_heads, head_dim)
            W_v = _expand_gqa_weight(W_v, n_kv_heads, n_heads, head_dim)
        
        # ---- Initialize SKA projections ----
        ska_key_dim = n_heads * rank    # [n_heads * rank, d_model]
        ska_query_dim = n_heads * rank
        ska_value_dim = n_heads * head_dim  # [n_heads * head_dim, d_model]
        
        # Key projection: truncated SVD of K weights
        with torch.no_grad():
            W_k_init = _truncated_svd_init(W_k, ska_key_dim)
            ska.key_proj.weight.copy_(W_k_init)
            
            # Query projection: truncated SVD of Q weights
            W_q_init = _truncated_svd_init(W_q, ska_query_dim)
            ska.query_proj.weight.copy_(W_q_init)
            
            # Value projection: direct copy (dims should match)
            if W_v.shape == ska.value_proj.weight.shape:
                ska.value_proj.weight.copy_(W_v)
            else:
                W_v_init = _truncated_svd_init(W_v, ska_value_dim)
                ska.value_proj.weight.copy_(W_v_init)
            
            # Output projection: direct copy
            if W_o.shape == ska.out_proj.weight.shape:
                ska.out_proj.weight.copy_(W_o)
            else:
                # Transpose and truncate if needed
                W_o_init = _truncated_svd_init(W_o, d_model)
                ska.out_proj.weight.copy_(W_o_init)
        
        if verbose:
            # Measure how much of the original weight's energy we captured
            k_energy = _captured_energy(W_k, W_k_init)
            q_energy = _captured_energy(W_q, W_q_init)
            print(f"  Layer {idx}: K energy={k_energy:.1%}, Q energy={q_energy:.1%}")
    
    if verbose:
        print("  Warm initialization complete.")


def _extract_qkvo(attn, d_model, n_heads, n_kv_heads, head_dim):
    """
    Extract Q, K, V, O weight matrices from various attention implementations.
    Returns (W_q, W_k, W_v, W_o) or (None, None, None, None) if not found.
    """
    # Pattern 1: Separate q_proj, k_proj, v_proj, o_proj (Qwen2, LLaMA, Mistral)
    if hasattr(attn, 'q_proj') and hasattr(attn, 'k_proj'):
        return (
            attn.q_proj.weight.data.clone(),
            attn.k_proj.weight.data.clone(),
            attn.v_proj.weight.data.clone(),
            attn.o_proj.weight.data.clone(),
        )
    
    # Pattern 2: Fused QKV (qkv_proj or query_key_value)
    if hasattr(attn, 'qkv_proj'):
        W_qkv = attn.qkv_proj.weight.data.clone()
        q_dim = n_heads * head_dim
        k_dim = n_kv_heads * head_dim
        v_dim = n_kv_heads * head_dim
        W_q = W_qkv[:q_dim]
        W_k = W_qkv[q_dim:q_dim + k_dim]
        W_v = W_qkv[q_dim + k_dim:q_dim + k_dim + v_dim]
        W_o = attn.o_proj.weight.data.clone() if hasattr(attn, 'o_proj') else \
              attn.out_proj.weight.data.clone() if hasattr(attn, 'out_proj') else None
        if W_o is None:
            return None, None, None, None
        return W_q, W_k, W_v, W_o
    
    # Pattern 3: Combined qkv (some GPT-style models)
    if hasattr(attn, 'c_attn'):
        W_qkv = attn.c_attn.weight.data.clone()
        dim = n_heads * head_dim
        W_q = W_qkv[:, :dim].T  # GPT-2 style: [in, 3*out]
        W_k = W_qkv[:, dim:2*dim].T
        W_v = W_qkv[:, 2*dim:3*dim].T
        W_o = attn.c_proj.weight.data.clone().T if hasattr(attn, 'c_proj') else None
        if W_o is None:
            return None, None, None, None
        return W_q, W_k, W_v, W_o
    
    # Pattern 4: W_pack (some DeepSeek models)
    if hasattr(attn, 'W_pack'):
        W_qkv = attn.W_pack.weight.data.clone()
        q_dim = n_heads * head_dim
        k_dim = n_kv_heads * head_dim
        v_dim = n_kv_heads * head_dim
        W_q = W_qkv[:q_dim]
        W_k = W_qkv[q_dim:q_dim + k_dim]
        W_v = W_qkv[q_dim + k_dim:]
        W_o = attn.o_proj.weight.data.clone() if hasattr(attn, 'o_proj') else None
        if W_o is None:
            return None, None, None, None
        return W_q, W_k, W_v, W_o

    return None, None, None, None


def _captured_energy(W_full: torch.Tensor, W_trunc: torch.Tensor) -> float:
    """Fraction of Frobenius norm energy captured by truncation."""
    full_norm = W_full.float().norm().item()
    if full_norm < 1e-8:
        return 1.0
    trunc_norm = W_trunc.float().norm().item()
    return min(trunc_norm / full_norm, 1.0)
