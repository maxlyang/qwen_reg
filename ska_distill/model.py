"""
model.py -- Replace full-attention layers with SKA in Qwen3.5 (or any transformer).

Handles Qwen3.5's hybrid architecture:
  32 layers = 8 × (3 × [Gated DeltaNet → FFN] → 1 × [Gated Attention → FFN])
  Full attention at indices: 3, 7, 11, 15, 19, 23, 27, 31

Only the 8 full-attention layers are replaced with SKA.
Frozen copies of the original attention modules are kept for KD loss.
"""

import copy
import torch
import torch.nn as nn
from typing import List, Optional, Tuple, Dict
from ska_distill.ska import SKAModule



# ============================================================================
# Architecture detection
# ============================================================================

def _get_layers(model) -> nn.ModuleList:
    """Find transformer layers in any supported architecture."""
    # Multimodal: model.language_model.model.layers
    if hasattr(model, 'language_model'):
        lm = model.language_model
        if hasattr(lm, 'model') and hasattr(lm.model, 'layers'):
            return lm.model.layers
    # Standard: model.model.layers
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers
    # GPT-style
    if hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        return model.transformer.h
    raise ValueError(f"Cannot find layers in {type(model).__name__}")


def _get_attn_dims(model) -> Tuple[int, int, int]:
    """Return (d_model, n_q_heads, head_dim) for the FULL ATTENTION layers."""
    cfg = model.config
    d_model = cfg.hidden_size

    # Qwen3.5: attention head_dim differs from DeltaNet head_dim
    # The config may have attention_head_dim or we infer from num_attention_heads
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, 'head_dim', None)

    # Qwen3.5-9B: num_attention_heads=16 (Q heads for full attn), head_dim=256
    # Fallback for standard models
    if head_dim is None:
        head_dim = d_model // n_heads

    return d_model, n_heads, head_dim


def _find_full_attention_indices(model) -> List[int]:
    """
    Auto-detect which layers are full attention vs linear attention.

    For Qwen3.5: checks config.layer_types or config.full_attention_interval,
    or inspects layers for 'self_attn' vs 'linear_attn' attributes.
    For standard transformers: all layers are full attention.
    """
    cfg = model.config
    layers = _get_layers(model)
    n_layers = len(layers)

    # Method 1: config.layer_types (explicit list like ["linear", "linear", "linear", "full_attention", ...])
    layer_types = getattr(cfg, 'layer_types', None)
    if layer_types is not None:
        indices = [i for i, t in enumerate(layer_types) if t == 'full_attention' or (t.endswith('attention') and 'linear' not in t)]
        if indices:
            return indices

    # Method 2: config.full_attention_interval (e.g., 4 means every 4th layer)
    interval = getattr(cfg, 'full_attention_interval', None)
    if interval is not None:
        # Convention: layers at (interval-1), (2*interval-1), ... are full attention
        # i.e., indices 3, 7, 11, 15, ... for interval=4
        return [i for i in range(n_layers) if (i + 1) % interval == 0]

    # Method 3: inspect layer attributes
    # Qwen3.5 layers have either 'self_attn' (full) or 'linear_attn' (DeltaNet)
    attn_indices = []
    has_linear = False
    for i, layer in enumerate(layers):
        if hasattr(layer, 'self_attn') and not hasattr(layer, 'linear_attn'):
            attn_indices.append(i)
        elif hasattr(layer, 'self_attn') and hasattr(layer, 'linear_attn'):
            # Both present — check which is the primary sequence mixer
            # In Qwen3.5, full-attn layers have self_attn, DeltaNet layers have linear_attn
            attn_indices.append(i)
        elif hasattr(layer, 'linear_attn'):
            has_linear = True

    if has_linear and attn_indices:
        # Hybrid model — only return the full-attention layers
        return attn_indices

    # Method 4: fallback — all layers have attention (standard transformer)
    attn_indices = []
    for i, layer in enumerate(layers):
        for name in ['self_attn', 'attention', 'attn']:
            if hasattr(layer, name):
                attn_indices.append(i)
                break
    return attn_indices


def _find_attn_name(layer) -> Optional[str]:
    """Return the attention sub-module name in a layer."""
    for name in ['self_attn', 'attention', 'attn']:
        if hasattr(layer, name):
            return name
    return None


def _find_attn_norm(layer) -> Optional[nn.Module]:
    """Return the pre-attention layernorm."""
    for name in ['input_layernorm', 'ln_1', 'norm1', 'attention_norm']:
        if hasattr(layer, name):
            return getattr(layer, name)
    return None


# ============================================================================
# SKA drop-in replacement
# ============================================================================

class SKAAttention(nn.Module):
    """Drop-in for HF attention. Accepts all kwargs, ignores everything except hidden_states."""
    def __init__(self, ska: SKAModule):
        super().__init__()
        self.ska = ska

    def forward(self, hidden_states, **kwargs):
        return (self.ska(hidden_states), None)


# ============================================================================
# Main model builder
# ============================================================================

class SKAModel(nn.Module):
    """
    Wraps a pretrained model with SKA replacing full-attention layers.
    Keeps frozen attention copies for knowledge distillation.

    During training forward:
      1. Model runs with SKA in the attention slots → LM loss
      2. Frozen attention runs on the same inputs → KD targets
      3. Total loss = lm_weight * LM_loss + kd_weight * KD_loss

    During eval/inference:
      Just runs the model normally (SKA in place of attention).
    """

    def __init__(self, base_model: nn.Module, config, ska_cls=SKAModule, ska_kwargs=None, skip_warm_init=False):
        super().__init__()
        self.config = config
        self.base_model = base_model
        self.ska_cls = ska_cls
        self.ska_kwargs = ska_kwargs or {}

        d_model, n_heads, head_dim = _get_attn_dims(base_model)
        layers = _get_layers(base_model)

        # Auto-detect or use explicit layer list
        if config.replace_layers is not None:
            self.replace_indices = config.replace_layers
        else:
            self.replace_indices = _find_full_attention_indices(base_model)

        print(f"Model: {type(base_model).__name__}")
        print(f"  {len(layers)} layers, d_model={d_model}, n_heads={n_heads}, head_dim={head_dim}")
        print(f"  Full-attention layers: {self.replace_indices}")
        print(f"  Replacing {len(self.replace_indices)}/{len(layers)} layers with SKA")

        # ---- Create SKA modules ----
        self.ska_modules = nn.ModuleDict()
        for idx in self.replace_indices:
            ska = ska_cls(
                d_model=d_model,
                n_heads=n_heads,
                rank=config.ska_rank,
                head_dim=head_dim,
                ridge_eps=config.ska_ridge_eps,
                scale=config.ska_scale,
                power_K=config.ska_power_K,
                chunk_size=config.ska_chunk_size,
                backend=config.ska_backend,
                **self.ska_kwargs,
            )
            self.ska_modules[str(idx)] = ska

        # ---- Clone frozen attention for KD ----
        self.frozen_attns = nn.ModuleDict()
        for idx in self.replace_indices:
            layer = layers[idx]
            attn_name = _find_attn_name(layer)
            if attn_name:
                frozen = copy.deepcopy(getattr(layer, attn_name))
                for p in frozen.parameters():
                    p.requires_grad = False
                self.frozen_attns[str(idx)] = frozen

        # ---- Warm-init SKA from attention weights ----
        if not skip_warm_init:
            print("Warm-initializing SKA from attention weights...")
            (__import__("ska_distill.warm_init", fromlist=["warm_init_ska_from_attention"]).warm_init_ska_from_attention)(
                base_model, self.ska_modules, self.replace_indices,
                rank=config.ska_rank, verbose=True,
            )

        # ---- Cast SKA to model dtype ----
        model_dtype = next(base_model.parameters()).dtype
        self.ska_modules = self.ska_modules.to(model_dtype)
        self.frozen_attns = self.frozen_attns.to(model_dtype)

        model_dtype = next(base_model.parameters()).dtype
        self.ska_modules = self.ska_modules.to(model_dtype)
        self.frozen_attns = self.frozen_attns.to(model_dtype)

        # ---- Replace attention with SKA ----
        for idx in self.replace_indices:
            layer = layers[idx]
            attn_name = _find_attn_name(layer)
            if attn_name:
                old_attn = getattr(layer, attn_name)
                setattr(layer, attn_name, SKAAttention(self.ska_modules[str(idx)]))
                del old_attn

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ---- Hooks for capturing SKA inputs (needed for KD) ----
        self._ska_inputs: Dict[int, torch.Tensor] = {}
        self._hooks = []
        for idx in self.replace_indices:
            layer = layers[idx]
            norm = _find_attn_norm(layer)
            if norm is not None:
                def make_hook(layer_idx):
                    def hook(module, args, output):
                        self._ska_inputs[layer_idx] = output.detach()
                    return hook
                h = norm.register_forward_hook(make_hook(idx))
                self._hooks.append(h)

        # ---- Configure trainability ----
        self._configure_trainability(config)

        # ---- Summary ----
        total_p = sum(p.numel() for p in self.parameters())
        train_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        ska_p = sum(p.numel() for p in self.ska_modules.parameters())
        frozen_p = sum(p.numel() for p in self.frozen_attns.parameters())
        print(f"\nParameter summary:")
        print(f"  Total:          {total_p:,} ({total_p/1e9:.2f}B)")
        print(f"  SKA:            {ska_p:,} ({ska_p/1e6:.1f}M)")
        print(f"  Frozen attn:    {frozen_p:,} ({frozen_p/1e6:.1f}M) [for KD, not trained]")
        print(f"  Trainable:      {train_p:,} ({train_p/1e6:.1f}M, {100*train_p/total_p:.1f}%)")

    def _configure_trainability(self, config):
        # Freeze everything first
        for p in self.parameters():
            p.requires_grad = False

        # Frozen attns stay frozen always
        for p in self.frozen_attns.parameters():
            p.requires_grad = False

        mode = config.train_mode
        if mode == "ska_only":
            for p in self.ska_modules.parameters():
                p.requires_grad = True
        elif mode == "ska_and_norms":
            for p in self.ska_modules.parameters():
                p.requires_grad = True
            for name, p in self.base_model.named_parameters():
                if 'norm' in name.lower() or 'layernorm' in name.lower():
                    p.requires_grad = True
        elif mode == "full":
            for p in self.base_model.parameters():
                p.requires_grad = True
            for p in self.ska_modules.parameters():
                p.requires_grad = True
            # Frozen attns remain frozen
            for p in self.frozen_attns.parameters():
                p.requires_grad = False
        else:
            raise ValueError(f"Unknown train_mode: {mode}")

        print(f"  Train mode: {mode}")

    def forward(self, input_ids, labels=None, attention_mask=None, **kwargs):
        """
        Forward pass with optional KD loss computation.

        Returns dict with 'loss', 'lm_loss', 'kd_loss', 'logits'.
        """
        self._ska_inputs.clear()

        # Forward through model (SKA is in the attention slots)
        outputs = self.base_model(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
            **kwargs,
        )

        lm_loss = outputs.loss if hasattr(outputs, 'loss') else outputs.get('loss')
        logits = outputs.logits if hasattr(outputs, 'logits') else outputs.get('logits')

        # Compute KD loss if we have frozen attention references
        kd_loss = torch.tensor(0.0, device=input_ids.device)
        if self.training and self.config.kd_weight > 0 and self.frozen_attns:
            kd_losses = []
            for idx in self.replace_indices:
                key = str(idx)
                if idx not in self._ska_inputs or key not in self.frozen_attns:
                    continue

                ska_input = self._ska_inputs[idx]  # [B, T, d_model]
                ska_mod = self.ska_modules[key]
                frozen_attn = self.frozen_attns[key]

                # SKA output on this input
                ska_out = ska_mod(ska_input)

                # Frozen attention output on same input
                with torch.no_grad():
                    B, T, _ = ska_input.shape
                    pos_ids = torch.arange(T, device=ska_input.device).unsqueeze(0).expand(B, -1)
                    # Build causal mask
                    causal_mask = torch.triu(torch.full((T, T), float('-inf'), device=ska_input.device), diagonal=1)
                    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]
                    # Compute rotary embeddings from the base model
                    try:
                        cos, sin = self.base_model.model.rotary_emb(ska_input, position_ids=pos_ids)
                        position_embeddings = (cos, sin)
                    except Exception:
                        position_embeddings = None
                    if position_embeddings is not None:
                        frozen_out = frozen_attn(ska_input, position_embeddings=position_embeddings, attention_mask=causal_mask)
                    else:
                        frozen_out = frozen_attn(ska_input, attention_mask=causal_mask)
                    if isinstance(frozen_out, tuple):
                        frozen_out = frozen_out[0]

                kd_losses.append(
                    torch.nn.functional.mse_loss(ska_out, frozen_out.detach())
                )

            if kd_losses:
                kd_loss = sum(kd_losses) / len(kd_losses)

        # Combined loss
        total_loss = self.config.lm_weight * lm_loss + self.config.kd_weight * kd_loss

        return {
            'loss': total_loss,
            'lm_loss': lm_loss.item() if torch.is_tensor(lm_loss) else lm_loss,
            'kd_loss': kd_loss.item() if torch.is_tensor(kd_loss) else kd_loss,
            'logits': logits,
        }

    @torch.no_grad()
    def generate(self, *args, **kwargs):
        return self.base_model.generate(*args, **kwargs)

    def get_cached_ska_inputs(self):
        """Return detached residual-stream inputs captured ahead of each SKA layer."""
        return dict(self._ska_inputs)

    def remove_frozen_attns(self):
        """Drop frozen attention copies to free memory (after training)."""
        self.frozen_attns = nn.ModuleDict()
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Removed frozen attention modules and hooks.")


# ============================================================================
# Save / Load
# ============================================================================

def save_ska_checkpoint(ska_model: SKAModel, path: str):
    """Save SKA weights + metadata."""
    import os, json
    os.makedirs(path, exist_ok=True)

    ska_state = {k: v.cpu() for k, v in ska_model.ska_modules.state_dict().items()}
    torch.save(ska_state, os.path.join(path, "ska_weights.pt"))

    # Also save trained norms if applicable
    if ska_model.config.train_mode in ("ska_and_norms", "full"):
        norm_state = {}
        for name, p in ska_model.base_model.named_parameters():
            if p.requires_grad and 'norm' in name.lower():
                norm_state[name] = p.cpu()
        if norm_state:
            torch.save(norm_state, os.path.join(path, "trained_norms.pt"))

    cfg = ska_model.config
    info = {
        "model_name": cfg.model_name,
        "replace_indices": ska_model.replace_indices,
        "ska_rank": cfg.ska_rank,
        "ska_chunk_size": cfg.ska_chunk_size,
        "ska_power_K": cfg.ska_power_K,
        "ska_ridge_eps": cfg.ska_ridge_eps,
        "ska_scale": cfg.ska_scale,
        "train_mode": cfg.train_mode,
    }
    with open(os.path.join(path, "ska_config.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"Saved checkpoint to {path}")
