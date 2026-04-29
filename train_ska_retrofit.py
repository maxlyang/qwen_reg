#!/usr/bin/env python3
"""
train_ska_retrofit.py — Teacher-blended SKA retrofit for Qwen3.5-9B

Follows the paper's approach: introduce SKA as a controlled perturbation,
train it to mimic attention via distillation, then anneal attention away.

At inference: attention removed, pure SKA, zero KV cache.
During training: both paths active, blended by rho schedule.

Stages:
  0: Sanity check — rho=0, verify PPL matches base Qwen
  1: Distillation — train SKA to mimic attention output (rho=0)
  2: Blended — mix in retrieval data, increase rho (0 → 0.5)
  3: Anneal — rho (0.5 → 1.0), SKA takes over fully
  4: Remove attention, verify pure-SKA PPL

Key architecture:
  y = (1 - rho) * attention(h) + rho * (o_proj(SKA(h) * sigmoid(gate(h))))

Gate and o_proj initialized from Qwen's original attention weights.
SKA output projection zero-initialized for near-identity start.

Usage:
    python train_ska_retrofit.py --output_dir ./ska-retrofit --stage 0
    python train_ska_retrofit.py --output_dir ./ska-retrofit --stage 1
    python train_ska_retrofit.py --output_dir ./ska-retrofit --stage 2 \
        --checkpoint ./ska-retrofit/stage1_final
    python train_ska_retrofit.py --output_dir ./ska-retrofit --stage 3 \
        --checkpoint ./ska-retrofit/stage2_final
"""

import os
import sys
import math
import argparse
import random
import time
import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import get_cosine_schedule_with_warmup


# ============================================================================
# Verify operator fix
# ============================================================================

def verify_operator():
    ska_path = os.path.join(os.path.dirname(__file__), "ska_distill", "ska.py")
    if not os.path.exists(ska_path):
        print("WARNING: Cannot find ska_distill/ska.py")
        return
    with open(ska_path) as f:
        code = f.read()
    if "cholesky_solve(M_flat" in code:
        old = (
            "    Aw_T = torch.cholesky_solve(M_flat.transpose(-1, -2), L_flat)\n"
            "    A_w = Aw_T.transpose(-1, -2)"
        )
        new = (
            "    # Whitened Koopman: A_w = L^{-1} M L^{-T}\n"
            "    Z = torch.linalg.solve_triangular(L_flat, M_flat, upper=False)\n"
            "    A_w = torch.linalg.solve_triangular(L_flat, Z.mT, upper=False).mT"
        )
        if old in code:
            code = code.replace(old, new)
            with open(ska_path, "w") as f:
                f.write(code)
            print("Fixed: A_w = L^{-1} M L^{-T}")
    else:
        print("OK: operator verified")


# ============================================================================
# Teacher-blended SKA wrapper
# ============================================================================

class QwenSKARetrofitWrapper(torch.nn.Module):
    """
    Teacher-blended wrapper for replacing Qwen3.5 gated attention with SKA.

    y = (1 - rho) * y_attn + rho * y_ska

    where y_ska = o_proj(SKA(h) * sigmoid(gate_proj(h)))

    Gate and o_proj are initialized from Qwen's original attention weights.
    rho is a buffer (not learned — controlled by training schedule).
    """

    def __init__(self, orig_attn, ska_module, rho_init=0.0):
        super().__init__()
        self.orig_attn = orig_attn
        self.ska = ska_module
        self.register_buffer("rho", torch.tensor(float(rho_init)))

        # Extract gate from Qwen's q_proj (second half)
        # Qwen3.5 q_proj outputs [query, gate] concatenated
        q_weight = orig_attn.q_proj.weight.data
        q_out = q_weight.shape[0]
        half = q_out // 2
        d_in = orig_attn.q_proj.in_features

        self.gate_proj = torch.nn.Linear(d_in, half, bias=False)
        self.gate_proj.weight.data.copy_(q_weight[half:].clone())
        # Move to same device/dtype as original attention
        device = orig_attn.q_proj.weight.device
        dtype = orig_attn.q_proj.weight.dtype
        self.gate_proj = self.gate_proj.to(device=device, dtype=dtype)

        # No separate o_proj — SKA already has out_proj mapping to d_model.
        # SKA path: gate(h) * SKA(h), where SKA(h) is already [B, T, d_model].
        # This avoids double projection.

        # For distillation loss access
        self.last_distill = None

    def set_rho(self, new_rho):
        self.rho.fill_(new_rho)

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, position_embeddings=None, **kwargs):
        rho_val = self.rho.item()

        # --- Teacher path (original attention) ---
        # NOTE: no torch.no_grad() here — it conflicts with gradient
        # checkpointing. Teacher weights are frozen (requires_grad=False),
        # so no gradients flow through them anyway.
        if rho_val < 1.0:
            attn_result = self.orig_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            if isinstance(attn_result, tuple):
                y_attn = attn_result[0]
            else:
                y_attn = attn_result
        else:
            y_attn = None

        # --- SKA path ---
        y_core = self.ska(hidden_states)  # [B, T, d_model] (includes SKA's out_proj)

        # Apply Qwen-style gating: sigmoid(gate) * SKA_output
        gate = torch.sigmoid(self.gate_proj(hidden_states))  # [B, T, d_model]
        y_ska = y_core * gate

        # --- Blend ---
        if y_attn is not None:
            rho = self.rho.to(y_ska.dtype)
            y = (1.0 - rho) * y_attn + rho * y_ska
            # Store for distillation loss — keep grad on y_ska!
            self.last_distill = (y_ska.float(), y_attn.detach().float())
        else:
            y = y_ska
            self.last_distill = None

        return y, None


# ============================================================================
# Dataset: FineWeb LM + retrieval (full loss, progressive difficulty)
# ============================================================================

class LMRetrievalDataset(IterableDataset):
    """
    Mixed LM + retrieval with full-token loss and attention mask.
    Retrieval difficulty controlled by n_facts and distractor_len.
    """

    def __init__(self, tokenizer, max_len=2048, seed=42,
                 retrieval_ratio=0.3, n_facts=2, distractor_len=256,
                 n_queries=2):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.seed = seed
        self.retrieval_ratio = retrieval_ratio
        self.n_facts = n_facts
        self.distractor_len = distractor_len
        self.n_queries = min(n_queries, n_facts)

    def _load_fineweb(self, seed_offset=0):
        from datasets import load_dataset
        try:
            ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT",
                              split="train", streaming=True)
            return ds.shuffle(seed=self.seed + seed_offset, buffer_size=10000)
        except Exception:
            return None

    def _make_retrieval(self, rng, dist_buf, doc_iter):
        facts = [(rng.randint(1000, 9999), rng.randint(10000, 99999))
                 for _ in range(self.n_facts)]

        fact_text = "".join(
            f"Fact {i+1}: The code for item {k} is {v}.\n"
            for i, (k, v) in enumerate(facts)
        )
        fact_ids = self.tokenizer(fact_text, add_special_tokens=False)["input_ids"]

        # Fill distractor buffer
        if doc_iter:
            while len(dist_buf) < self.distractor_len:
                try:
                    doc = next(doc_iter)
                    text = doc.get("text", "")
                    if text:
                        toks = self.tokenizer(text, truncation=False,
                                              add_special_tokens=False)["input_ids"]
                        dist_buf.extend(toks)
                except StopIteration:
                    break
        dist_ids = dist_buf[:self.distractor_len]
        del dist_buf[:self.distractor_len]

        queried = rng.sample(facts, self.n_queries)
        query_text = "".join(
            f"Question: What is the code for item {k}?\nAnswer: {v}\n"
            for k, v in queried
        )
        query_ids = self.tokenizer(query_text, add_special_tokens=False)["input_ids"]

        all_ids = fact_ids + dist_ids + query_ids
        if len(all_ids) > self.max_len:
            all_ids = all_ids[:self.max_len]

        # Don't pre-shift — HF AutoModelForCausalLM shifts internally
        ids = torch.tensor(all_ids, dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone()}

    def __iter__(self):
        ds1 = self._load_fineweb(0)
        ds2 = self._load_fineweb(100)
        it1 = iter(ds1) if ds1 else None
        it2 = iter(ds2) if ds2 else None
        rng = random.Random(self.seed)
        lm_buf, dist_buf = [], []

        while True:
            if rng.random() < self.retrieval_ratio:
                yield self._make_retrieval(rng, dist_buf, it2)
            else:
                if it1:
                    while len(lm_buf) < self.max_len:
                        try:
                            doc = next(it1)
                            text = doc.get("text", "")
                            if text:
                                toks = self.tokenizer(text, truncation=False,
                                                      add_special_tokens=False)["input_ids"]
                                lm_buf.extend(toks)
                                lm_buf.append(self.tokenizer.eos_token_id)
                        except StopIteration:
                            break
                if len(lm_buf) >= self.max_len:
                    chunk = lm_buf[:self.max_len]
                    lm_buf = lm_buf[self.max_len:]
                    ids = torch.tensor(chunk, dtype=torch.long)
                    yield {
                        "input_ids": ids,
                        "labels": ids.clone(),
                    }


# ============================================================================
# Collate with attention_mask
# ============================================================================

def collate_fn(batch, pad_token_id=0):
    max_len = max(b["input_ids"].shape[0] for b in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)

    for i, b in enumerate(batch):
        L = b["input_ids"].shape[0]
        input_ids[i, :L] = b["input_ids"]
        labels[i, :L] = b["labels"]
        attention_mask[i, :L] = 1

    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


# ============================================================================
# Checkpoint
# ============================================================================

def save_checkpoint(model, ska_indices, step, output_dir, prefix="step"):
    path = f"{output_dir}/{prefix}_{step}"
    os.makedirs(path, exist_ok=True)

    ska_state = {}
    for idx in ska_indices:
        wrapper = model.model.layers[idx].self_attn
        for name, param in wrapper.ska.named_parameters():
            ska_state[f"ska.{idx}.{name}"] = param.data.cpu()
        ska_state[f"gate_proj.{idx}.weight"] = wrapper.gate_proj.weight.data.cpu()
        ska_state[f"rho.{idx}"] = wrapper.rho.cpu()

    torch.save(ska_state, f"{path}/ska_weights.pt")

    config = {
        "step": step, "prefix": prefix,
        "ska_indices": ska_indices,
    }
    with open(f"{path}/ska_config.json", "w") as f:
        json.dump(config, f, indent=2)

    sz = os.path.getsize(f"{path}/ska_weights.pt") / 1e6
    print(f"  Saved: {path} ({sz:.0f}MB)")


def load_ska_checkpoint(model, ska_indices, checkpoint_path):
    ska_path = f"{checkpoint_path}/ska_weights.pt"
    if not os.path.exists(ska_path):
        print(f"  No checkpoint at {ska_path}")
        return
    state = torch.load(ska_path, map_location="cpu")
    device = next(model.parameters()).device

    for idx in ska_indices:
        wrapper = model.model.layers[idx].self_attn
        for name, param in wrapper.ska.named_parameters():
            key = f"ska.{idx}.{name}"
            if key in state:
                param.data.copy_(state[key].to(device).to(param.dtype))
        gkey = f"gate_proj.{idx}.weight"
        if gkey in state:
            wrapper.gate_proj.weight.data.copy_(state[gkey].to(device).to(wrapper.gate_proj.weight.dtype))
        rkey = f"rho.{idx}"
        if rkey in state:
            wrapper.rho.fill_(state[rkey].item())
            print(f"  Layer {idx}: rho={wrapper.rho.item():.3f}")

    print(f"  Loaded SKA checkpoint from {checkpoint_path}")


# ============================================================================
# Training loop with distillation
# ============================================================================

def train_loop(model, loader, param_groups, args, device, ska_indices,
               total_steps, warmup_steps, rho_start, rho_end,
               distill_weight=0.0, stage_name=""):
    print(f"\n{'=' * 60}")
    print(f"STAGE {stage_name}: {total_steps} steps, rho {rho_start:.2f} -> {rho_end:.2f}")
    print(f"  distill_weight={distill_weight}")
    print(f"{'=' * 60}")

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    model.train()
    step = micro = 0
    log_lm_loss = 0.0
    log_distill = 0.0
    log_count = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attn_mask = batch["attention_mask"].to(device)

        # Update rho linearly
        progress = min(step / max(total_steps, 1), 1.0)
        current_rho = rho_start + (rho_end - rho_start) * progress
        for idx in ska_indices:
            model.model.layers[idx].self_attn.set_rho(current_rho)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, labels=labels,
                        attention_mask=attn_mask)
            loss = out.loss / args.grad_accum

            # Distillation loss
            d_loss = torch.tensor(0.0, device=device)
            if distill_weight > 0:
                for idx in ska_indices:
                    wrapper = model.model.layers[idx].self_attn
                    if wrapper.last_distill is not None:
                        y_ska, y_attn = wrapper.last_distill
                        # Normalized MSE
                        mse = F.mse_loss(y_ska, y_attn)
                        norm = (y_attn.detach() ** 2).mean() + 1e-6
                        d_loss = d_loss + mse / norm
                d_loss = d_loss / len(ska_indices)
                loss = loss + distill_weight * d_loss / args.grad_accum

        loss.backward()

        # Log raw values (not divided by grad_accum)
        log_lm_loss += out.loss.item()
        log_distill += d_loss.item()
        log_count += 1
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            if step % args.logging_steps == 0:
                avg_lm = log_lm_loss / max(log_count, 1)
                avg_dist = log_distill / max(log_count, 1)
                ppl = math.exp(min(avg_lm, 20))

                # Gate norms + rho
                info = []
                for idx in ska_indices:
                    w = model.model.layers[idx].self_attn
                    info.append(f"{idx}:rho={w.rho.item():.2f}")

                print(f"[{stage_name}] step {step}/{total_steps} | "
                      f"loss {avg_lm:.4f} ppl {ppl:.1f} "
                      f"distill {avg_dist:.4f} | "
                      f"rho={current_rho:.3f} | "
                      f"{' '.join(info)}")

                log_lm_loss = 0.0
                log_distill = 0.0
                log_count = 0

            if step > 0 and step % args.save_steps == 0:
                save_checkpoint(model, ska_indices, step, args.output_dir,
                                f"stage{stage_name}")

            if step >= total_steps:
                break

    save_checkpoint(model, ska_indices, step, args.output_dir,
                    f"stage{stage_name}_final")
    return step


# ============================================================================
# Model setup
# ============================================================================

def setup_model(args, device):
    from ska_distill.ska import SKAModule

    print(f"Loading {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True,
    ).to(device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Detect attention layers
    ska_indices = []
    for i, layer in enumerate(model.model.layers):
        lt = getattr(layer, "layer_type", None)
        if lt == "full_attention":
            ska_indices.append(i)
    if not ska_indices:
        # Fallback to hardcoded
        ska_indices = [3, 7, 11, 15, 19, 23, 27, 31]
    print(f"Attention layers detected: {ska_indices}")

    # Select subset if requested
    if args.n_ska_layers < len(ska_indices):
        step_size = max(1, len(ska_indices) // args.n_ska_layers)
        ska_indices = ska_indices[::step_size][:args.n_ska_layers]
    print(f"SKA layers: {ska_indices}")

    d_model = 4096
    n_heads = 16
    head_dim = 256

    print(f"Creating SKA modules (rank={args.ska_rank}, K={args.power_K}, "
          f"chunk={args.ska_chunk_size})")

    for idx in ska_indices:
        layer = model.model.layers[idx]
        orig_attn = layer.self_attn

        ska = SKAModule(
            d_model=d_model,
            n_heads=n_heads,
            rank=args.ska_rank,
            head_dim=head_dim,
            chunk_size=args.ska_chunk_size,
            power_K=args.power_K,
        ).to(device).to(torch.bfloat16)

        wrapper = QwenSKARetrofitWrapper(orig_attn, ska, rho_init=0.0)
        layer.self_attn = wrapper
        print(f"  Layer {idx}: attn + gate*SKA (gate from q_proj)")

    model.gradient_checkpointing_enable()

    # Load checkpoint if provided
    if args.checkpoint:
        load_ska_checkpoint(model, ska_indices, args.checkpoint)

    total = sum(p.numel() for p in model.parameters())
    ska_n = sum(
        p.numel()
        for idx in ska_indices
        for p in model.model.layers[idx].self_attn.ska.parameters()
    )
    print(f"Total: {total/1e9:.1f}B | SKA: {ska_n/1e6:.0f}M")

    return model, tokenizer, ska_indices


# ============================================================================
# Parameter groups
# ============================================================================

def build_param_groups(model, args, ska_indices, stage):
    ska_param_ids = set()
    ska_params, gate_params = [], []

    for idx in ska_indices:
        w = model.model.layers[idx].self_attn
        for p in w.ska.parameters():
            ska_param_ids.add(id(p))
            ska_params.append(p)
        gate_params.append(w.gate_proj.weight)
        ska_param_ids.add(id(w.gate_proj.weight))

    norm_params, dn_params, mlp_params, other_params = [], [], [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in ska_param_ids:
            continue
        nl = name.lower()
        if "norm" in nl or "layernorm" in nl:
            norm_params.append(param)
        elif any(x in nl for x in ["delta", "conv", "recurrence"]):
            dn_params.append(param)
        elif any(x in nl for x in ["mlp", "gate_proj", "up_proj", "down_proj"]):
            mlp_params.append(param)
        else:
            other_params.append(param)

    if stage == 1:
        # Only train SKA + gate + o_proj
        for name, p in model.named_parameters():
            if id(p) not in ska_param_ids:
                p.requires_grad_(False)
        groups = [
            {"params": ska_params, "lr": args.ska_lr, "name": "SKA"},
            {"params": gate_params, "lr": args.ska_lr * 0.5, "name": "Gate"},
        ]
    elif stage == 2:
        # SKA + gate only — keep norms frozen
        # LayerNorm stats are tied to attention output distribution;
        # unfreezing before SKA stabilizes causes catastrophic drift
        for name, p in model.named_parameters():
            if id(p) in ska_param_ids:
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
        groups = [
            {"params": ska_params, "lr": args.ska_lr, "name": "SKA"},
            {"params": gate_params, "lr": args.ska_lr * 0.5, "name": "Gate"},
        ]
    else:  # stage 3
        # Unfreeze more
        for p in model.parameters():
            p.requires_grad_(True)
        # But freeze original attention (it's being removed)
        for idx in ska_indices:
            w = model.model.layers[idx].self_attn
            for p in w.orig_attn.parameters():
                p.requires_grad_(False)
        groups = [
            {"params": ska_params, "lr": args.ska_lr, "name": "SKA"},
            {"params": gate_params, "lr": args.ska_lr * 0.5, "name": "Gate"},
            {"params": [p for p in norm_params if p.requires_grad], "lr": args.norm_lr, "name": "Norms"},
            {"params": [p for p in dn_params if p.requires_grad], "lr": args.deltanet_lr, "name": "DeltaNet"},
            {"params": [p for p in mlp_params if p.requires_grad], "lr": args.mlp_lr, "name": "MLPs"},
        ]

    groups = [g for g in groups if len(g["params"]) > 0]
    for g in groups:
        print(f"  {g['name']}: {len(g['params'])} params, lr={g['lr']:.1e}")
    return groups


# ============================================================================
# Stage 0: sanity check
# ============================================================================

def run_stage_0(model, tokenizer, ska_indices, device, args):
    """Verify rho=0 gives same PPL as base model."""
    print("\n" + "=" * 60)
    print("STAGE 0: Sanity check (rho=0 should match base model PPL)")
    print("=" * 60)

    for idx in ska_indices:
        model.model.layers[idx].self_attn.set_rho(0.0)

    model.eval()
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    encodings = tokenizer(text, return_tensors="pt", truncation=True,
                          max_length=2048)
    input_ids = encodings.input_ids.to(device)

    # Wrapped model at rho=0
    with torch.no_grad():
        out_wrapped = model(input_ids=input_ids, labels=input_ids)
    ppl_wrapped = math.exp(out_wrapped.loss.item())

    # Base model (bypass wrappers by temporarily using original attention)
    original_attns = {}
    for idx in ska_indices:
        wrapper = model.model.layers[idx].self_attn
        original_attns[idx] = wrapper
        model.model.layers[idx].self_attn = wrapper.orig_attn

    with torch.no_grad():
        out_base = model(input_ids=input_ids, labels=input_ids)
    ppl_base = math.exp(out_base.loss.item())

    # Restore wrappers
    for idx in ska_indices:
        model.model.layers[idx].self_attn = original_attns[idx]

    print(f"  Base model PPL:    {ppl_base:.2f}")
    print(f"  Wrapped (rho=0):   {ppl_wrapped:.2f}")
    diff = abs(ppl_wrapped - ppl_base)
    if diff < 0.1:
        print(f"  PASS — difference {diff:.4f}")
    else:
        print(f"  FAIL — difference {diff:.4f}, wrapper is not transparent")
    return ppl_base, ppl_wrapped


# ============================================================================
# Main
# ============================================================================

def main():
    p = argparse.ArgumentParser(description="SKA Retrofit Training")

    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--ska_rank", type=int, default=64,
                   help="Start with 64, scale to 128 later")
    p.add_argument("--ska_chunk_size", type=int, default=64)
    p.add_argument("--power_K", type=int, default=0,
                   help="Start with 0 (pure ridge), increase later")
    p.add_argument("--n_ska_layers", type=int, default=8)

    p.add_argument("--output_dir", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--stage", type=int, required=True, choices=[0, 1, 2, 3, 4])

    # Steps per stage
    p.add_argument("--stage1_steps", type=int, default=3000)
    p.add_argument("--stage2_steps", type=int, default=5000)
    p.add_argument("--stage3_steps", type=int, default=5000)

    # LRs
    p.add_argument("--ska_lr", type=float, default=1e-4)
    p.add_argument("--norm_lr", type=float, default=1e-5)
    p.add_argument("--deltanet_lr", type=float, default=1e-5)
    p.add_argument("--mlp_lr", type=float, default=5e-6)
    p.add_argument("--grad_clip", type=float, default=0.5)

    # Data
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_seq_len", type=int, default=2048)
    p.add_argument("--retrieval_ratio", type=float, default=0.0,
                   help="Start 0 for stage 1, increase for stage 2+")
    p.add_argument("--n_facts", type=int, default=2)
    p.add_argument("--distractor_len", type=int, default=256)
    p.add_argument("--n_queries", type=int, default=2)

    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--logging_steps", type=int, default=25)
    p.add_argument("--save_steps", type=int, default=1000)

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    verify_operator()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, ska_indices = setup_model(args, device)

    pad_id = tokenizer.pad_token_id or 0
    collate = lambda batch: collate_fn(batch, pad_id)

    # ---- Stage 0: sanity check ----
    if args.stage == 0:
        run_stage_0(model, tokenizer, ska_indices, device, args)
        return

    # ---- Stage 1: distillation (rho=0, train SKA to mimic attention) ----
    if args.stage == 1:
        print("\nStage 1: Distillation (SKA learns to mimic attention)")
        print("  rho=0, distill_weight=1.0, pure FineWeb data")

        groups = build_param_groups(model, args, ska_indices, stage=1)

        dataset = LMRetrievalDataset(
            tokenizer, args.max_seq_len, seed=42,
            retrieval_ratio=0.0,  # pure LM for distillation
        )
        loader = DataLoader(dataset, batch_size=args.batch_size,
                            collate_fn=collate, num_workers=2)

        train_loop(model, loader, groups, args, device, ska_indices,
                   total_steps=args.stage1_steps,
                   warmup_steps=args.warmup_steps,
                   rho_start=0.0, rho_end=0.0,
                   distill_weight=1.0,
                   stage_name="1")

    # ---- Stage 2: blended + retrieval (rho 0 -> 0.5) ----
    elif args.stage == 2:
        print("\nStage 2: Blended training with retrieval")
        print(f"  rho: 0.0 -> 0.5, retrieval_ratio={args.retrieval_ratio}")

        if args.retrieval_ratio == 0.0:
            args.retrieval_ratio = 0.3
            print(f"  Auto-set retrieval_ratio to {args.retrieval_ratio}")

        groups = build_param_groups(model, args, ska_indices, stage=2)

        dataset = LMRetrievalDataset(
            tokenizer, args.max_seq_len, seed=43,
            retrieval_ratio=args.retrieval_ratio,
            n_facts=args.n_facts,
            distractor_len=args.distractor_len,
            n_queries=args.n_queries,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size,
                            collate_fn=collate, num_workers=2)

        train_loop(model, loader, groups, args, device, ska_indices,
                   total_steps=args.stage2_steps,
                   warmup_steps=args.warmup_steps,
                   rho_start=0.0, rho_end=0.5,
                   distill_weight=0.25,
                   stage_name="2")

    # ---- Stage 3: anneal attention away (rho 0.5 -> 1.0) ----
    elif args.stage == 3:
        print("\nStage 3: Anneal attention away")
        print("  rho: 0.5 -> 1.0")

        if args.retrieval_ratio == 0.0:
            args.retrieval_ratio = 0.2

        groups = build_param_groups(model, args, ska_indices, stage=3)

        dataset = LMRetrievalDataset(
            tokenizer, args.max_seq_len, seed=44,
            retrieval_ratio=args.retrieval_ratio,
            n_facts=args.n_facts,
            distractor_len=args.distractor_len,
            n_queries=args.n_queries,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size,
                            collate_fn=collate, num_workers=2)

        train_loop(model, loader, groups, args, device, ska_indices,
                   total_steps=args.stage3_steps,
                   warmup_steps=args.warmup_steps,
                   rho_start=0.5, rho_end=1.0,
                   distill_weight=0.05,
                   stage_name="3")

    # ---- Stage 4: remove attention, verify ----
    elif args.stage == 4:
        print("\nStage 4: Remove attention, verify pure-SKA PPL")
        for idx in ska_indices:
            wrapper = model.model.layers[idx].self_attn
            wrapper.set_rho(1.0)
            # Could physically remove orig_attn here to save memory
        run_stage_0(model, tokenizer, ska_indices, device, args)

    print("\nDone.")


if __name__ == "__main__":
    main()
