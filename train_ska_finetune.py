#!/usr/bin/env python3
"""
train_ska_finetune.py — Progressive fine-tuning for pure-SKA Qwen3.5-9B

After retrofit stages 1-3, this script fine-tunes the pure SKA model
progressively, starting with mostly FineWeb and gradually introducing
instruction, reasoning, and coding data.

Phase schedule:
  Phase 1 (5K steps): 80% FineWeb + 10% retrieval + 10% instruction
    → Recover base language quality after surgery
  Phase 2 (5K steps): 50% FineWeb + 10% retrieval + 20% reasoning + 20% coding
    → Introduce structured reasoning and code
  Phase 3 (5K steps): 30% FineWeb + 10% retrieval + 25% reasoning + 25% coding + 10% instruction
    → Full mix, model learns to be useful

Total: 15K steps ≈ 1-2B tokens, ~30 hours on single B200

Data sources (all open-source, permissive license):
  FineWeb:       HuggingFaceFW/fineweb-edu (sample-10BT)
  Instruction:   teknium/OpenHermes-2.5 (1M high-quality conversations)
  Reasoning:     nvidia/OpenMathInstruct-2 (14M math problem-solution pairs)
                 a]m-team/AM-DeepSeek-R1-Distilled-1.4M (reasoning traces)
  Coding:        nvidia/OpenCodeInstruct (5M code instruction pairs)
                 bigcode/starcoderdata (permissive code, fallback)
  Retrieval:     Synthetic key-value pairs (generated on the fly)

Usage:
    python train_ska_finetune.py \
        --output_dir ./ska-finetune \
        --checkpoint ./ska-retrofit/stage3_final_5000

    # Resume from Phase 2:
    python train_ska_finetune.py \
        --output_dir ./ska-finetune \
        --checkpoint ./ska-finetune/phase1_final \
        --start_phase 2

    # Chain after Stage 3 + 4:
    python train_ska_retrofit.py --output_dir ./ska-retrofit --stage 4 \
        --checkpoint ./ska-retrofit/stage3_final_5000 \
    && python train_ska_finetune.py \
        --output_dir ./ska-finetune \
        --checkpoint ./ska-retrofit/stage3_final_5000
"""

import os
import sys
import math
import argparse
import random
import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import get_cosine_schedule_with_warmup


# ============================================================================
# Verify operator
# ============================================================================

def verify_operator():
    ska_path = os.path.join(os.path.dirname(__file__), "ska_distill", "ska.py")
    if not os.path.exists(ska_path):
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
# Pure SKA wrapper
# ============================================================================

class PureSKAWrapper(torch.nn.Module):
    """Clean SKA layer, no original attention."""

    def __init__(self, ska_module, gate_proj):
        super().__init__()
        self.ska = ska_module
        self.gate_proj = gate_proj

    def forward(self, hidden_states, **kwargs):
        y_core = self.ska(hidden_states)
        gate = torch.sigmoid(self.gate_proj(hidden_states))
        y = y_core * gate
        return y, None


# ============================================================================
# Data source loader
# ============================================================================

def try_load_dataset(name, subset=None, seed=42, split="train"):
    """Try to load a streaming HF dataset. Returns None on failure."""
    from datasets import load_dataset
    try:
        if subset:
            ds = load_dataset(name, subset, split=split, streaming=True)
        else:
            ds = load_dataset(name, split=split, streaming=True)
        return ds.shuffle(seed=seed, buffer_size=10000)
    except Exception as e:
        print(f"  Warning: {name}/{subset}: {e}")
        return None


def extract_text_from_sample(sample, dataset_type="lm"):
    """Extract text from different dataset formats."""
    if dataset_type == "lm":
        # FineWeb, plain text
        return sample.get("text", "")

    elif dataset_type == "instruction":
        # OpenHermes-2.5 format: conversations list
        convos = sample.get("conversations", [])
        if convos:
            parts = []
            for turn in convos:
                role = turn.get("from", turn.get("role", ""))
                content = turn.get("value", turn.get("content", ""))
                if role in ("system", "human", "user"):
                    parts.append(f"User: {content}")
                elif role in ("gpt", "assistant"):
                    parts.append(f"Assistant: {content}")
            return "\n\n".join(parts)
        # Fallback: alpaca format
        instruction = sample.get("instruction", "")
        inp = sample.get("input", "")
        output = sample.get("output", "")
        if instruction:
            text = f"User: {instruction}"
            if inp:
                text += f"\n{inp}"
            text += f"\n\nAssistant: {output}"
            return text
        return ""

    elif dataset_type == "reasoning":
        # OpenMathInstruct-2 / AM-Distilled format
        problem = sample.get("problem", sample.get("question", sample.get("instruction", "")))
        solution = sample.get("generated_solution", sample.get("response",
                    sample.get("output", sample.get("solution", ""))))
        if problem and solution:
            return f"User: {problem}\n\nAssistant: {solution}"
        return ""

    elif dataset_type == "coding":
        # OpenCodeInstruct format
        instruction = sample.get("instruction", sample.get("problem", sample.get("question", "")))
        response = sample.get("response", sample.get("output", sample.get("solution", "")))
        if instruction and response:
            return f"User: {instruction}\n\nAssistant: {response}"
        # Fallback: raw code
        code = sample.get("content", sample.get("code", ""))
        if code:
            return code
        return ""

    return sample.get("text", "")


# ============================================================================
# Progressive mixed dataset
# ============================================================================

class ProgressiveDataset(IterableDataset):
    """
    Mixed training data with configurable source ratios.
    All samples use full LM loss (labels = input_ids).
    """

    def __init__(self, tokenizer, max_len=4096, seed=42,
                 fineweb_ratio=0.5,
                 instruction_ratio=0.1,
                 reasoning_ratio=0.15,
                 coding_ratio=0.15,
                 retrieval_ratio=0.1,
                 n_facts=4, distractor_len=512, n_queries=2):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.seed = seed
        self.ratios = {
            "fineweb": fineweb_ratio,
            "instruction": instruction_ratio,
            "reasoning": reasoning_ratio,
            "coding": coding_ratio,
            "retrieval": retrieval_ratio,
        }
        self.n_facts = n_facts
        self.distractor_len = distractor_len
        self.n_queries = min(n_queries, n_facts)

    def _make_retrieval(self, rng, dist_buf, dist_iter):
        facts = [(rng.randint(1000, 9999), rng.randint(10000, 99999))
                 for _ in range(self.n_facts)]

        fact_text = "".join(
            f"Fact {i+1}: The code for item {k} is {v}.\n"
            for i, (k, v) in enumerate(facts)
        )
        fact_ids = self.tokenizer(fact_text, add_special_tokens=False)["input_ids"]

        if dist_iter:
            while len(dist_buf) < self.distractor_len:
                try:
                    doc = next(dist_iter)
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

        ids = torch.tensor(all_ids, dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone()}

    def __iter__(self):
        print("\n  Loading data sources...")

        # FineWeb
        fw = try_load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", self.seed)
        fw_iter = iter(fw) if fw else None
        print(f"    FineWeb-Edu: {'OK' if fw else 'FAILED'}")

        # Instruction data
        instr = try_load_dataset("teknium/OpenHermes-2.5", seed=self.seed + 10)
        instr_iter = iter(instr) if instr else None
        print(f"    OpenHermes-2.5: {'OK' if instr else 'FAILED'}")

        # Reasoning data — try multiple sources
        reasoning = try_load_dataset("nvidia/OpenMathInstruct-2", seed=self.seed + 20)
        if reasoning is None:
            reasoning = try_load_dataset("a-m-team/AM-DeepSeek-R1-Distilled-1.4M",
                                         seed=self.seed + 20)
        if reasoning is None:
            reasoning = try_load_dataset("TIGER-Lab/MathInstruct",
                                         seed=self.seed + 20)
        reasoning_iter = iter(reasoning) if reasoning else None
        print(f"    Reasoning: {'OK' if reasoning else 'FAILED (using FineWeb fallback)'}")

        # Coding data — try multiple sources
        coding = try_load_dataset("nvidia/OpenCodeInstruct", seed=self.seed + 30)
        if coding is None:
            coding = try_load_dataset("m-a-p/CodeFeedback-Filtered-Instruction",
                                      seed=self.seed + 30)
        if coding is None:
            coding = try_load_dataset("bigcode/starcoderdata", "python",
                                      seed=self.seed + 30)
        coding_iter = iter(coding) if coding else None
        print(f"    Coding: {'OK' if coding else 'FAILED (using FineWeb fallback)'}")

        # Distractor source for retrieval
        dist_src = try_load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT",
                                     self.seed + 100)
        dist_iter = iter(dist_src) if dist_src else None

        rng = random.Random(self.seed)
        buffers = {"fineweb": [], "instruction": [], "reasoning": [], "coding": []}
        dist_buf = []

        # Build cumulative thresholds for sampling
        sources = list(self.ratios.keys())
        cumulative = []
        total = 0
        for s in sources:
            total += self.ratios[s]
            cumulative.append(total)

        def get_source_iter(name):
            if name == "fineweb":
                return fw_iter
            elif name == "instruction":
                return instr_iter
            elif name == "reasoning":
                return reasoning_iter
            elif name == "coding":
                return coding_iter
            return fw_iter  # fallback

        def get_dataset_type(name):
            return name if name != "fineweb" else "lm"

        while True:
            roll = rng.random()
            chosen = "fineweb"
            for i, thresh in enumerate(cumulative):
                if roll < thresh:
                    chosen = sources[i]
                    break

            if chosen == "retrieval":
                yield self._make_retrieval(rng, dist_buf, dist_iter)
                continue

            # Get text from the chosen source
            source_iter = get_source_iter(chosen)
            dtype = get_dataset_type(chosen)
            buf = buffers[chosen]

            # Fill buffer
            if source_iter is not None:
                while len(buf) < self.max_len:
                    try:
                        sample = next(source_iter)
                        text = extract_text_from_sample(sample, dtype)
                        if text and len(text) > 50:
                            toks = self.tokenizer(
                                text, truncation=False,
                                add_special_tokens=False
                            )["input_ids"]
                            buf.extend(toks)
                            buf.append(self.tokenizer.eos_token_id)
                    except StopIteration:
                        # Restart iterator
                        source_iter = None
                        break
            else:
                # Fallback to FineWeb buffer
                buf = buffers["fineweb"]
                if fw_iter:
                    while len(buf) < self.max_len:
                        try:
                            sample = next(fw_iter)
                            text = sample.get("text", "")
                            if text:
                                toks = self.tokenizer(text, truncation=False,
                                                      add_special_tokens=False)["input_ids"]
                                buf.extend(toks)
                                buf.append(self.tokenizer.eos_token_id)
                        except StopIteration:
                            break

            if len(buf) >= self.max_len:
                chunk = buf[:self.max_len]
                del buf[:self.max_len]
                ids = torch.tensor(chunk, dtype=torch.long)
                yield {"input_ids": ids, "labels": ids.clone()}


# ============================================================================
# Collate with attention mask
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
# Save
# ============================================================================

def save_checkpoint(model, ska_indices, step, output_dir, prefix="step"):
    path = f"{output_dir}/{prefix}_{step}" if isinstance(step, int) else f"{output_dir}/{prefix}"
    os.makedirs(path, exist_ok=True)

    ska_state = {}
    for idx in ska_indices:
        wrapper = model.model.layers[idx].self_attn
        for name, param in wrapper.ska.named_parameters():
            ska_state[f"ska.{idx}.{name}"] = param.data.cpu()
        ska_state[f"gate_proj.{idx}.weight"] = wrapper.gate_proj.weight.data.cpu()
    torch.save(ska_state, f"{path}/ska_weights.pt")

    trained_state = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            trained_state[name] = param.data.cpu()
    torch.save(trained_state, f"{path}/trained_params.pt")

    config = {"step": step, "ska_indices": ska_indices, "pure_ska": True}
    with open(f"{path}/ska_config.json", "w") as f:
        json.dump(config, f, indent=2)

    sz_ska = os.path.getsize(f"{path}/ska_weights.pt") / 1e6
    sz_all = os.path.getsize(f"{path}/trained_params.pt") / 1e9
    print(f"  Saved: {path} (SKA: {sz_ska:.0f}MB, all: {sz_all:.1f}GB)")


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

    ska_indices = []
    for i, layer in enumerate(model.model.layers):
        lt = getattr(layer, "layer_type", None)
        if lt == "full_attention":
            ska_indices.append(i)
    if not ska_indices:
        ska_indices = [3, 7, 11, 15, 19, 23, 27, 31]
    print(f"Replacing layers: {ska_indices}")

    for idx in ska_indices:
        layer = model.model.layers[idx]
        orig_attn = layer.self_attn

        ska = SKAModule(
            d_model=4096, n_heads=16, rank=args.ska_rank,
            head_dim=256, chunk_size=args.ska_chunk_size,
            power_K=args.power_K,
        ).to(device).to(torch.bfloat16)

        q_weight = orig_attn.q_proj.weight.data
        half = q_weight.shape[0] // 2
        gate_proj = torch.nn.Linear(orig_attn.q_proj.in_features, half, bias=False)
        gate_proj.weight.data.copy_(q_weight[half:].clone())
        gate_proj = gate_proj.to(device=device, dtype=torch.bfloat16)

        wrapper = PureSKAWrapper(ska, gate_proj)
        layer.self_attn = wrapper
        print(f"  Layer {idx}: pure SKA")

    model.gradient_checkpointing_enable()

    # Load checkpoint
    if args.checkpoint:
        ska_path = f"{args.checkpoint}/ska_weights.pt"
        if os.path.exists(ska_path):
            print(f"Loading SKA weights from {ska_path}...")
            state = torch.load(ska_path, map_location="cpu")
            for idx in ska_indices:
                wrapper = model.model.layers[idx].self_attn
                for name, param in wrapper.ska.named_parameters():
                    key = f"ska.{idx}.{name}"
                    if key in state:
                        param.data.copy_(state[key].to(device).to(param.dtype))
                gkey = f"gate_proj.{idx}.weight"
                if gkey in state:
                    wrapper.gate_proj.weight.data.copy_(
                        state[gkey].to(device).to(wrapper.gate_proj.weight.dtype)
                    )
            print("  Loaded")

        # Also load trained_params if available (norms, MLPs, DeltaNet)
        tp_path = f"{args.checkpoint}/trained_params.pt"
        if os.path.exists(tp_path):
            print(f"Loading trained_params from {tp_path}...")
            tp_state = torch.load(tp_path, map_location="cpu")
            model.load_state_dict(tp_state, strict=False)
            del tp_state
            print("  Loaded trained params")

    total = sum(p.numel() for p in model.parameters())
    print(f"Total: {total/1e9:.1f}B | Pure SKA, no attention")
    return model, tokenizer, ska_indices


# ============================================================================
# Parameter groups
# ============================================================================

def build_param_groups(model, args, ska_indices):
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

    groups = [
        {"params": ska_params, "lr": args.ska_lr, "name": "SKA"},
        {"params": gate_params, "lr": args.ska_lr * 0.5, "name": "Gate"},
        {"params": norm_params, "lr": args.norm_lr, "name": "Norms"},
        {"params": dn_params, "lr": args.deltanet_lr, "name": "DeltaNet"},
        {"params": mlp_params, "lr": args.mlp_lr, "name": "MLPs"},
        {"params": other_params, "lr": args.mlp_lr, "name": "Other"},
    ]
    groups = [g for g in groups if len(g["params"]) > 0]

    for g in groups:
        print(f"  {g['name']}: {len(g['params'])} params, lr={g['lr']:.1e}")
    return groups


# ============================================================================
# Training loop
# ============================================================================

def train_phase(model, loader, param_groups, args, device, ska_indices,
                total_steps, warmup_steps, phase_name):
    print(f"\n{'=' * 60}")
    print(f"PHASE {phase_name}: {total_steps} steps")
    toks_per_step = args.batch_size * args.grad_accum * args.max_seq_len
    print(f"  Tokens/step: {toks_per_step:,} | Total: {toks_per_step * total_steps / 1e9:.2f}B")
    print(f"{'=' * 60}")

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    model.train()
    step = micro = 0
    log_loss = 0.0
    log_count = 0
    best_ppl = float("inf")

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attn_mask = batch["attention_mask"].to(device)

        # Anneal intra_weight: 0.5 -> 0.15 over training
        if hasattr(args, 'anneal_intra') and args.anneal_intra:
            progress = min(step / max(total_steps * 0.7, 1), 1.0)
            iw = 0.4 - progress * 0.25  # 0.4 -> 0.15 (continuing from phase3_1000)
            for idx in ska_indices:
                model.model.layers[idx].self_attn.ska.intra_weight = iw

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, labels=labels,
                        attention_mask=attn_mask)
            loss = out.loss / args.grad_accum

        loss.backward()
        log_loss += out.loss.item()
        log_count += 1
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            step += 1

            if step % args.logging_steps == 0:
                avg_loss = log_loss / max(log_count, 1)
                ppl = math.exp(min(avg_loss, 20))
                if ppl < best_ppl:
                    best_ppl = ppl

                tokens_so_far = step * toks_per_step / 1e9
                lrs = " ".join(
                    f"{g['name']}={optimizer.param_groups[i]['lr']:.1e}"
                    for i, g in enumerate(param_groups)
                )

                print(f"[P{phase_name}] step {step}/{total_steps} | "
                      f"loss {avg_loss:.4f} ppl {ppl:.1f} (best {best_ppl:.1f}) | iw={getattr(model.model.layers[ska_indices[0]].self_attn.ska, "intra_weight", 0.5):.2f} | "
                      f"{tokens_so_far:.2f}B tok | {lrs}")

                log_loss = 0.0
                log_count = 0

            if step > 0 and step % args.save_steps == 0:
                save_checkpoint(model, ska_indices, step, args.output_dir,
                                f"phase{phase_name}")

            if step >= total_steps:
                break

    save_checkpoint(model, ska_indices, 0, args.output_dir, f"phase{phase_name}_final")
    print(f"\nPhase {phase_name} done: {step} steps, best PPL {best_ppl:.1f}")


# ============================================================================
# Phase configurations
# ============================================================================

PHASE_CONFIGS = {
    1: {
        "name": "1",
        "description": "Recovery — mostly FineWeb, light instruction",
        "fineweb_ratio": 0.80,
        "instruction_ratio": 0.10,
        "reasoning_ratio": 0.00,
        "coding_ratio": 0.00,
        "retrieval_ratio": 0.10,
    },
    2: {
        "name": "2",
        "description": "Reasoning + coding introduction",
        "fineweb_ratio": 0.50,
        "instruction_ratio": 0.00,
        "reasoning_ratio": 0.20,
        "coding_ratio": 0.20,
        "retrieval_ratio": 0.10,
    },
    3: {
        "name": "3",
        "description": "Full mix — model becomes useful",
        "fineweb_ratio": 0.30,
        "instruction_ratio": 0.10,
        "reasoning_ratio": 0.25,
        "coding_ratio": 0.25,
        "retrieval_ratio": 0.10,
    },
}


# ============================================================================
# Main
# ============================================================================

def main():
    p = argparse.ArgumentParser(description="SKA Progressive Fine-tuning")

    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--ska_rank", type=int, default=64)
    p.add_argument("--ska_chunk_size", type=int, default=64)
    p.add_argument("--power_K", type=int, default=2)

    p.add_argument("--output_dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--start_phase", type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--end_phase", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--steps_per_phase", type=int, default=5000)

    p.add_argument("--ska_lr", type=float, default=5e-5)
    p.add_argument("--norm_lr", type=float, default=1e-5)
    p.add_argument("--deltanet_lr", type=float, default=5e-6)
    p.add_argument("--mlp_lr", type=float, default=2e-6)
    p.add_argument("--grad_clip", type=float, default=0.5)

    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_seq_len", type=int, default=4096)

    p.add_argument("--n_facts", type=int, default=4)
    p.add_argument("--distractor_len", type=int, default=512)
    p.add_argument("--n_queries", type=int, default=2)

    p.add_argument("--warmup_steps", type=int, default=300)
    p.add_argument("--logging_steps", type=int, default=25)
    p.add_argument("--anneal_intra", action="store_true", help="Anneal intra_weight 0.5->0.15")
    p.add_argument("--save_steps", type=int, default=2000)

    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    verify_operator()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, ska_indices = setup_model(args, device)

    pad_id = tokenizer.pad_token_id or 0
    collate = lambda batch: collate_fn(batch, pad_id)

    print("\nParameter groups:")
    param_groups = build_param_groups(model, args, ska_indices)

    for phase_num in range(args.start_phase, args.end_phase + 1):
        config = PHASE_CONFIGS[phase_num]
        print(f"\n{'=' * 60}")
        print(f"PHASE {config['name']}: {config['description']}")
        print(f"  FineWeb={config['fineweb_ratio']:.0%} "
              f"Instruction={config['instruction_ratio']:.0%} "
              f"Reasoning={config['reasoning_ratio']:.0%} "
              f"Coding={config['coding_ratio']:.0%} "
              f"Retrieval={config['retrieval_ratio']:.0%}")
        print(f"{'=' * 60}")

        dataset = ProgressiveDataset(
            tokenizer, args.max_seq_len,
            seed=42 + phase_num * 100,
            fineweb_ratio=config["fineweb_ratio"],
            instruction_ratio=config["instruction_ratio"],
            reasoning_ratio=config["reasoning_ratio"],
            coding_ratio=config["coding_ratio"],
            retrieval_ratio=config["retrieval_ratio"],
            n_facts=args.n_facts,
            distractor_len=args.distractor_len,
            n_queries=args.n_queries,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size,
                            collate_fn=collate, num_workers=2)

        train_phase(model, loader, param_groups, args, device, ska_indices,
                    total_steps=args.steps_per_phase,
                    warmup_steps=args.warmup_steps,
                    phase_name=config["name"])

        # Update checkpoint path for next phase
        args.checkpoint = f"{args.output_dir}/phase{config['name']}_final"

    print(f"\n{'=' * 60}")
    print("All phases complete!")
    print(f"Final checkpoint: {args.checkpoint}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
