"""
continue_pretrain.py -- Two-phase continued pretraining from SKA checkpoint.

Phase 1 (20K steps): Standard LM loss with differential learning rates.
  80% FineWeb-Edu + 20% Nemotron reasoning traces
  Differential LR: SKA > norms > DeltaNet > MLPs

Phase 2 (5K steps): Masked retrieval training.
  Insert facts early in sequence, mask them, query later.
  Trains SKA to do long-range retrieval through its operator.

GPU-optimized: batch_size=4, gradient checkpointing, torch.compile.

Usage:
    python continue_pretrain.py --checkpoint ./ska-finetune-output/step_5000
    python continue_pretrain.py --checkpoint ./ska-finetune-output/step_5000 --phase 2
"""

import os
import math
import argparse
import random
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from ska_distill.config import SKAFinetuneConfig
from ska_distill.model import SKAModel
from ska_distill.ska import SKAModule


# ============================================================================
# Data: 80% FineWeb + 20% Nemotron reasoning
# ============================================================================

TEXT_FIELDS = ["text", "content", "output", "code", "response"]


def _extract_text(example):
    for field in TEXT_FIELDS:
        val = example.get(field)
        if val and isinstance(val, str) and len(val) > 20:
            return val
    messages = example.get("messages") or example.get("conversations") or []
    if messages and isinstance(messages, list):
        parts = []
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role", "")
                content = msg.get("content") or msg.get("value", "")
                if content:
                    parts.append(f"{role}: {content}" if role else content)
        if parts:
            return "\n".join(parts)
    # Instruction format
    inst = example.get("instruction", "")
    inp = example.get("input", "")
    out = example.get("output", "")
    if inst or out:
        return "\n".join(p for p in [inst, inp, out] if p)
    return ""


class MixedDataset(IterableDataset):
    def __init__(self, tokenizer, max_len, seed=42):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.seed = seed

    def _try_load(self, name, subset):
        from datasets import load_dataset
        try:
            if subset:
                ds = load_dataset(name, subset, split="train", streaming=True)
            else:
                ds = load_dataset(name, split="train", streaming=True)
            return ds.shuffle(seed=self.seed, buffer_size=10000)
        except Exception as e:
            print(f"  Warning: {name}: {e}")
            return None

    def __iter__(self):
        sources = [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", 0.80),
            ("nvidia/Nemotron-Pretraining-Specialized-v1.1", "Nemotron-Pretraining-Code-Concepts", 0.10),
            ("nvidia/Nemotron-Pretraining-Specialized-v1.1", "Nemotron-Pretraining-Formal-Logic", 0.10),
        ]

        iters, weights, names = [], [], []
        for name, subset, weight in sources:
            ds = self._try_load(name, subset)
            if ds is not None:
                iters.append(iter(ds))
                weights.append(weight)
                names.append(f"{name}/{subset}" if subset else name)
                print(f"  Loaded: {names[-1]} (w={weight})")
            else:
                # Fallback to FineWeb
                ds = self._try_load("HuggingFaceFW/fineweb-edu", "sample-10BT")
                if ds:
                    iters.append(iter(ds))
                    weights.append(weight)
                    names.append(f"FineWeb-fallback (w={weight})")
                    print(f"  Fallback to FineWeb for {name} (w={weight})")

        if not iters:
            return

        rng = random.Random(self.seed)
        buffer = []

        while iters:
            probs = [w / sum(weights) for w in weights]
            idx = rng.choices(range(len(iters)), weights=probs, k=1)[0]
            try:
                example = next(iters[idx])
            except StopIteration:
                iters.pop(idx)
                weights.pop(idx)
                names.pop(idx)
                continue

            text = _extract_text(example)
            if not text:
                continue

            tokens = self.tokenizer(text, truncation=False, add_special_tokens=False)["input_ids"]
            buffer.extend(tokens)
            buffer.append(self.tokenizer.eos_token_id)

            while len(buffer) >= self.max_len + 1:
                chunk = buffer[:self.max_len + 1]
                buffer = buffer[self.max_len:]
                yield {
                    "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
                    "labels": torch.tensor(chunk[1:], dtype=torch.long),
                }


# ============================================================================
# Masked retrieval dataset for Phase 2
# ============================================================================

class MaskedRetrievalDataset(IterableDataset):
    """
    Creates sequences where facts are placed early, masked in the middle,
    and queried at the end. Forces SKA to retrieve through its operator.

    Structure:
      [FACT_1] [FACT_2] ... [FACT_N] [DISTRACTOR...] [QUERY_1] [QUERY_2] ...

    The labels for distractor tokens are masked (-100).
    Only fact tokens and query/answer tokens contribute to loss.
    This forces the model to store facts in the operator and retrieve later.
    """
    def __init__(self, tokenizer, max_len, seed=42, n_facts=4, distractor_len=1024):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.seed = seed
        self.n_facts = n_facts
        self.distractor_len = distractor_len

    def _try_load(self, name, subset):
        from datasets import load_dataset
        try:
            if subset:
                ds = load_dataset(name, subset, split="train", streaming=True)
            else:
                ds = load_dataset(name, split="train", streaming=True)
            return ds.shuffle(seed=self.seed, buffer_size=10000)
        except Exception:
            return None

    def __iter__(self):
        # Load source for facts and distractors
        ds = self._try_load("HuggingFaceFW/fineweb-edu", "sample-10BT")
        if ds is None:
            return

        rng = random.Random(self.seed)
        doc_iter = iter(ds)

        while True:
            try:
                # Collect fact documents
                fact_tokens = []
                for _ in range(self.n_facts):
                    doc = next(doc_iter)
                    text = doc.get("text", "")
                    if not text:
                        continue
                    tokens = self.tokenizer(
                        text[:200], truncation=True, max_length=100,
                        add_special_tokens=False,
                    )["input_ids"]
                    fact_tokens.extend(tokens)
                    fact_tokens.append(self.tokenizer.eos_token_id)

                # Collect distractor text
                distractor_tokens = []
                while len(distractor_tokens) < self.distractor_len:
                    doc = next(doc_iter)
                    text = doc.get("text", "")
                    if not text:
                        continue
                    tokens = self.tokenizer(
                        text, truncation=False, add_special_tokens=False,
                    )["input_ids"]
                    distractor_tokens.extend(tokens)

                distractor_tokens = distractor_tokens[:self.distractor_len]

                # Build sequence: facts + distractors + repeat facts (as query targets)
                query_tokens = fact_tokens[:min(len(fact_tokens), 200)]

                total = fact_tokens + distractor_tokens + query_tokens
                if len(total) > self.max_len:
                    total = total[:self.max_len]

                input_ids = torch.tensor(total[:-1], dtype=torch.long)
                labels = torch.tensor(total[1:], dtype=torch.long)

                # Mask distractor labels with -100
                fact_len = len(fact_tokens) - 1  # -1 for shift
                dist_start = fact_len
                dist_end = fact_len + self.distractor_len
                if dist_end < len(labels):
                    labels[dist_start:dist_end] = -100

                yield {"input_ids": input_ids, "labels": labels}

            except StopIteration:
                break


# ============================================================================
# Differential LR parameter groups
# ============================================================================

def build_param_groups(model, args):
    """
    Create parameter groups with differential learning rates.
    SKA > norms > DeltaNet > MLPs
    """
    ska_params = []
    norm_params = []
    deltanet_params = []
    mlp_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        name_lower = name.lower()

        if 'ska_modules' in name or isinstance(param, torch.nn.Parameter) and any(
            x in name for x in ['key_proj', 'query_proj', 'value_proj', 'out_proj', 'eta', 'ssn_gamma']
        ):
            ska_params.append(param)
        elif 'norm' in name_lower or 'layernorm' in name_lower:
            norm_params.append(param)
        elif 'linear_attn' in name_lower or 'conv' in name_lower:
            deltanet_params.append(param)
        elif 'mlp' in name_lower or 'gate_proj' in name_lower or 'up_proj' in name_lower or 'down_proj' in name_lower:
            mlp_params.append(param)
        else:
            other_params.append(param)

    groups = []
    if ska_params:
        groups.append({"params": ska_params, "lr": args.ska_lr, "name": "SKA"})
    if norm_params:
        groups.append({"params": norm_params, "lr": args.norm_lr, "name": "Norms"})
    if deltanet_params:
        groups.append({"params": deltanet_params, "lr": args.deltanet_lr, "name": "DeltaNet"})
    if mlp_params:
        groups.append({"params": mlp_params, "lr": args.mlp_lr, "name": "MLPs"})
    if other_params:
        groups.append({"params": other_params, "lr": args.mlp_lr, "name": "Other"})

    for g in groups:
        n = sum(p.numel() for p in g["params"])
        print(f"  {g['name']}: {n / 1e6:.1f}M params, lr={g['lr']:.1e}")

    return groups


# ============================================================================
# Phase 1: Continued pretraining with differential LR
# ============================================================================

def train_phase1(model, loader, param_groups, args, device):
    print("\n" + "=" * 60)
    print("PHASE 1: Continued Pretraining (differential LR)")
    print("=" * 60)

    from transformers import get_cosine_schedule_with_warmup

    optimizer = torch.optim.AdamW(
        param_groups, betas=(0.9, 0.95), weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, args.warmup_steps, args.phase1_steps,
    )

    model.train()

    # Enable gradient checkpointing to save memory
    if hasattr(model, 'base_model') and hasattr(model.base_model, 'gradient_checkpointing_enable'):
        try:
            model.base_model.gradient_checkpointing_enable()
            print("  Gradient checkpointing enabled")
        except Exception:
            pass

    step = micro = 0
    running_loss = n = 0
    best_loss = float('inf')

    eff_batch = args.batch_size * args.grad_accum
    toks_per_step = eff_batch * args.max_seq_len
    print(f"  Effective batch: {eff_batch}, tokens/step: {toks_per_step:,}")
    print(f"  Total steps: {args.phase1_steps}, total tokens: {toks_per_step * args.phase1_steps / 1e9:.2f}B")

    for batch in loader:
        if step >= args.phase1_steps:
            break

        ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        out = model(input_ids=ids, labels=labels)
        loss = out['loss'] if isinstance(out, dict) else out.loss

        running_loss += loss.item()
        n += 1

        (loss / args.grad_accum).backward()
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(
                [p for g in param_groups for p in g["params"]], 1.0,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

        if step > 0 and step % args.logging_steps == 0 and n > 0:
            avg = running_loss / n
            ppl = math.exp(min(avg, 20))
            lrs = " ".join(f"{g['name']}={optimizer.param_groups[i]['lr']:.1e}"
                          for i, g in enumerate(param_groups))
            print(f"[P1] step {step}/{args.phase1_steps} | "
                  f"loss {avg:.4f} ppl {ppl:.1f} | {lrs}")

            if avg < best_loss:
                best_loss = avg

            running_loss = n = 0

        if step > 0 and step % args.save_steps == 0:
            save_checkpoint(model, step, args.output_dir, "phase1")

    save_checkpoint(model, step, args.output_dir, "phase1_final")
    print(f"Phase 1 complete. Best loss: {best_loss:.4f}")


# ============================================================================
# Phase 2: Masked retrieval training
# ============================================================================

def train_phase2(model, loader, param_groups, args, device):
    print("\n" + "=" * 60)
    print("PHASE 2: Masked Retrieval Training")
    print("=" * 60)

    from transformers import get_cosine_schedule_with_warmup

    # Use higher LR for SKA in this phase since retrieval is the focus
    for g in param_groups:
        if g["name"] == "SKA":
            g["lr"] = args.ska_lr * 2
            print(f"  Boosted SKA lr to {g['lr']:.1e} for retrieval training")

    optimizer = torch.optim.AdamW(
        param_groups, betas=(0.9, 0.95), weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, args.warmup_steps // 2, args.phase2_steps,
    )

    model.train()
    step = micro = 0
    running_loss = n = 0

    for batch in loader:
        if step >= args.phase2_steps:
            break

        ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        out = model(input_ids=ids, labels=labels)
        loss = out['loss'] if isinstance(out, dict) else out.loss

        running_loss += loss.item()
        n += 1

        (loss / args.grad_accum).backward()
        micro += 1

        if micro % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(
                [p for g in param_groups for p in g["params"]], 1.0,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

        if step > 0 and step % args.logging_steps == 0 and n > 0:
            avg = running_loss / n
            ppl = math.exp(min(avg, 20))
            print(f"[P2] step {step}/{args.phase2_steps} | "
                  f"loss {avg:.4f} ppl {ppl:.1f}")
            running_loss = n = 0

        if step > 0 and step % args.save_steps == 0:
            save_checkpoint(model, step, args.output_dir, "phase2")

    save_checkpoint(model, step, args.output_dir, "phase2_final")
    print("Phase 2 complete.")


# ============================================================================
# Checkpoint utilities
# ============================================================================

def save_checkpoint(model, step, output_dir, prefix):
    save_dir = f"{output_dir}/{prefix}_step_{step}"
    os.makedirs(save_dir, exist_ok=True)

    # SKA weights
    torch.save(model.ska_modules.state_dict(), f"{save_dir}/ska_weights.pt")

    # All trained params
    trained = {}
    for name, p in model.base_model.named_parameters():
        if p.requires_grad:
            trained[name] = p.cpu()
    if trained:
        torch.save(trained, f"{save_dir}/trained_params.pt")

    # Config
    import json
    info = {
        "model_name": "Qwen/Qwen3.5-9B",
        "ska_rank": 128,
        "ska_chunk_size": 256,
        "replace_indices": [3, 7, 11, 15, 19, 23, 27, 31],
        "step": step,
        "prefix": prefix,
    }
    with open(f"{save_dir}/ska_config.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"  Saved to {save_dir}")


# ============================================================================
# Main
# ============================================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--ska_rank", type=int, default=128)
    p.add_argument("--ska_chunk_size", type=int, default=256)
    p.add_argument("--output_dir", default="./ska-continued")

    # Phase control
    p.add_argument("--phase", type=int, default=1, choices=[1, 2])

    # Phase 1: continued pretraining steps
    p.add_argument("--phase1_steps", type=int, default=20000)
    # Phase 2: masked retrieval steps
    p.add_argument("--phase2_steps", type=int, default=5000)

    # Differential learning rates
    p.add_argument("--ska_lr", type=float, default=1e-4)
    p.add_argument("--norm_lr", type=float, default=5e-5)
    p.add_argument("--deltanet_lr", type=float, default=1e-5)
    p.add_argument("--mlp_lr", type=float, default=5e-6)

    # Training
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_seq_len", type=int, default=2048)
    p.add_argument("--warmup_steps", type=int, default=300)
    p.add_argument("--logging_steps", type=int, default=25)
    p.add_argument("--save_steps", type=int, default=5000)

    args = p.parse_args()
    device = torch.device("cuda")

    # Load model
    print(f"Loading {args.model}...")
    base = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        attn_implementation="eager", trust_remote_code=True,
    )

    config = SKAFinetuneConfig(
        model_name=args.model, ska_rank=args.ska_rank,
        ska_chunk_size=args.ska_chunk_size,
        replace_layers=[3, 7, 11, 15, 19, 23, 27, 31],
        train_mode="full", kd_weight=0.0,
    )

    student = SKAModel(base, config)

    # Load checkpoint
    ska_path = f"{args.checkpoint}/ska_weights.pt"
    if os.path.exists(ska_path):
        print(f"Loading SKA weights from {ska_path}")
        student.ska_modules.load_state_dict(torch.load(ska_path, map_location="cpu"))

    for fname in ["trained_norms.pt", "trained_params.pt"]:
        fpath = f"{args.checkpoint}/{fname}"
        if os.path.exists(fpath):
            print(f"Loading {fname}")
            student.base_model.load_state_dict(
                torch.load(fpath, map_location="cpu"), strict=False,
            )

    student.remove_frozen_attns()

    # Unfreeze everything
    for param in student.parameters():
        param.requires_grad = True

    student = student.to(device)

    # Build differential LR param groups
    print("\nParameter groups:")
    param_groups = build_param_groups(student, args)

    total_train = sum(p.numel() for g in param_groups for p in g["params"])
    print(f"\nTotal trainable: {total_train / 1e9:.2f}B")

    # Tokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Run phases
    if args.phase <= 1:
        print("\nLoading Phase 1 data...")
        ds1 = MixedDataset(tok, args.max_seq_len)
        loader1 = DataLoader(ds1, batch_size=args.batch_size)
        train_phase1(student, loader1, param_groups, args, device)

    if args.phase <= 2:
        if args.phase == 2:
            # Load Phase 1 final checkpoint
            p1_path = f"{args.output_dir}/phase1_final_step_20000"
            if os.path.exists(f"{p1_path}/ska_weights.pt"):
                student.ska_modules.load_state_dict(
                    torch.load(f"{p1_path}/ska_weights.pt", map_location="cpu"),
                )
                print("Loaded Phase 1 final SKA weights")
            if os.path.exists(f"{p1_path}/trained_params.pt"):
                student.base_model.load_state_dict(
                    torch.load(f"{p1_path}/trained_params.pt", map_location="cpu"),
                    strict=False,
                )
                print("Loaded Phase 1 final trained params")

        print("\nLoading Phase 2 data (masked retrieval)...")
        ds2 = MaskedRetrievalDataset(tok, args.max_seq_len, seed=43)
        loader2 = DataLoader(ds2, batch_size=args.batch_size)
        train_phase2(student, loader2, param_groups, args, device)

    print("\nAll phases complete!")


if __name__ == "__main__":
    main()
