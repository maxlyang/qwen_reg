"""
train.py -- Fine-tune Qwen3.5-9B with SKA replacing full-attention layers.

Data mix: FineWeb (text) + StarCoder (code) + the_cauldron (multimodal)
Loss: LM cross-entropy + KD (MSE to frozen attention)

Usage:
  # Full pipeline on B200
  python -m ska_distill.train --model Qwen/Qwen3.5-9B --wandb

  # Text-only (skip multimodal for fast iteration)
  python -m ska_distill.train --model Qwen/Qwen3.5-9B --mm_weight 0

  # Custom mix
  python -m ska_distill.train --model Qwen/Qwen3.5-9B \
      --fineweb_weight 0.4 --code_weight 0.2 --mm_weight 0.4
"""

import os
import math
import argparse
from pathlib import Path

_hf_cache = Path(__file__).resolve().parent.parent / ".runtime" / "hf_cache"
os.environ.setdefault("HF_HOME", str(_hf_cache))
os.environ.setdefault("HF_HUB_CACHE", str(_hf_cache / "hub"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_hf_cache / "hub"))
del _hf_cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
from ska_distill.config import SKAFinetuneConfig
from ska_distill.model import SKAModel, save_ska_checkpoint
from ska_distill.data import build_data_pipeline


def train(ska_model, data_loader, config, device, args):
    eff_batch = config.per_device_batch_size * config.gradient_accumulation_steps
    toks_per_step = eff_batch * config.max_seq_len

    print("\n" + "="*60)
    print(f"Training: {config.model_name} with SKA")
    print(f"  mode={config.train_mode}, steps={config.max_steps}")
    print(f"  loss = {config.lm_weight}×LM + {config.kd_weight}×KD")
    print(f"  data = {config.fineweb_weight:.0%} fineweb + "
          f"{config.code_weight:.0%} code + {config.mm_weight:.0%} multimodal")
    total_tokens = toks_per_step * config.max_steps
    print(f"  tokens/step≈{toks_per_step:,}, total≈{total_tokens/1e9:.1f}B")
    print("="*60 + "\n")

    trainable = [p for p in ska_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=config.learning_rate,
        betas=(0.9, 0.95), weight_decay=config.weight_decay,
    )

    from transformers import get_cosine_schedule_with_warmup
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=config.warmup_steps,
        num_training_steps=config.max_steps,
    )

    if args.deepspeed:
        import deepspeed
        ska_model, optimizer, _, scheduler = deepspeed.initialize(
            model=ska_model, optimizer=optimizer,
            lr_scheduler=scheduler, config=args.deepspeed,
        )
        device = ska_model.device

    ska_model.train()
    step = 0
    micro_step = 0
    running = {"loss": 0, "lm": 0, "kd": 0, "n": 0, "text_batches": 0, "mm_batches": 0}
    last_logged = last_saved = -1
    best_loss = float('inf')

    for batch in data_loader:
        if step >= config.max_steps:
            break

        batch_type = batch.pop("_type", "text")

        # Move tensors to device
        model_inputs = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                model_inputs[k] = v.to(device)

        outputs = ska_model(**model_inputs)
        loss = outputs['loss']

        running["loss"] += loss.item()
        running["lm"] += outputs['lm_loss']
        running["kd"] += outputs['kd_loss']
        running["n"] += 1
        if batch_type == "text":
            running["text_batches"] += 1
        else:
            running["mm_batches"] += 1

        if args.deepspeed:
            ska_model.backward(loss)
            ska_model.step()
            if ska_model.is_gradient_accumulation_boundary():
                step += 1
        else:
            loss = loss / config.gradient_accumulation_steps
            loss.backward()
            micro_step += 1
            if micro_step % config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

        # Logging
        if step > 0 and step % config.logging_steps == 0 and step != last_logged:
            last_logged = step
            n = running["n"]
            avg_loss = running["loss"] / n
            avg_lm = running["lm"] / n
            avg_kd = running["kd"] / n
            ppl = math.exp(min(avg_lm, 20))
            lr = optimizer.param_groups[0]["lr"]
            txt_n = running["text_batches"]
            mm_n = running["mm_batches"]
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            if rank == 0:
                print(f"step {step}/{config.max_steps} | "
                      f"loss {avg_loss:.4f} (lm={avg_lm:.4f} kd={avg_kd:.5f}) | "
                      f"ppl {ppl:.1f} | lr {lr:.2e} | "
                      f"batches: {txt_n}T+{mm_n}V")

                if args.wandb:
                    import wandb
                    wandb.log({
                        "loss": avg_loss, "lm_loss": avg_lm, "kd_loss": avg_kd,
                        "ppl": ppl, "lr": lr,
                        "text_batch_frac": txt_n / max(n, 1),
                        "mm_batch_frac": mm_n / max(n, 1),
                    }, step=step)

                if avg_loss < best_loss:
                    best_loss = avg_loss

            running = {"loss": 0, "lm": 0, "kd": 0, "n": 0,
                       "text_batches": 0, "mm_batches": 0}

        # Save
        if step > 0 and step % config.save_steps == 0 and step != last_saved:
            last_saved = step
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            if rank == 0:
                m = ska_model.module if hasattr(ska_model, 'module') else ska_model
                save_ska_checkpoint(m, os.path.join(config.output_dir, f"step_{step}"))

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if rank == 0:
        m = ska_model.module if hasattr(ska_model, 'module') else ska_model
        save_ska_checkpoint(m, os.path.join(config.output_dir, "final"))
        print(f"\nDone. Best loss: {best_loss:.4f}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="Qwen/Qwen3.5-9B")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--layers", type=int, nargs="*", default=None)
    p.add_argument("--train_mode", type=str, default="ska_and_norms")

    p.add_argument("--ska_rank", type=int, default=64)
    p.add_argument("--ska_chunk_size", type=int, default=64)

    p.add_argument("--kd_weight", type=float, default=0.5)
    p.add_argument("--lm_weight", type=float, default=1.0)
    p.add_argument("--fineweb_weight", type=float, default=0.40)
    p.add_argument("--code_weight", type=float, default=0.20)
    p.add_argument("--mm_weight", type=float, default=0.40)

    p.add_argument("--max_steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_seq_len", type=int, default=4096)
    p.add_argument("--warmup_steps", type=int, default=500)

    p.add_argument("--output_dir", type=str, default="./ska-finetune-output")
    p.add_argument("--deepspeed", type=str, default=None)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="ska-finetune")
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--local_rank", type=int, default=-1)
    p.add_argument("--resume", type=str, default=None)

    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    config = SKAFinetuneConfig(
        model_name=args.model, dtype=args.dtype,
        ska_rank=args.ska_rank, ska_chunk_size=args.ska_chunk_size,
        replace_layers=args.layers, train_mode=args.train_mode,
        kd_weight=args.kd_weight, lm_weight=args.lm_weight,
        fineweb_weight=args.fineweb_weight,
        code_weight=args.code_weight, mm_weight=args.mm_weight,
        max_seq_len=args.max_seq_len,
        per_device_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, warmup_steps=args.warmup_steps,
        max_steps=args.max_steps, output_dir=args.output_dir,
        logging_steps=args.logging_steps, save_steps=args.save_steps,
        wandb_project=args.wandb_project, seed=args.seed,
    )

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    print(f"Loading {config.model_name} ({config.dtype})")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.model_name, torch_dtype=dtype_map[config.dtype],
        attn_implementation="eager", trust_remote_code=True,
    )

    # Tokenizer + processor
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load processor for multimodal (handles image preprocessing + chat template)
    processor = None
    if config.mm_weight > 0:
        try:
            processor = AutoProcessor.from_pretrained(config.model_name, trust_remote_code=True)
            print(f"Loaded multimodal processor for {config.model_name}")
        except Exception as e:
            print(f"Warning: could not load processor ({e}), disabling multimodal")
            config.mm_weight = 0

    # Build SKA model
    ska_model = SKAModel(base_model, config).to(device)

    # Resume
    if args.resume:
        print(f"Resuming from {args.resume}")
        ska_state = torch.load(f"{args.resume}/ska_weights.pt", map_location=device)
        ska_model.ska_modules.load_state_dict(ska_state)
        norms_path = f"{args.resume}/trained_norms.pt"
        if os.path.exists(norms_path):
            ska_model.base_model.load_state_dict(
                torch.load(norms_path, map_location=device), strict=False,
            )

    # Data pipeline
    data_loader = build_data_pipeline(config, tokenizer, processor)

    # Wandb
    if args.wandb:
        import wandb
        wandb.init(project=config.wandb_project, config=vars(config))

    # Train
    train(ska_model, data_loader, config, device, args)


if __name__ == "__main__":
    main()
