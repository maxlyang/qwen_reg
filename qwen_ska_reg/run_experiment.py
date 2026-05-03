from __future__ import annotations

import os
from pathlib import Path

# Pin HF cache to repo-local .runtime/ before huggingface_hub is imported.
# huggingface_hub freezes HF_HOME and HF_HUB_CACHE at module import time,
# so this must happen before any transformers/HF import.
_hf_cache = Path(__file__).resolve().parent.parent / ".runtime" / "hf_cache"
os.environ.setdefault("HF_HOME", str(_hf_cache))
os.environ.setdefault("HF_HUB_CACHE", str(_hf_cache / "hub"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_hf_cache / "hub"))
del _hf_cache

import json
import math

import torch
from transformers import get_cosine_schedule_with_warmup

from qwen_ska_reg.config import build_arg_parser, config_from_args, config_to_dict
from qwen_ska_reg.flexible_model import load_runtime
from qwen_ska_reg.metrics import measure_health_metrics
from qwen_ska_reg.regularizers import build_regularizers
from ska_distill.model import save_ska_checkpoint


def _ensure_dirs(cfg):
    cfg.json_dir.mkdir(parents=True, exist_ok=True)
    cfg.plot_dir.mkdir(parents=True, exist_ok=True)
    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)


def _result_path(cfg):
    return cfg.json_dir / f"{cfg.run_name}.json"


def _save_results(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def main():
    args = build_arg_parser().parse_args()
    cfg = config_from_args(args)
    _ensure_dirs(cfg)

    torch.manual_seed(cfg.seed)
    ska_model, _tokenizer, _processor, data_loader, device = load_runtime(cfg)
    spec_reg, ortho_reg = build_regularizers(cfg)

    trainable = [p for p in ska_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=cfg.warmup_steps, num_training_steps=cfg.max_steps)

    results = {
        "config": config_to_dict(cfg),
        "checkpoints": [],
    }
    result_path = _result_path(cfg)

    ska_model.train()
    step = 0
    micro = 0
    running = {"loss": 0.0, "lm": 0.0, "kd": 0.0, "spec": 0.0, "ortho": 0.0, "n": 0}
    last_health = {}

    for batch in data_loader:
        if step >= cfg.max_steps:
            break

        batch.pop("_type", None)
        model_inputs = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

        outputs = ska_model(**model_inputs)
        hidden_states = ska_model.get_cached_ska_inputs()
        spec_loss = spec_reg(ska_model.ska_modules, hidden_states) if spec_reg is not None else torch.zeros((), device=device)
        ortho_loss = ortho_reg(ska_model.ska_modules, hidden_states) if ortho_reg is not None else torch.zeros((), device=device)
        total_loss = outputs["loss"] + spec_loss + ortho_loss

        running["loss"] += total_loss.item()
        running["lm"] += outputs["lm_loss"]
        running["kd"] += outputs["kd_loss"]
        running["spec"] += spec_loss.item()
        running["ortho"] += ortho_loss.item()
        running["n"] += 1

        (total_loss / cfg.grad_accum).backward()
        micro += 1

        if micro % cfg.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % cfg.logging_steps == 0:
                n = max(running["n"], 1)
                avg_loss = running["loss"] / n
                avg_lm = running["lm"] / n
                avg_kd = running["kd"] / n
                avg_spec = running["spec"] / n
                avg_ortho = running["ortho"] / n
                ppl = math.exp(min(avg_lm, 20))
                cond  = last_health.get("condition_number_mean", float("nan"))
                sr    = last_health.get("spectral_radius_mean",  float("nan"))
                ortho_res = last_health.get("ortho_residual_mean", float("nan"))
                print(
                    f"step {step}/{cfg.max_steps} | loss {avg_loss:.4f} "
                    f"(lm={avg_lm:.4f} kd={avg_kd:.5f} spec={avg_spec:.5f} ortho={avg_ortho:.5f}) | ppl {ppl:.2f} "
                    f"| cond={cond:.2f} sr={sr:.4f} orth={ortho_res:.4f}"
                )
                running = {"loss": 0.0, "lm": 0.0, "kd": 0.0, "spec": 0.0, "ortho": 0.0, "n": 0}

            if step % cfg.health_log_steps == 0:
                avg_lm = outputs["lm_loss"]
                entry = {
                    "step": step,
                    "loss": float(total_loss.item()),
                    "lm_loss": float(outputs["lm_loss"]),
                    "kd_loss": float(outputs["kd_loss"]),
                    "spec_reg_loss": float(spec_loss.item()),
                    "ortho_reg_loss": float(ortho_loss.item()),
                    "ppl": float(math.exp(min(avg_lm, 20))),
                }
                last_health = measure_health_metrics(ska_model, max_matrices=cfg.max_metric_matrices)
                entry.update(last_health)
                results["checkpoints"].append(entry)
                _save_results(result_path, results)

            if step % cfg.save_steps == 0:
                save_ska_checkpoint(ska_model, str(cfg.checkpoints_dir / f"step_{step}"))

    save_ska_checkpoint(ska_model, str(cfg.checkpoints_dir / "final"))
    _save_results(result_path, results)
    print(f"saved results to {result_path}")


if __name__ == "__main__":
    main()

