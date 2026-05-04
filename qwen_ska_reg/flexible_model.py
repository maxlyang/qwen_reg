from __future__ import annotations

import os
from pathlib import Path

# Redirect HF cache into the project tree so downloads never land in ~/.cache
_hf_cache = Path(__file__).resolve().parent.parent / ".runtime" / "hf_cache"
os.environ.setdefault("HF_HOME", str(_hf_cache))
os.environ.setdefault("HF_HUB_CACHE", str(_hf_cache / "hub"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(_hf_cache / "hub"))
del _hf_cache

import torch
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

from ska_distill.config import SKAFinetuneConfig
from ska_distill.data import build_data_pipeline
from ska_distill.model import SKAModel
from qwen_ska_reg.config import ExperimentConfig
from qwen_ska_reg.ska_flexible import FlexibleSKAModule


def _dtype_from_name(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def make_base_config(cfg: ExperimentConfig) -> SKAFinetuneConfig:
    return SKAFinetuneConfig(
        model_name=cfg.model_name,
        dtype=cfg.dtype,
        ska_rank=cfg.ska_rank,
        ska_ridge_eps=cfg.ska_ridge_eps,
        ska_scale=cfg.ska_scale,
        ska_power_K=cfg.ska_power_K,
        ska_chunk_size=cfg.ska_chunk_size,
        ska_backend=cfg.ska_backend,
        train_mode=cfg.train_mode,
        kd_weight=cfg.kd_weight,
        lm_weight=cfg.lm_weight,
        fineweb_weight=cfg.fineweb_weight,
        code_weight=cfg.code_weight,
        mm_weight=cfg.mm_weight,
        max_seq_len=cfg.max_seq_len,
        per_device_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        warmup_steps=cfg.warmup_steps,
        max_steps=cfg.max_steps,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        output_dir=str(cfg.checkpoints_dir),
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        seed=cfg.seed,
        correct_labels=cfg.correct_labels,
    )


def build_ska_model_from_base(base_model, cfg: ExperimentConfig) -> SKAModel:
    base_cfg = make_base_config(cfg)
    ska_kwargs = {
        "norm_mode": cfg.norm_mode,
        "gamma_min": cfg.gamma_min,
        "gamma_max": cfg.gamma_max,
        "sigma_floor": cfg.sigma_floor,
        "power_norm_iters": cfg.power_norm_iters,
    }
    return SKAModel(base_model, base_cfg, ska_cls=FlexibleSKAModule, ska_kwargs=ska_kwargs, skip_warm_init=True)


def select_device(cfg: ExperimentConfig) -> torch.device:
    if cfg.device != "auto":
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_runtime(cfg: ExperimentConfig):
    dtype = _dtype_from_name(cfg.dtype)
    device = select_device(cfg)

    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=dtype,
        attn_implementation="eager",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    processor = None
    if cfg.mm_weight > 0:
        try:
            processor = AutoProcessor.from_pretrained(cfg.model_name, trust_remote_code=True)
        except Exception:
            processor = None

    ska_model = build_ska_model_from_base(base_model, cfg)

    if cfg.init_mode == "warm":
        _cache_dir = Path(__file__).resolve().parent.parent / ".runtime" / "warm_init_cache"
        _cache_path = _cache_dir / f"r{cfg.ska_rank}.pt"

        if _cache_path.exists():
            ska_model.ska_modules.load_state_dict(torch.load(_cache_path, map_location="cpu"))
        else:
            print(f"Warm init cache not found at {_cache_path} — running warm init (this will take a while)...")
            from ska_distill.warm_init import warm_init_ska_from_attention
            warm_init_ska_from_attention(
                base_model, ska_model.ska_modules, ska_model.replace_indices,
                rank=cfg.ska_rank, verbose=True,
                attn_dict=dict(ska_model.frozen_attns),
            )
            _cache_dir.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.cpu() for k, v in ska_model.ska_modules.state_dict().items()}, _cache_path)
            print(f"Warm init cache saved to {_cache_path}")
    else:
        print(f"init_mode=random: using randomly initialized SKA weights (seed={cfg.seed})")

    ska_model = ska_model.to(device)

    if cfg.resume:
        ska_state = torch.load(os.path.join(cfg.resume, "ska_weights.pt"), map_location=device)
        ska_model.ska_modules.load_state_dict(ska_state)
        for fname in ("trained_norms.pt", "trained_params.pt"):
            fpath = os.path.join(cfg.resume, fname)
            if os.path.exists(fpath):
                ska_model.base_model.load_state_dict(torch.load(fpath, map_location=device), strict=False)

    data_loader = build_data_pipeline(make_base_config(cfg), tokenizer, processor)
    return ska_model, tokenizer, processor, data_loader, device

