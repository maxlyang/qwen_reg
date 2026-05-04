from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class ExperimentConfig:
    model_name: str = "Qwen/Qwen3.5-9B"
    dtype: str = "bfloat16"
    train_mode: str = "ska_and_norms"

    ska_rank: int = 64
    ska_chunk_size: int = 64
    ska_power_K: int = 2
    ska_ridge_eps: float = 1e-3
    ska_scale: float = 1.5
    ska_backend: str = "auto"

    init_mode: str = "random"  # warm | random
    norm_mode: str = "none"  # none | std | rlax
    gamma_min: float = 0.25
    gamma_max: float = 1.0
    sigma_floor: float = 0.75
    power_norm_iters: int = 6

    kd_weight: float = 0.5
    lm_weight: float = 1.0
    fineweb_weight: float = 0.40
    code_weight: float = 0.20
    mm_weight: float = 0.0

    spec_reg: str = "off"  # off | dist1 | sigmax
    spec_lambda: float = 0.0
    ortho_reg: str = "off"  # off | soft | srip
    ortho_lambda: float = 0.0
    ortho_on: str = "key"  # key | key_query

    max_steps: int = 200
    batch_size: int = 1
    grad_accum: int = 1
    max_seq_len: int = 512
    warmup_steps: int = 10
    lr: float = 2e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    logging_steps: int = 10
    save_steps: int = 100
    save_checkpoint: bool = False
    health_log_steps: int = 10
    max_metric_matrices: int = 64

    correct_labels: bool = False  # True = labels=input_ids (correct); False = pre-shifted (legacy)

    output_dir: str = "./qwen_ska_reg/results"
    run_name: str = "debug_run"
    seed: int = 42
    resume: str | None = None
    device: str = "auto"

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir)

    @property
    def json_dir(self) -> Path:
        return self.run_dir / "json"

    @property
    def plot_dir(self) -> Path:
        return self.run_dir / "plots"

    @property
    def checkpoints_dir(self) -> Path:
        return self.run_dir / "checkpoints" / self.run_name


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run one Qwen+SKA regularization experiment.")
    p.add_argument("--model_name", default=ExperimentConfig.model_name)
    p.add_argument("--dtype", default=ExperimentConfig.dtype, choices=["bfloat16", "float16", "float32"])
    p.add_argument("--train_mode", default=ExperimentConfig.train_mode, choices=["ska_only", "ska_and_norms", "full"])

    p.add_argument("--ska_rank", type=int, default=ExperimentConfig.ska_rank)
    p.add_argument("--ska_chunk_size", type=int, default=ExperimentConfig.ska_chunk_size)
    p.add_argument("--ska_power_K", type=int, default=ExperimentConfig.ska_power_K)
    p.add_argument("--ska_ridge_eps", type=float, default=ExperimentConfig.ska_ridge_eps)
    p.add_argument("--ska_scale", type=float, default=ExperimentConfig.ska_scale)
    p.add_argument("--ska_backend", default=ExperimentConfig.ska_backend)

    p.add_argument("--init_mode", default=ExperimentConfig.init_mode, choices=["warm", "random"])
    p.add_argument("--norm_mode", default=ExperimentConfig.norm_mode, choices=["none", "std", "rlax"])
    p.add_argument("--gamma_min", type=float, default=ExperimentConfig.gamma_min)
    p.add_argument("--gamma_max", type=float, default=ExperimentConfig.gamma_max)
    p.add_argument("--sigma_floor", type=float, default=ExperimentConfig.sigma_floor)
    p.add_argument("--power_norm_iters", type=int, default=ExperimentConfig.power_norm_iters)

    p.add_argument("--kd_weight", type=float, default=ExperimentConfig.kd_weight)
    p.add_argument("--lm_weight", type=float, default=ExperimentConfig.lm_weight)
    p.add_argument("--fineweb_weight", type=float, default=ExperimentConfig.fineweb_weight)
    p.add_argument("--code_weight", type=float, default=ExperimentConfig.code_weight)
    p.add_argument("--mm_weight", type=float, default=ExperimentConfig.mm_weight)

    p.add_argument("--spec_reg", default=ExperimentConfig.spec_reg, choices=["off", "dist1", "sigmax"])
    p.add_argument("--spec_lambda", type=float, default=ExperimentConfig.spec_lambda)
    p.add_argument("--ortho_reg", default=ExperimentConfig.ortho_reg, choices=["off", "soft", "srip"])
    p.add_argument("--ortho_lambda", type=float, default=ExperimentConfig.ortho_lambda)
    p.add_argument("--ortho_on", default=ExperimentConfig.ortho_on, choices=["key", "key_query"])

    p.add_argument("--max_steps", type=int, default=ExperimentConfig.max_steps)
    p.add_argument("--batch_size", type=int, default=ExperimentConfig.batch_size)
    p.add_argument("--grad_accum", type=int, default=ExperimentConfig.grad_accum)
    p.add_argument("--max_seq_len", type=int, default=ExperimentConfig.max_seq_len)
    p.add_argument("--warmup_steps", type=int, default=ExperimentConfig.warmup_steps)
    p.add_argument("--lr", type=float, default=ExperimentConfig.lr)
    p.add_argument("--weight_decay", type=float, default=ExperimentConfig.weight_decay)
    p.add_argument("--max_grad_norm", type=float, default=ExperimentConfig.max_grad_norm)

    p.add_argument("--logging_steps", type=int, default=ExperimentConfig.logging_steps)
    p.add_argument("--save_steps", type=int, default=ExperimentConfig.save_steps)
    p.add_argument("--save_checkpoint", action="store_true", default=False)
    p.add_argument("--health_log_steps", type=int, default=ExperimentConfig.health_log_steps)
    p.add_argument("--max_metric_matrices", type=int, default=ExperimentConfig.max_metric_matrices)

    p.add_argument("--correct_labels", action="store_true", default=False)
    p.add_argument("--output_dir", default=ExperimentConfig.output_dir)
    p.add_argument("--run_name", default=ExperimentConfig.run_name)
    p.add_argument("--seed", type=int, default=ExperimentConfig.seed)
    p.add_argument("--resume", default=ExperimentConfig.resume)
    p.add_argument("--device", default=ExperimentConfig.device)
    return p


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(**vars(args))


def config_to_dict(config: ExperimentConfig) -> dict:
    return asdict(config)

