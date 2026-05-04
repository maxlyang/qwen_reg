"""
config.py -- Configuration for SKA fine-tuning with multimodal support.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class SKAFinetuneConfig:

    # --- Base model ---
    model_name: str = "Qwen/Qwen3.5-9B"
    dtype: str = "bfloat16"

    # --- SKA ---
    ska_rank: int = 64
    ska_ridge_eps: float = 1e-3
    ska_scale: float = 1.5
    ska_power_K: int = 2
    ska_chunk_size: int = 64
    ska_backend: str = "auto"
    replace_layers: Optional[List[int]] = None  # None = auto-detect

    # --- What to train ---
    train_mode: str = "ska_and_norms"  # ska_only | ska_and_norms | full

    # --- Loss ---
    kd_weight: float = 0.5
    lm_weight: float = 1.0

    # --- Data mix weights (relative, normalized internally) ---
    # Text-only sources
    fineweb_weight: float = 0.40
    fineweb_name: str = "HuggingFaceFW/fineweb-edu"
    fineweb_subset: str = "sample-10BT"

    code_weight: float = 0.20
    code_name: str = "bigcode/starcoderdata"
    code_subset: Optional[str] = None

    # Multimodal sources (total weight for all VL data)
    mm_weight: float = 0.40

    # Individual VL datasets: (name, subset_or_None, relative_weight_within_mm)
    mm_sources: List[Tuple[str, Optional[str], float]] = field(default_factory=lambda: [
        ("HuggingFaceM4/the_cauldron", "aokvqa", 0.30),
        ("HuggingFaceM4/the_cauldron", "vqav2", 0.25),
        ("HuggingFaceM4/the_cauldron", "chartqa", 0.15),
        ("HuggingFaceM4/the_cauldron", "docvqa", 0.15),
        ("HuggingFaceM4/the_cauldron", "ai2d", 0.15),
    ])

    # --- Training ---
    max_seq_len: int = 4096
    per_device_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_steps: int = 500
    max_steps: int = 20000
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    correct_labels: bool = False  # True = labels=input_ids (correct); False = pre-shifted (legacy)

    # --- Infra ---
    output_dir: str = "./ska-finetune-output"
    logging_steps: int = 10
    save_steps: int = 1000
    wandb_project: str = "ska-finetune"
    seed: int = 42
