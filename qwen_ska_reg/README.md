# Qwen+SKA Regularization Harness

Research harness for running one Qwen+SKA experiment at a time with configurable initialization, normalization, and regularization.

## Quick start

```bash
python3 -m qwen_ska_reg.run_experiment --run_name my_run --mm_weight 0 --max_steps 200
```

Results land in `results/json/<run_name>.json`. Plot with:

```bash
python3 -m qwen_ska_reg.display qwen_ska_reg/results/json/my_run.json
```

---

## Flags

### Initialization

| Flag | Choices | Default | Description |
|---|---|---|---|
| `--init_mode` | `random` `warm` | `random` | Random: SKA weights drawn from seed. Warm: load SVD-initialized weights from `.runtime/warm_init_cache/r{rank}.pt`, built once on first use. |
| `--seed` | int | `42` | Random seed for reproducible random init and data shuffling. |

### Spectral normalization

Controls how the Koopman operator A_w is scaled at each forward pass.

| Flag | Choices | Default | Description |
|---|---|---|---|
| `--norm_mode` | `none` `std` `rlax` | `none` | `none`: no scaling. `std`: divide by σ_max. `rlax`: divide by σ_max then multiply by learnable γ ∈ [gamma_min, gamma_max]. |
| `--gamma_min` | float | `0.25` | Lower bound of γ for `rlax` mode. |
| `--gamma_max` | float | `1.0` | Upper bound of γ for `rlax` mode. |
| `--sigma_floor` | float | `0.75` | Floor on σ_max before dividing (prevents over-amplification of small operators). Used by `std` and `rlax`. |
| `--power_norm_iters` | int | `6` | Power iteration steps for estimating σ_max. |

### Spectral regularization

Adds a loss penalty on the singular values of A_w.

| Flag | Choices | Default | Description |
|---|---|---|---|
| `--spec_reg` | `off` `dist1` `sigmax` | `off` | `dist1`: penalize (1 − σ_max)², pushing spectral radius toward 1. `sigmax`: penalize σ_max², shrinking the operator. |
| `--spec_lambda` | float | `0.0` | Weight of the spectral regularization loss. Must be > 0 for `spec_reg` to have any effect. |

### Orthogonal regularization

Penalizes deviation of projection weight matrices from orthonormality.

| Flag | Choices | Default | Description |
|---|---|---|---|
| `--ortho_reg` | `off` `soft` `srip` | `off` | `soft`: penalize ‖WW⊤ − I‖²_F (Frobenius, all directions equally). `srip`: penalize σ_max(WW⊤ − I) (spectral, worst direction only). |
| `--ortho_lambda` | float | `0.0` | Weight of the orthogonal regularization loss. Must be > 0 to have any effect. |
| `--ortho_on` | `key` `key_query` | `key` | Which projections to regularize: key only, or both key and query. |

### Loss weights and data mix

| Flag | Default | Description |
|---|---|---|
| `--lm_weight` | `1.0` | Weight of next-token prediction loss. |
| `--kd_weight` | `0.5` | Weight of knowledge distillation loss (SKA vs frozen attention MSE). |
| `--fineweb_weight` | `0.40` | Sampling weight for FineWeb-Edu text data. |
| `--code_weight` | `0.20` | Sampling weight for StarCoder code data. |
| `--mm_weight` | `0.0` | Sampling weight for multimodal data. Pass `0` to disable (recommended). |

### Training

| Flag | Default | Description |
|---|---|---|
| `--max_steps` | `200` | Total optimizer steps. |
| `--batch_size` | `1` | Per-device batch size. |
| `--grad_accum` | `1` | Gradient accumulation steps. Effective batch = batch_size × grad_accum. |
| `--max_seq_len` | `512` | Token sequence length. |
| `--lr` | `2e-4` | Peak learning rate (cosine schedule with warmup). |
| `--warmup_steps` | `10` | Linear warmup steps. |
| `--weight_decay` | `0.01` | AdamW weight decay. |
| `--max_grad_norm` | `1.0` | Gradient clipping norm. |

### Logging and output

| Flag | Default | Description |
|---|---|---|
| `--run_name` | `debug_run` | Name for this run. Determines output JSON filename and checkpoint subdirectory. |
| `--output_dir` | `./qwen_ska_reg/results` | Root directory for JSON, plots, and checkpoints. |
| `--logging_steps` | `10` | Print training stats every N steps. |
| `--health_log_steps` | `10` | Record health metrics (condition number, spectral radius, ortho residual) every N steps. |
| `--save_checkpoint` | flag | Off by default. Pass to save SKA weights to `results/checkpoints/<run_name>/final/` (~500 MB). |
| `--save_steps` | `100` | If `--save_checkpoint` is set, also save mid-run every N steps. |
| `--max_metric_matrices` | `64` | Cap on how many SKA modules are measured per health log (for speed). |
| `--resume` | `None` | Path to a checkpoint directory to resume from. |
| `--device` | `auto` | `auto` selects CUDA if available, else CPU. |

### Model and SKA architecture

These rarely need changing.

| Flag | Default | Description |
|---|---|---|
| `--model_name` | `Qwen/Qwen3.5-9B` | HuggingFace model ID. |
| `--dtype` | `bfloat16` | Model dtype (`bfloat16` / `float16` / `float32`). |
| `--train_mode` | `ska_and_norms` | What to train: `ska_only`, `ska_and_norms` (SKA + LayerNorms), or `full`. |
| `--ska_rank` | `64` | Rank of SKA key/query projections per head. |
| `--ska_chunk_size` | `64` | Chunk size for block-causal SKA computation. |
| `--ska_power_K` | `2` | Power iteration steps inside the SKA operator. |
| `--ska_ridge_eps` | `1e-3` | Ridge regularization for Gram matrix inversion. |
| `--ska_scale` | `1.5` | Output scale factor η on SKA output. |
| `--ska_backend` | `auto` | CUDA kernel backend selection. |

---

## What gets logged

Each run writes `results/json/<run_name>.json` with the run config and a checkpoint array. Each checkpoint entry records:

- `loss`, `lm_loss`, `kd_loss`, `spec_reg_loss`, `ortho_reg_loss`, `ppl`
- `condition_number_mean/max` — Gram matrix conditioning
- `spectral_radius_mean/max` — A_w spectral radius
- `ortho_residual_mean/max` — ‖WW⊤ − I‖ for key projections

## CPU smoke tests

```bash
python3 -m qwen_ska_reg.smoke_test
```

Validates config parsing, model construction, regularizers, metrics, JSON logging, and plotting without hitting a GPU or HuggingFace.
