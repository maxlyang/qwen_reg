# Qwen+SKA Regularization Harness

This folder is the research layer for running one pure Qwen+SKA experiment at a time with different regularization settings.

It reuses the core repo for:

- Qwen attention replacement: `ska_distill/model.py`
- SKA operator and implicit backward: `ska_distill/ska.py`, `ska_implicit.py`
- warm init: `ska_distill/warm_init.py`
- data pipeline: `ska_distill/data.py`

It adds:

- `flexible_model.py`: loads Qwen and builds a pure SKA model with switchable normalization
- `regularizers.py`: distance-to-1, sigma-max, soft-ortho, and SRIP penalties
- `metrics.py`: internal health metrics
- `run_experiment.py`: one-run training script that logs results to JSON and the terminal
- `display.py`: plot one result JSON
- `config.py`: experiment configuration

## Typical workflow

Warm initialization (SVD over attention weights) is cached at `.runtime/warm_init_cache/r{rank}.pt` after the first run and reused for all subsequent experiments. If the cache is missing, a message is printed and warm init runs once, saving the cache automatically.

Run one experiment:

```bash
python3 -m qwen_ska_reg.run_experiment \
  --run_name norm_dist1 \
  --norm_mode norm \
  --spec_reg dist1 \
  --spec_lambda 0.01 \
  --ortho_reg soft \
  --ortho_lambda 0.01 \
  --mm_weight 0 \
  --max_steps 20000
```

By default no SKA checkpoint is written (saves ~500 MB per run). Pass `--save_checkpoint` to write `results/checkpoints/<run_name>/final/ska_weights.pt`.

Plot the result:

```bash
python3 -m qwen_ska_reg.display qwen_ska_reg/results/json/norm_dist1.json
```

## What gets logged

Each run writes one JSON file under `results/json/` containing:

- run configuration
- step-by-step checkpoints

Each checkpoint records:

- loss
- lm loss
- kd loss
- perplexity
- spec regularizer loss
- ortho regularizer loss
- mean/max Gram condition number
- mean/max spectral radius
- mean/max key orthogonality residual

## CPU smoke tests

For local non-GPU validation, run:

```bash
python3 -m qwen_ska_reg.smoke_test
```

This does not train Qwen. It validates:

- config parsing
- flexible model construction on a tiny fake model
- regularizer computation
- metric extraction
- JSON logging
- plot generation

