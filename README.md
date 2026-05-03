# Qwen + SKA Repo

This repo has two layers:

- `ska_distill/`: the core pure Qwen+SKA implementation
- `qwen_ska_reg/`: the research harness for running one regularized experiment at a time

If your goal is to study normalization and regularization variants while keeping the current pure-SKA Qwen integration, the folder you should use is:

```bash
python3 -m qwen_ska_reg.run_experiment
```

## Core repo files

These are the base implementation files reused by the experiment harness:

- `ska_distill/model.py`: replaces Qwen full-attention layers with SKA modules
- `ska_distill/ska.py`: core SKA operator implementation
- `ska_implicit.py`: implicit backward pass used underneath SKA
- `ska_distill/warm_init.py`: initializes SKA from Qwen attention weights
- `ska_distill/data.py`: data pipeline

These files remain the source of truth for how the model is built and trained.

## Research harness

The new `qwen_ska_reg/` folder adds:

- `flexible_model.py`: builds the experiment model and swaps in flexible SKA normalization
- `regularizers.py`: distance-to-1, sigma-max, soft-ortho, and SRIP penalties
- `metrics.py`: internal health metric extraction
- `run_experiment.py`: runs one experiment and logs metrics to JSON
- `display.py`: plots one result JSON
- `config.py`: experiment config
- `smoke_test.py`: CPU-only validation checks

## Typical workflow

### 1. Set up environment

Install at least:

```bash
pip install torch transformers datasets accelerate sentencepiece safetensors pillow matplotlib triton wandb deepspeed
```

If you will run on a cluster, set a persistent Hugging Face cache:

```bash
export HF_HOME=/path/to/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
huggingface-cli login
```

### 2. Run one experiment

Example:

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

This:

1. loads the pretrained Qwen model
2. replaces its full-attention layers with SKA
3. initializes SKA weights randomly by default (pass `--init_mode warm` to load from `.runtime/warm_init_cache/r{rank}.pt` instead, built once on first warm run)
4. applies the selected normalization mode
5. trains with the selected regularizers
6. logs internal health metrics every `health_log_steps`

### 3. Inspect results

Each run writes one JSON file under:

```text
qwen_ska_reg/results/json/
```

Plot it with:

```bash
python3 -m qwen_ska_reg.display qwen_ska_reg/results/json/norm_dist1.json
```

Plots are written under:

```text
qwen_ska_reg/results/plots/
```

## CPU smoke tests

Before going to remote GPU, you can validate the experiment layer locally:

```bash
python3 -m qwen_ska_reg.smoke_test
```

This checks:

- config parsing
- flexible SKA model construction on a tiny fake transformer
- regularizer computation
- internal metric extraction
- result JSON handling
- plot generation

It does not train Qwen or hit Hugging Face.

## Notes

- The repo is still Qwen3.5-9B-centric.
- For repeated cluster runs, the base Hugging Face model should come from cache after the first load.
- `qwen_ska_reg/` is intentionally modular and mostly independent so regularization experiments do not require turning the base implementation into experiment code.
