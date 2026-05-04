# Qwen + SKA Regularization Experiments

## Handoff status (for Max)

**What is working:**
- Full experiment pipeline runs end-to-end on the GPU cluster
- Grapher (`display.py`) produces per-run and multi-run comparison plots
- Several experiments have already been run and results are committed under `qwen_ska_reg/results/`

**Caveat on existing results:**
Some earlier runs used warm SVD initialization (`--init_mode warm`). In particular, the `ortho_srip` result shows very low ortho residual partly because of this. All new experiments should use the default random initialization (no flag needed — random is the default). This keeps conditions consistent across runs.

**What we need next:**
Consistent experiments across all regularizer variants, with random initialization, at longer training steps (current runs are 200 steps; we need significantly more to see meaningful divergence between regularizers).

**GPU capacity:**
We have manually confirmed we can run **two experiments in parallel** at most on this cluster. Do not launch more than two `run_experiment.py` processes at once.

**To-do — wikitext evaluation:**
Our loss is currently computed per-batch during training (not a held-out benchmark). The PI is evaluating against the **wikitext benchmark**, which is withheld. Once we have longer runs going, we should add a wikitext evaluation pass so our numbers are comparable to what the PI is looking at.

---

## Repo layout

```
ska_distill/        core Qwen+SKA implementation (model, data pipeline, SKA operator)
qwen_ska_reg/       research harness: regularizers, metrics, experiment runner, grapher
```

The entry point for all experiments is `qwen_ska_reg/run_experiment.py`. You should not need to touch `ska_distill/` for regularization experiments.

---

## Running an experiment

### Standard run

```bash
python3 -m qwen_ska_reg.run_experiment \
  --run_name baseline \
  --mm_weight 0 \
  --max_steps 2000 \
  --seed 42
```

- `--mm_weight 0` disables the multimodal data stream (text-only; faster and sufficient for regularizer comparison)
- `--seed` controls both data shuffling and weight initialization
- Results are written to `qwen_ska_reg/results/json/<run_name>.json`
- Do **not** pass `--init_mode warm` — random initialization is the default and what we want

### Changing regularizers

Spectral regularizer (distance-to-1 or sigma-max):

```bash
python3 -m qwen_ska_reg.run_experiment \
  --run_name dist1_s42 \
  --spec_reg dist1 \
  --spec_lambda 0.01 \
  --seed 42 \
  --mm_weight 0 \
  --max_steps 2000
```

Orthogonality regularizer (soft or SRIP):

```bash
python3 -m qwen_ska_reg.run_experiment \
  --run_name ortho_srip_s42 \
  --ortho_reg srip \
  --ortho_lambda 0.01 \
  --seed 42 \
  --mm_weight 0 \
  --max_steps 2000
```

You can combine both regularizers in one run if needed. Available values:
- `--spec_reg`: `off`, `dist1`, `sigmax`
- `--ortho_reg`: `off`, `soft`, `srip`
- `--norm_mode`: `none`, `std`, `rlax`

### Running two in parallel

Open two terminals and launch one experiment in each. Example:

```bash
# terminal 1
python3 -m qwen_ska_reg.run_experiment --run_name baseline_s42 --seed 42 --mm_weight 0 --max_steps 2000

# terminal 2
python3 -m qwen_ska_reg.run_experiment --run_name dist1_s42 --spec_reg dist1 --spec_lambda 0.01 --seed 42 --mm_weight 0 --max_steps 2000
```

---

## Checkpointing

By default, **no checkpoint is written** (saves ~500 MB per run). To save weights:

```bash
python3 -m qwen_ska_reg.run_experiment \
  --run_name my_run \
  --save_checkpoint \
  --save_steps 500 \
  --max_steps 2000 \
  --mm_weight 0
```

How it works:
- Every `--save_steps` steps, the SKA weights are written to `results/checkpoints/<run_name>/latest/`
- At the end of training, the same `latest/` directory is overwritten with the final weights
- There is only ever **one** saved state per run (not one per checkpoint step) — `latest/` is always overwritten
- To resume from a checkpoint: `--resume results/checkpoints/<run_name>/latest`

---

## Plotting results

Single run:

```bash
python3 -m qwen_ska_reg.display baseline_s42
```

Multi-run comparison (up to ~5 runs is readable):

```bash
python3 -m qwen_ska_reg.display baseline_s42 dist1_s42 ortho_srip_s42
```

Plots are written to `qwen_ska_reg/results/plots/`. The grapher tracks: loss, perplexity, Gram condition number, spectral radius, and key ortho residual.

---

## Smoke test (CPU, no model download)

Before running on the cluster, you can validate the harness locally:

```bash
python3 -m qwen_ska_reg.smoke_test
```

This does not load Qwen or touch Hugging Face.
