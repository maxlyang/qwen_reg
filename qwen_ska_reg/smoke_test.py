from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from qwen_ska_reg.config import ExperimentConfig
from qwen_ska_reg.flexible_model import build_ska_model_from_base
from qwen_ska_reg.metrics import measure_health_metrics
from qwen_ska_reg.regularizers import DistFromOneReg, SigmaMaxReg, SoftOrthoReg, SRIPReg


class TinyAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, hidden_states, **kwargs):
        return (self.o_proj(self.v_proj(hidden_states)), None)


class TinyLayer(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d_model)
        self.self_attn = TinyAttention(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        h = self.input_layernorm(hidden_states)
        a, _ = self.self_attn(h, attention_mask=attention_mask, **kwargs)
        hidden_states = hidden_states + a
        hidden_states = hidden_states + self.mlp(hidden_states)
        return (hidden_states,)


class TinyBaseModel(nn.Module):
    def __init__(self, vocab_size=128, d_model=32, n_layers=2, n_heads=4):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=d_model,
            num_attention_heads=n_heads,
            head_dim=d_model // n_heads,
            full_attention_interval=1,
        )
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyLayer(d_model) for _ in range(n_layers)])
        self.embed = nn.Embedding(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids, labels=None, attention_mask=None, **kwargs):
        hidden = self.embed(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden, attention_mask=attention_mask)[0]
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1].contiguous().view(-1, logits.shape[-1])
            shift_labels = labels[:, 1:].contiguous().view(-1)
            loss = nn.functional.cross_entropy(shift_logits, shift_labels)
        return SimpleNamespace(loss=loss, logits=logits)


def run():
    cfg = ExperimentConfig(
        dtype="float32",
        train_mode="ska_only",
        ska_rank=4,
        ska_chunk_size=4,
        ska_power_K=1,
        max_seq_len=8,
        batch_size=1,
        grad_accum=1,
        max_steps=2,
        mm_weight=0.0,
        spec_reg="dist1",
        spec_lambda=0.01,
        ortho_reg="soft",
        ortho_lambda=0.01,
    )

    base = TinyBaseModel()
    model = build_ska_model_from_base(base, cfg)
    ids = torch.randint(0, 128, (1, 8))
    out = model(input_ids=ids, labels=ids)
    assert torch.isfinite(out["loss"])

    cached = model.get_cached_ska_inputs()
    assert cached, "expected cached SKA inputs"

    regs = [
        DistFromOneReg(0.01)(model.ska_modules, cached),
        SigmaMaxReg(0.01)(model.ska_modules, cached),
        SoftOrthoReg(0.01)(model.ska_modules, cached),
        SRIPReg(0.01)(model.ska_modules, cached),
    ]
    for reg in regs:
        assert torch.isfinite(reg), f"non-finite regularizer: {reg}"

    metrics = measure_health_metrics(model, max_matrices=8)
    assert "condition_number_mean" in metrics
    assert "spectral_radius_mean" in metrics
    assert "ortho_residual_mean" in metrics

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        result = {
            "config": {"run_name": "smoke"},
            "checkpoints": [
                {"step": 1, "loss": 1.0, "ppl": 2.0, "condition_number_mean": 3.0, "spectral_radius_mean": 0.9, "ortho_residual_mean": 0.1},
                {"step": 2, "loss": 0.8, "ppl": 1.8, "condition_number_mean": 2.5, "spectral_radius_mean": 0.8, "ortho_residual_mean": 0.08},
            ],
        }
        json_dir = root / "json"
        plot_dir = root / "plots"
        json_dir.mkdir(parents=True)
        plot_dir.mkdir(parents=True)
        result_path = json_dir / "smoke.json"
        result_path.write_text(json.dumps(result))

        subprocess.run(
            [sys.executable, "-m", "qwen_ska_reg.display", str(result_path), "--out", str(plot_dir / "smoke.png")],
            check=True,
        )
        assert (plot_dir / "smoke.png").exists()

    print("smoke test passed")


if __name__ == "__main__":
    run()
