"""
Plot a hand-picked list of runs side-by-side. Solid lines, distinct colors,
no markers. Shows the standard health metrics PLUS ssn_gamma and eta
trajectories so you can see whether parameters actually moved across runs.

Usage:
    python -m qwen_ska_reg.scripts.plot_runs rlax_1_1 rlax_25_25 rlax_50_25
    python -m qwen_ska_reg.scripts.plot_runs --out lr_ablation.png a b c
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
JSON_DIR  = REPO_ROOT / "qwen_ska_reg" / "results" / "json"
PLOT_DIR  = REPO_ROOT / "qwen_ska_reg" / "results" / "plots"


# (json_key, display name, log scale, derived?)
METRICS = [
    ("lm_loss",                "LM loss",                              False, None),
    ("ppl",                    "Perplexity",                           True,  None),
    ("kd_loss",                "KD loss",                              False, None),
    ("spectral_radius_mean",   "σ_max(A_w) (raw, natural)",            False, None),
    (None,                     "σ_eff per step (γ · σ_nat / max(σ_nat, σ_floor))",
                                                                       False, "sigma_eff"),
    ("ssn_gamma_mean",         "ssn_gamma (raw logit)",                False, None),
    (None,                     "γ effective (sigmoid-mapped)",         False, "gamma"),
    ("eta_mean",               "eta",                                  False, None),
]

# Distinct, all-solid colors
PALETTE = ["#185FA5", "#993C1D", "#0F6E56", "#993556", "#854F0B", "#5F5E5A"]


def gamma_from_logit(s: float, gmin: float = 0.25, gmax: float = 1.0) -> float:
    return gmin + (gmax - gmin) / (1 + math.exp(-s))


def load_run(name: str) -> dict | None:
    p = JSON_DIR / f"{name}.json"
    if not p.exists():
        print(f"[warn] {p} not found")
        return None
    d = json.loads(p.read_text())
    cps = d.get("checkpoints", [])
    cfg = d.get("config", {})
    return {
        "name":       name,
        "cfg":        cfg,
        "steps":      [c["step"] for c in cps],
        "checkpoints": cps,
    }


def values_for(run: dict, metric_key: str | None, derived: str | None) -> list[float]:
    cps = run["checkpoints"]
    if derived == "gamma":
        gmin = run["cfg"].get("gamma_min", 0.25)
        gmax = run["cfg"].get("gamma_max", 1.0)
        return [gamma_from_logit(c["ssn_gamma_mean"], gmin, gmax) for c in cps]
    if derived == "sigma_eff":
        gmin  = run["cfg"].get("gamma_min", 0.25)
        gmax  = run["cfg"].get("gamma_max", 1.0)
        floor = run["cfg"].get("sigma_floor", 0.75)
        out = []
        for c in cps:
            gamma     = gamma_from_logit(c["ssn_gamma_mean"], gmin, gmax)
            sigma_nat = c["spectral_radius_mean"]
            # σ_eff per step = α · σ_nat = γ · σ_nat / max(σ_nat, σ_floor)
            out.append(gamma * sigma_nat / max(sigma_nat, floor))
        return out
    return [c.get(metric_key) for c in cps]


def plot(runs: list[dict], out_path: Path, suptitle: str) -> Path:
    n_metrics = len(METRICS)
    n_cols = 2
    n_rows = (n_metrics + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(13, 3.0 * n_rows),
        constrained_layout=True,
    )
    fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    axes_flat = axes.ravel() if n_rows > 1 else [axes] if n_cols == 1 else axes

    for ax_idx, (key, title, log_y, derived) in enumerate(METRICS):
        ax = axes_flat[ax_idx]
        plotted = 0
        for i, run in enumerate(runs):
            vals = values_for(run, key, derived)
            if not vals or all(v is None for v in vals):
                continue
            ax.plot(
                run["steps"], vals,
                color=PALETTE[i % len(PALETTE)],
                linestyle="-", linewidth=1.6,
                label=run["name"],
            )
            plotted += 1

        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("step")
        ax.grid(True, linestyle=":", alpha=0.3, color="#cccccc")
        if log_y:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
        if plotted == 0:
            ax.text(0.5, 0.5, "(no data)", transform=ax.transAxes,
                    ha="center", va="center", color="gray")

    # Hide any leftover unused subplots
    for j in range(len(METRICS), len(axes_flat)):
        axes_flat[j].axis("off")

    # Single shared legend on the first axis
    axes_flat[0].legend(loc="upper right", fontsize=9, framealpha=0.9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="Bare run names (no .json extension)")
    p.add_argument("--out", default=None,
                   help="Output PNG name (default: derived from run names)")
    p.add_argument("--title", default=None)
    args = p.parse_args()

    loaded = [load_run(n) for n in args.runs]
    runs = [r for r in loaded if r is not None]
    if not runs:
        raise SystemExit("No valid runs.")

    out_name = args.out or ("plot_" + "_vs_".join(r["name"] for r in runs) + ".png")
    out_path = PLOT_DIR / out_name
    title = args.title or " vs. ".join(r["name"] for r in runs)

    written = plot(runs, out_path, title)
    print(f"\nwrote {written}")
    print(f"  ({len(runs)} runs, {len(METRICS)} metrics)")
    return 0


if __name__ == "__main__":
    main()
