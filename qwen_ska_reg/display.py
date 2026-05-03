from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

RESULTS_DIR = Path(__file__).parent / "results"
GRAPH_DIR   = RESULTS_DIR / "graphical_comparisons"

# (json_key, display_name, log_scale)
METRICS = [
    ("loss",                   "Loss",                        False),
    ("ppl",                    "Perplexity",                  False),
    ("condition_number_mean",  "Gram Condition Number",       True),
    ("spectral_radius_mean",   "Spectral Radius",             False),
    ("ortho_residual_mean",    "Key Ortho Residual ‖WᵀW−I‖", True),
]


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def gather_results(names: list[str]) -> tuple[list[Path], list[str]]:
    """Resolve bare names to .json paths under results/json/. Prefix-matches on no exact hit."""
    json_dir = RESULTS_DIR / "json"
    all_json = sorted(json_dir.glob("*.json"))
    stems = [p.stem for p in all_json]

    valid, missing = [], []
    for name in names:
        stem = Path(name).stem  # strip .json if given
        # exact match
        exact = json_dir / f"{stem}.json"
        if exact.exists():
            valid.append(exact)
            continue
        # prefix match — take lexicographically last (latest timestamp suffix)
        matches = sorted(p for p, s in zip(all_json, stems) if s.startswith(stem))
        if matches:
            valid.append(matches[-1])
        else:
            missing.append(name)
    return valid, missing


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _build_label(cfg: dict, path: Path, config_only: bool) -> str:
    norm  = cfg.get("norm_mode", "?")
    spec  = cfg.get("spec_reg", "off")
    sl    = cfg.get("spec_lambda", 0.0)
    ortho = cfg.get("ortho_reg", "off")
    ol    = cfg.get("ortho_lambda", 0.0)

    spec_str  = "off" if spec == "off"  else f"{spec}(λ={sl})"
    ortho_str = "off" if ortho == "off" else f"{ortho}(λ={ol})"
    config_label = f"norm={norm} spec={spec_str} ortho={ortho_str}"

    return config_label if config_only else f"{path.stem} | {config_label}"


def load_run(path: Path, config_only: bool = False) -> dict:
    data = json.loads(path.read_text())
    cfg  = data.get("config", {})
    cks  = data.get("checkpoints", [])
    return {
        "label":       _build_label(cfg, path, config_only),
        "steps":       [ck["step"] for ck in cks],
        "checkpoints": cks,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_metric(ax, runs: list[dict], key: str, title: str, log_y: bool, colors: list) -> None:
    for i, run in enumerate(runs):
        vals = [ck.get(key) for ck in run["checkpoints"]]
        if all(v is None for v in vals):
            continue
        ax.plot(run["steps"], vals, label=run["label"],
                color=colors[i % len(colors)], linewidth=2, marker="o", markersize=3)

    ax.set_title(f"{title} vs. Training Steps", fontsize=11, fontweight="bold")
    ax.set_xlabel("# Training Steps")
    ax.set_ylabel(title)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8)

    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())


def _derive_output(paths: list[Path]) -> Path:
    if len(paths) == 1:
        base = f"{paths[0].stem}_metrics"
    else:
        base = "_vs_".join(p.stem for p in paths)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    out = GRAPH_DIR / f"{base}.png"
    if out.exists():
        v = 2
        while (GRAPH_DIR / f"{base}_v{v}.png").exists():
            v += 1
        out = GRAPH_DIR / f"{base}_v{v}.png"
    return out


def build_figure(runs: list[dict], paths: list[Path], title: str | None = None) -> Path:
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(
        len(METRICS), 1,
        figsize=(10, 3.5 * len(METRICS)),
        constrained_layout=True,
    )
    fig.suptitle(title or "SKA Health Metrics", fontsize=14, fontweight="bold")

    for ax, (key, metric_title, log_y) in zip(axes, METRICS):
        _plot_metric(ax, runs, key, metric_title, log_y, colors)

    out = _derive_output(paths)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Plot SKA health metrics from result JSONs.")
    p.add_argument("files", nargs="+", help="bare run names or paths (e.g. baseline_30 dist1_30)")
    p.add_argument("--title", default=None)
    p.add_argument("--no_file_name", action="store_true",
                   help="legend shows only config, not filename")
    args = p.parse_args()

    paths, missing = gather_results(args.files)
    if missing:
        print(f"Not found: {', '.join(missing)}")
    if not paths:
        raise SystemExit("No valid result files found.")

    runs = [load_run(p, config_only=args.no_file_name) for p in paths]
    out  = build_figure(runs, paths, title=args.title)
    print(out)


if __name__ == "__main__":
    main()
