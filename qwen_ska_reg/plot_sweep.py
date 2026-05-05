"""
Plot the 15-cell SKA reg/norm sweep from results/json/.

Excludes leftover JSONs (probes, baseline, ortho_*, dist1_testdiffseed*).
Produces three groupings:

  1. all_15 — every cell on each metric, single legend on the side
  2. by_ortho — three figures, each with the 5 spec variants at a fixed ortho setting
  3. by_spec  — five figures, each with the 3 ortho variants at a fixed spec setting

Each figure has the 5 health metrics stacked vertically:
  loss, perplexity, Gram condition number, spectral radius, key ortho residual

Cells with fewer than 200 checkpoints (preempted) just plot whatever points
they have — no special handling required.

Usage:
    python -m qwen_ska_reg.plot_sweep
    python -m qwen_ska_reg.plot_sweep --json_dir custom/path/to/json
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ---------------------------------------------------------------------------
# Cell taxonomy — must match the sweep grid
# ---------------------------------------------------------------------------

SPEC_AXIS = ["naive", "std", "rlax", "dist1", "sigmax"]
ORTHO_AXIS = ["", "_o-soft", "_o-srip"]                   # "" = ortho off

# 15 expected run names, ordered spec × ortho
SWEEP_RUNS = [f"{spec}{ortho}" for spec in SPEC_AXIS for ortho in ORTHO_AXIS]
SWEEP_SET = set(SWEEP_RUNS)

# Legacy / probe / debug runs we always exclude
EXCLUDE_RUNS = {"probe_dataaccess", "probe_clean", "probe_exit",
                "baseline", "ortho_soft", "ortho_srip",
                "dist1_testdiffseed-40"}

METRICS = [
    ("loss",                  "Loss",                            False),
    ("ppl",                   "Perplexity",                      False),
    ("condition_number_mean", "Gram Condition Number",           True),
    ("spectral_radius_mean",  "Spectral Radius",                 False),
    ("ortho_residual_mean",   "Key Ortho Residual ‖W·Wᵀ−I‖",     True),
]

# Color assignments — all lines are solid, only color differs.
#
# For the 15-cell view: 5 spec hues × 3 ortho shades (light=off, mid=soft, dark=srip)
# so cells of the same spec stay visually grouped while ortho varies.
COLOR_15 = {
    # (spec, ortho_suffix) -> hex
    ("naive",  ""):        "#B4B2A9",  # gray  (off)
    ("naive",  "_o-soft"): "#5F5E5A",  # gray  (soft)
    ("naive",  "_o-srip"): "#2C2C2A",  # gray  (srip)

    ("std",    ""):        "#85B7EB",  # blue
    ("std",    "_o-soft"): "#185FA5",
    ("std",    "_o-srip"): "#042C53",

    ("rlax",   ""):        "#5DCAA5",  # teal
    ("rlax",   "_o-soft"): "#0F6E56",
    ("rlax",   "_o-srip"): "#04342C",

    ("dist1",  ""):        "#F0997B",  # coral
    ("dist1",  "_o-soft"): "#993C1D",
    ("dist1",  "_o-srip"): "#4A1B0C",

    ("sigmax", ""):        "#ED93B1",  # pink
    ("sigmax", "_o-soft"): "#993556",
    ("sigmax", "_o-srip"): "#4B1528",
}

# For the grouped plots (5 lines per axis), use the spec hue at the mid shade.
SPEC_COLORS = {
    "naive":  "#5F5E5A",
    "std":    "#185FA5",
    "rlax":   "#0F6E56",
    "dist1":  "#993C1D",
    "sigmax": "#993556",
}

# For the grouped plots (3 ortho lines per axis), use 3 fundamentally
# different hues so ortho variants are easy to tell apart at a glance.
ORTHO_COLORS = {
    "":         "#888780",  # gray   — off
    "_o-soft":  "#185FA5",  # blue   — soft
    "_o-srip":  "#993C1D",  # coral  — srip
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_runs(json_dir: Path) -> "OrderedDict[str, dict]":
    """Return {run_name: data} for the 15 sweep cells, in canonical order."""
    runs: "OrderedDict[str, dict]" = OrderedDict()
    for name in SWEEP_RUNS:
        p = json_dir / f"{name}.json"
        if not p.exists():
            print(f"[warn] missing {name}.json — skipping")
            continue
        d = json.loads(p.read_text())
        runs[name] = d
    if not runs:
        raise SystemExit(f"No sweep JSONs found in {json_dir}")
    return runs


def cell_label(name: str, cfg: dict, *, with_lambdas: bool = True) -> str:
    """Compact legend label."""
    spec = cfg.get("spec_reg", "off")
    ortho = cfg.get("ortho_reg", "off")
    sl = cfg.get("spec_lambda", 0.0)
    ol = cfg.get("ortho_lambda", 0.0)
    if not with_lambdas:
        return name
    parts = [name]
    extras = []
    if spec != "off":
        extras.append(f"spec={spec}({sl})")
    if ortho != "off":
        extras.append(f"ortho={ortho}({ol})")
    if extras:
        parts.append(" | " + " ".join(extras))
    return "".join(parts)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _spec_ortho_of(name: str) -> tuple[str, str]:
    for spec in SPEC_AXIS:
        if name == spec:
            return spec, ""
        for o in ORTHO_AXIS[1:]:
            if name == spec + o:
                return spec, o
    return "?", ""


def _plot_one_metric(ax, runs, metric_key: str, title: str, log_y: bool, color_fn):
    plotted = 0
    for name, data in runs.items():
        cps = data.get("checkpoints", [])
        if not cps:
            continue
        steps = [c["step"] for c in cps]
        vals  = [c.get(metric_key) for c in cps]
        if all(v is None for v in vals):
            continue
        ax.plot(steps, vals,
                color=color_fn(name),
                linestyle="-",
                linewidth=1.5,
                label=name)
        plotted += 1

    ax.set_title(f"{title} vs. training step", fontsize=10, fontweight="bold")
    ax.set_xlabel("step")
    ax.set_ylabel(title)
    ax.grid(True, linestyle=":", alpha=0.3, color="#cccccc")
    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())
    if plotted == 0:
        ax.text(0.5, 0.5, "(no data)", transform=ax.transAxes,
                ha="center", va="center", color="gray")


def make_figure(runs, out_path: Path, suptitle: str, color_fn,
                legend_loc="upper right"):
    fig, axes = plt.subplots(
        len(METRICS), 1,
        figsize=(11, 3.0 * len(METRICS)),
        constrained_layout=True,
    )
    fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    for ax, (key, title, log_y) in zip(axes, METRICS):
        _plot_one_metric(ax, runs, key, title, log_y, color_fn)
    # One legend on the top axis
    axes[0].legend(loc=legend_loc, fontsize=8, ncol=1, framealpha=0.9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Color-picking strategies (one per view)
# ---------------------------------------------------------------------------

def _color_15(name: str) -> str:
    """5 spec hues × 3 ortho shades."""
    spec, ortho = _spec_ortho_of(name)
    return COLOR_15.get((spec, ortho), "#444")


def _color_by_spec(name: str) -> str:
    """For by_ortho figures: 5 spec hues, mid shade."""
    spec, _ = _spec_ortho_of(name)
    return SPEC_COLORS.get(spec, "#444")


def _color_by_ortho(name: str) -> str:
    """For by_spec figures: 3 ortho hues."""
    _, ortho = _spec_ortho_of(name)
    return ORTHO_COLORS.get(ortho, "#444")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    repo_root = Path(__file__).resolve().parent.parent
    default_json = repo_root / "qwen_ska_reg" / "results" / "json"
    default_plots = repo_root / "qwen_ska_reg" / "results" / "plots"

    p = argparse.ArgumentParser(description="Plot the 15-cell sweep.")
    p.add_argument("--json_dir",  type=Path, default=default_json)
    p.add_argument("--plot_dir",  type=Path, default=default_plots)
    args = p.parse_args()

    runs = load_runs(args.json_dir)

    # Print quick coverage report
    print(f"\nLoaded {len(runs)} cells from {args.json_dir}")
    for name, d in runs.items():
        n = len(d.get("checkpoints", []))
        last = d["checkpoints"][-1]["step"] if n else "-"
        print(f"  {name:>22}: {n:>3} checkpoints, last step = {last}")

    plot_dir = args.plot_dir
    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1) All 15 on each metric — 15 distinct colors (spec hue × ortho shade)
    out = make_figure(runs, plot_dir / "sweep_all_15.png",
                      "SKA reg/norm sweep — all 15 cells",
                      color_fn=_color_15)
    print(f"\n[wrote] {out}")

    # 2) By ortho axis (3 figures, each showing the 5 spec variants) — color by spec
    for ortho in ORTHO_AXIS:
        subset = OrderedDict(
            (name, d) for name, d in runs.items()
            if _spec_ortho_of(name)[1] == ortho
        )
        ortho_label = "off" if ortho == "" else ortho.lstrip("_")
        out = make_figure(
            subset,
            plot_dir / f"sweep_by_ortho_{ortho_label}.png",
            f"SKA sweep — spec-axis comparison at ortho={ortho_label}",
            color_fn=_color_by_spec,
        )
        print(f"[wrote] {out}")

    # 3) By spec axis (5 figures, each showing the 3 ortho variants) — color by ortho
    for spec in SPEC_AXIS:
        subset = OrderedDict(
            (name, d) for name, d in runs.items()
            if _spec_ortho_of(name)[0] == spec
        )
        out = make_figure(
            subset,
            plot_dir / f"sweep_by_spec_{spec}.png",
            f"SKA sweep — ortho-axis comparison at spec={spec}",
            color_fn=_color_by_ortho,
        )
        print(f"[wrote] {out}")

    print(f"\nAll plots saved to {plot_dir.resolve()}")


if __name__ == "__main__":
    main()
