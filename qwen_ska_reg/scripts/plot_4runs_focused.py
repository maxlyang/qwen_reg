"""
plot_4runs_focused.py — publication-ready 3-panel comparison.

Layout: row 1 = LM Loss | KD Loss (side by side), row 2 = Spectral Norm
centered between them. Four runs: naive, std, dist1, rlax_1_1.

Styling mirrors plot_metrics.py: white background, muted spines, ":"-grid,
single shared legend in the upper-right of the LM Loss panel.

Usage:
    python -m qwen_ska_reg.scripts.plot_4runs_focused
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
JSON_DIR = REPO_ROOT / "qwen_ska_reg" / "results" / "json"
PLOT_DIR = REPO_ROOT / "qwen_ska_reg" / "results" / "plots"

# ─────────────────────────────────────────────────────────────────────────────
# Figure / style config (mirrors plot_metrics.FIGURE)
# ─────────────────────────────────────────────────────────────────────────────
FIGURE = dict(
    width_in            = 9.0,
    height_in_per_row   = 3.0,
    height_in_top_pad   = 0.4,
    dpi                 = 300,
    font_size           = 12,
    title_size          = 13,
    legend_size         = 10,
    legend_frame        = True,
    x_label             = "Training Step",
    grid_alpha          = 0.3,
    grid_style          = ":",
    spine_top           = False,
    spine_right         = False,
    title               = None,
)

# ─────────────────────────────────────────────────────────────────────────────
# Per-run visual styles (label / color / linestyle / linewidth / zorder)
# All solid, uniform thin lines matching the previous version (lw=1.6).
# ─────────────────────────────────────────────────────────────────────────────
RUN_STYLES = {
    "naive":    dict(label="none",       color="#7f7f7f", ls="-", lw=1.1, zorder=2),
    "std":      dict(label="norm_std",   color="#1f77b4", ls="-", lw=1.1, zorder=2),
    "rlax_1_1": dict(label="norm_relax", color="#d62728", ls="-", lw=1.1, zorder=3),
    "dist1":    dict(label="spec_dt1",   color="#e377c2", ls="-", lw=1.1, zorder=3),
}
RUNS = list(RUN_STYLES)

# (json key, y-axis label, log scale)
METRICS = [
    ("lm_loss",              "LM Loss",              False),
    ("kd_loss",              "KD Loss",              False),
    ("spectral_radius_mean", "Spectral Norm (mean)", False),
]


# ─────────────────────────────────────────────────────────────────────────────
# RC params — publication polish
# ─────────────────────────────────────────────────────────────────────────────
def _apply_rc(cfg: dict) -> None:
    plt.rcParams.update({
        "font.size":            cfg["font_size"],
        "axes.labelsize":       cfg["font_size"],
        "xtick.labelsize":      cfg["font_size"] - 1,
        "ytick.labelsize":      cfg["font_size"] - 1,
        "axes.titlesize":       cfg["title_size"],
        "legend.fontsize":      cfg["legend_size"],
        "font.family":          "sans-serif",
        "figure.facecolor":     "white",
        "savefig.facecolor":    "white",
        "savefig.bbox":         "tight",
        "savefig.dpi":          cfg["dpi"],
        "axes.linewidth":       0.8,
        "axes.edgecolor":       "#333333",
        "axes.titlepad":        8,
        "axes.labelpad":        4,
        "xtick.direction":      "out",
        "ytick.direction":      "out",
        "xtick.major.width":    0.8,
        "ytick.major.width":    0.8,
        "lines.solid_capstyle": "round",
        "legend.framealpha":    0.95,
        "legend.edgecolor":     "#cccccc",
        "legend.borderpad":     0.6,
        "legend.labelspacing":  0.4,
        "pdf.fonttype":         42,
        "ps.fonttype":          42,
    })


def load(name: str) -> dict:
    p = JSON_DIR / f"{name}.json"
    d = json.loads(p.read_text())
    cps = d["checkpoints"]
    return {"name": name, "steps": [c["step"] for c in cps], "cps": cps}


def _draw_metric_on_ax(ax, runs, key, ylabel, log_y, show_xlabel):
    cfg = FIGURE
    for run in runs:
        style = RUN_STYLES[run["name"]]
        vals = [c[key] for c in run["cps"]]
        ax.plot(
            run["steps"], vals,
            label=style["label"],
            color=style["color"],
            ls=style["ls"],
            lw=style["lw"],
            zorder=style["zorder"] + 1,
        )

    ax.set_ylabel(ylabel)
    if show_xlabel:
        ax.set_xlabel(cfg["x_label"])
    ax.grid(True, ls=cfg["grid_style"], alpha=cfg["grid_alpha"], zorder=0)
    ax.spines["top"].set_visible(cfg["spine_top"])
    ax.spines["right"].set_visible(cfg["spine_right"])

    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.LogFormatterSciNotation())


def main():
    cfg = FIGURE
    _apply_rc(cfg)

    runs = [load(n) for n in RUNS]

    # 2 rows × 4 cols grid:
    #   row 0: LM Loss (cols 0–1) | KD Loss (cols 2–3)
    #   row 1: Spectral Norm centered (cols 1–2)
    height = 2 * cfg["height_in_per_row"] + cfg["height_in_top_pad"]
    fig = plt.figure(figsize=(cfg["width_in"], height), dpi=cfg["dpi"])
    gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.55)

    ax_lm = fig.add_subplot(gs[0, 0:2])
    ax_kd = fig.add_subplot(gs[0, 2:4])
    ax_sn = fig.add_subplot(gs[1, 1:3])

    panels = [
        (ax_lm, METRICS[0]),
        (ax_kd, METRICS[1]),
        (ax_sn, METRICS[2]),
    ]

    for ax, (key, ylabel, log_y) in panels:
        _draw_metric_on_ax(
            ax, runs, key, ylabel, log_y,
            show_xlabel=True,
        )

    # Single shared legend in the bottom-right empty cell of the gridspec
    # (gs[1, 3], the column to the right of the centered Spectral Norm panel)
    handles, labels = ax_lm.get_legend_handles_labels()
    legend_ax = fig.add_subplot(gs[1, 3])
    legend_ax.axis("off")
    legend_ax.legend(
        handles, labels,
        loc="center",
        frameon=cfg["legend_frame"],
        framealpha=0.95,
        edgecolor="#cccccc",
        fontsize=cfg["legend_size"],
    )

    if cfg["title"]:
        fig.suptitle(cfg["title"], fontsize=cfg["title_size"],
                     fontweight="bold", y=0.995)

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOT_DIR / "4runs_focused.png"
    fig.savefig(out, dpi=cfg["dpi"], bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
