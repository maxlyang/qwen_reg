from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = [
    ("loss", "Loss"),
    ("ppl", "Perplexity"),
    ("condition_number_mean", "Gram Condition Number"),
    ("spectral_radius_mean", "Spectral Radius"),
    ("ortho_residual_mean", "Key Ortho Residual"),
]


def main():
    p = argparse.ArgumentParser(description="Plot one experiment JSON.")
    p.add_argument("result_json")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    path = Path(args.result_json)
    if not path.exists():
        # try repo-canonical location: <repo>/qwen_ska_reg/results/json/<name>.json
        candidate = Path(__file__).parent / "results" / "json" / path.with_suffix(".json").name
        if candidate.exists():
            path = candidate
    data = json.loads(path.read_text())
    checkpoints = data.get("checkpoints", [])
    if not checkpoints:
        raise SystemExit("No checkpoints found in result JSON.")

    steps = [ck["step"] for ck in checkpoints]
    fig, axes = plt.subplots(len(METRICS), 1, figsize=(8, 3 * len(METRICS)), constrained_layout=True)

    for ax, (key, title) in zip(axes, METRICS):
        vals = [ck.get(key) for ck in checkpoints]
        ax.plot(steps, vals, marker="o", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Step")
        ax.grid(True, linestyle=":", alpha=0.5)

    out = Path(args.out) if args.out else path.parent.parent / "plots" / f"{path.stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()

