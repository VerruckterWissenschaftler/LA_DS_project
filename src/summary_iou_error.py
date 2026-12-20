"""Plot aggregate accuracy and runtime from a completed DETRAC experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ("Block Cholesky", "Dense QR", "RTS smoother", "Causal Kalman")
MODES = ("random", "bursty")


def plot_summary(input_path: Path, output_path: Path | None = None) -> Path:
    with input_path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError(f"no experiment results in {input_path}")

    metrics = (
        ("center_rmse_px_all", "Center RMSE (px)"),
        ("mean_iou_all", "Mean IoU"),
        ("runtime_ms_two_channels", "Runtime (ms, two channels)"),
    )
    figure, axes = plt.subplots(1, len(metrics), figsize=(14, 4.5))
    x = np.arange(len(METHODS))
    bar_width = 0.36
    for axis, (metric, title) in zip(axes, metrics):
        for mode_index, mode in enumerate(MODES):
            means = []
            standard_deviations = []
            for method in METHODS:
                values = np.asarray(
                    [
                        float(row[metric])
                        for row in rows
                        if row["mode"] == mode and row["method"] == method
                    ]
                )
                values = values[np.isfinite(values)]
                means.append(float(values.mean()) if values.size else float("nan"))
                standard_deviations.append(
                    float(values.std(ddof=1)) if values.size > 1 else 0.0
                )
            offset = (mode_index - 0.5) * bar_width
            axis.bar(
                x + offset,
                means,
                bar_width,
                yerr=standard_deviations,
                capsize=3,
                label=mode,
            )
        axis.set_xticks(x, METHODS, rotation=25, ha="right")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend()
    figure.tight_layout()
    destination = output_path or input_path.parent / "plots" / "summary_iou_error.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="per_run_results.csv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(plot_summary(args.input, args.output))


if __name__ == "__main__":
    main()
