"""Plot per-frame errors from a completed DETRAC reconstruction experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHOD_COLORS = {
    "Block Cholesky": "tab:red",
    "Dense QR": "tab:blue",
    "RTS smoother": "tab:purple",
    "Causal Kalman": "tab:orange",
}


def plot_errors(
    input_path: Path,
    target_id: int,
    mode: str,
    seed: int,
    output_path: Path | None = None,
) -> Path:
    with input_path.open(newline="", encoding="utf-8") as source:
        rows = [
            row
            for row in csv.DictReader(source)
            if int(row["target_id"]) == target_id
            and row["mode"] == mode
            and int(row["seed"]) == seed
        ]
    if not rows:
        raise ValueError(
            f"no target={target_id}, mode={mode}, seed={seed} rows in {input_path}"
        )

    methods = list(dict.fromkeys(row["method"] for row in rows))
    frames = np.asarray(sorted({int(row["frame"]) for row in rows}))
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 8))
    columns = (
        ("center_error_px", "Center error (px)"),
        ("width_abs_error_px", "Width absolute error (px)"),
        ("height_abs_error_px", "Height absolute error (px)"),
    )
    for axis, (column, label) in zip(axes, columns):
        for method in methods:
            method_rows = sorted(
                (row for row in rows if row["method"] == method),
                key=lambda row: int(row["frame"]),
            )
            axis.plot(
                frames,
                [float(row[column]) for row in method_rows],
                label=method,
                color=METHOD_COLORS.get(method),
                linewidth=1.0,
            )
        observed = np.asarray(
            [
                next(
                    row["measurement_observed"] == "True"
                    for row in rows
                    if int(row["frame"]) == frame
                )
                for frame in frames
            ]
        )
        axis.fill_between(
            frames,
            0,
            1,
            where=~observed,
            transform=axis.get_xaxis_transform(),
            color="orange",
            alpha=0.2,
            label="No measurement",
        )
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"Target {target_id}, {mode} dropout, seed {seed}")
    axes[-1].set_xlabel("Frame")
    figure.tight_layout()
    destination = output_path or (
        input_path.parent
        / "plots"
        / f"detrac_t{target_id}_{mode}_seed{seed}.png"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=140)
    plt.close(figure)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="per_frame_results.csv")
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--mode", choices=("random", "bursty"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(plot_errors(args.input, args.target, args.mode, args.seed, args.output))


if __name__ == "__main__":
    main()
