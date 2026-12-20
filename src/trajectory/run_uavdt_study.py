"""Run repeated reconstruction experiments on annotated UAVDT M0703 tracks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .uavdt_demo import (
    DEFAULT_ANNOTATIONS,
    DEFAULT_IMAGES,
    run_demo,
)

DEFAULT_OUTPUT = Path.home() / "Downloads" / "LA_DS_UAVDT_study"
DEFAULT_TARGET_IDS = (1, 4, 8, 44)
DEFAULT_SEEDS = (42, 43, 44)


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty results to {path}")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    metrics = (
        "center_rmse_px_all",
        "center_rmse_px_dropped",
        "width_mae_px_all",
        "height_mae_px_all",
        "mean_iou_all",
        "mean_iou_dropped",
        "runtime_ms_two_channels",
    )
    groups = sorted(
        {(str(row["dropout_mode"]), str(row["method"])) for row in rows}
    )
    summary = []
    for mode, method in groups:
        matching = [
            row
            for row in rows
            if row["dropout_mode"] == mode and row["method"] == method
        ]
        result: dict[str, object] = {
            "dropout_mode": mode,
            "method": method,
            "runs": len(matching),
        }
        for metric in metrics:
            values = np.asarray([row[metric] for row in matching], dtype=float)
            values = values[np.isfinite(values)]
            result[f"{metric}_mean"] = (
                float(values.mean()) if values.size else float("nan")
            )
            result[f"{metric}_std"] = (
                float(values.std(ddof=1)) if values.size > 1 else 0.0
            )
        summary.append(result)
    return summary


def run_study(
    annotations_path: Path,
    image_dir: Path,
    output_dir: Path,
    target_ids: list[int],
    seeds: list[int],
    render_target: int | None = None,
    render_seed: int | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if not target_ids or not seeds:
        raise ValueError("at least one target ID and seed are required")
    if render_target is not None and render_target not in target_ids:
        raise ValueError("render_target must be one of target_ids")
    if render_seed is not None and render_seed not in seeds:
        raise ValueError("render_seed must be one of seeds")
    if (render_target is None) != (render_seed is None):
        raise ValueError("render_target and render_seed must be provided together")

    all_rows: list[dict[str, object]] = []
    for target_id in target_ids:
        for seed in seeds:
            run_output = output_dir / "runs" / f"track{target_id}_seed{seed}"
            render_videos = target_id == render_target and seed == render_seed
            rows, _ = run_demo(
                annotations_path=annotations_path,
                image_dir=image_dir,
                output_dir=run_output,
                target_id=target_id,
                seed=seed,
                render_videos=render_videos,
            )
            all_rows.extend(rows)

    summary = _aggregate(all_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_rows(output_dir / "all_runs.csv", all_rows)
    _write_rows(output_dir / "summary.csv", summary)
    (output_dir / "STUDY_NOTES.md").write_text(
        "# UAVDT M0703 multi-track study\n\n"
        f"- Targets: {', '.join(map(str, target_ids))}.\n"
        f"- Seeds: {', '.join(map(str, seeds))}.\n"
        f"- Per-mode runs: {len(target_ids) * len(seeds)}.\n"
        "- Original annotations are treated as ground truth. Gaussian noise and "
        "dropouts are simulated; no object detector was run.\n"
        "- Summary entries are means and standard deviations across track/seed "
        "runs, with each run weighted equally.\n"
        "- The optional video overlay shows only the selected target and seed.\n",
        encoding="utf-8",
    )
    return all_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--target-ids",
        type=int,
        nargs="+",
        default=list(DEFAULT_TARGET_IDS),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--render-target", type=int)
    parser.add_argument("--render-seed", type=int)
    args = parser.parse_args()
    rows, summary = run_study(
        args.annotations,
        args.images,
        args.output,
        args.target_ids,
        args.seeds,
        args.render_target,
        args.render_seed,
    )
    print(f"Wrote {len(rows)} per-run rows to {args.output.resolve()}")
    for row in summary:
        print(
            f"{row['dropout_mode']:6s} | {row['method']:40s} | "
            f"center RMSE {row['center_rmse_px_all_mean']:.3f} px | "
            f"IoU {row['mean_iou_all_mean']:.4f} | "
            f"time {row['runtime_ms_two_channels_mean']:.2f} ms"
        )


if __name__ == "__main__":
    main()
