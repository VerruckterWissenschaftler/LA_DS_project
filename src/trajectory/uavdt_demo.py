"""Reproducible single-track reconstruction demo for UAVDT sequence M0703."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
import numpy as np
from numpy.typing import NDArray

from .reconstruction import (
    rts_smoother,
    solve_batch_block_cholesky,
    solve_batch_dense_qr,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

DEFAULT_IMAGES = Path.home() / "Downloads" / "UAV-benchmark-M" / "M0703"
DEFAULT_ANNOTATIONS = (
    Path.home() / "Downloads" / "UAV-benchmark-MOTD_v1.0" / "GT" / "M0703_gt.txt"
)
DEFAULT_OUTPUT = Path.home() / "Downloads" / "LA_DS_M0703_results"

METHODS = {
    "Block Cholesky": solve_batch_block_cholesky,
    "Dense QR": solve_batch_dense_qr,
    "RTS smoother": rts_smoother,
}


def load_mot_track(
    annotation_path: Path,
    target_id: int,
) -> tuple[NDArray[np.int64], FloatArray, BoolArray]:
    """Load one MOT track as dense frame-indexed xywh boxes and a validity mask."""
    rows = np.loadtxt(annotation_path, delimiter=",", ndmin=2)
    if rows.ndim != 2 or rows.shape[1] != 9:
        raise ValueError("MOT annotations must have exactly nine comma-separated columns")
    if not np.isfinite(rows).all():
        raise ValueError("MOT annotations must contain only finite values")
    if not np.equal(rows[:, :2], np.floor(rows[:, :2])).all():
        raise ValueError("frame indices and target IDs must be integers")
    if not np.isin(rows[:, 6], (0, 1)).all():
        raise ValueError("the MOT score column must contain only 0 or 1")

    track_rows = rows[rows[:, 1] == target_id]
    if track_rows.size == 0:
        raise ValueError(f"target ID {target_id} is absent from {annotation_path}")

    first_frame = int(track_rows[:, 0].min())
    last_frame = int(track_rows[:, 0].max())
    frame_numbers = np.arange(first_frame, last_frame + 1, dtype=np.int64)
    boxes = np.full((frame_numbers.size, 4), np.nan)
    valid = np.zeros(frame_numbers.size, dtype=bool)

    for row in track_rows:
        if row[6] != 1:
            continue
        index = int(row[0]) - first_frame
        if valid[index]:
            raise ValueError(
                f"target ID {target_id} has duplicate valid annotations "
                f"for frame {int(row[0])}"
            )
        if np.any(row[4:6] <= 0):
            raise ValueError(f"target ID {target_id} has a non-positive box size")
        boxes[index] = row[2:6]
        valid[index] = True

    if not valid.any():
        raise ValueError(f"target ID {target_id} has no score-1 annotations")
    return frame_numbers, boxes, valid


def xywh_to_center_size(boxes: FloatArray) -> tuple[FloatArray, FloatArray]:
    center = np.column_stack(
        (boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2)
    )
    return center, boxes[:, 2:4].copy()


def center_size_to_xywh(center: FloatArray, size: FloatArray) -> FloatArray:
    return np.column_stack(
        (center[:, 0] - size[:, 0] / 2, center[:, 1] - size[:, 1] / 2, size)
    )


def make_dropout_mask(
    n_frames: int,
    mode: str,
    missing_rate: float,
    seed: int,
    mean_burst_length: float = 8.0,
) -> BoolArray:
    """Create reproducible random or Gilbert-Elliott missing-frame masks."""
    if n_frames < 1:
        raise ValueError("n_frames must be positive")
    if not 0 <= missing_rate < 1:
        raise ValueError("missing_rate must be in [0, 1)")
    if mean_burst_length < 1:
        raise ValueError("mean_burst_length must be at least one frame")

    rng = np.random.default_rng(seed)
    if mode == "random":
        missing = rng.random(n_frames) < missing_rate
    elif mode == "bursty":
        missing = np.zeros(n_frames, dtype=bool)
        if missing_rate > 0:
            leave_burst_probability = 1.0 / mean_burst_length
            enter_burst_probability = (
                missing_rate
                * leave_burst_probability
                / (1.0 - missing_rate)
            )
            if enter_burst_probability > 1:
                raise ValueError("rate and mean burst length imply an invalid Markov model")
            for frame in range(1, n_frames):
                if missing[frame - 1]:
                    missing[frame] = rng.random() >= leave_burst_probability
                else:
                    missing[frame] = rng.random() < enter_burst_probability
    else:
        raise ValueError("mode must be 'random' or 'bursty'")

    missing[0] = False
    return missing


def box_iou(first: FloatArray, second: FloatArray) -> float:
    if first[2] <= 0 or first[3] <= 0 or second[2] <= 0 or second[3] <= 0:
        return 0.0
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[0] + first[2], second[0] + second[2])
    bottom = min(first[1] + first[3], second[1] + second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = first[2] * first[3] + second[2] * second[3] - intersection
    return float(intersection / union) if union > 0 else 0.0


def _metric_values(
    truth_xywh: FloatArray,
    estimate_xywh: FloatArray,
    selected: BoolArray,
) -> dict[str, float]:
    if not selected.any():
        return {
            "center_rmse_px": float("nan"),
            "width_mae_px": float("nan"),
            "height_mae_px": float("nan"),
            "mean_iou": float("nan"),
        }

    truth = truth_xywh[selected]
    estimate = estimate_xywh[selected]
    truth_center, truth_size = xywh_to_center_size(truth)
    estimate_center, estimate_size = xywh_to_center_size(estimate)
    center_distance = np.linalg.norm(estimate_center - truth_center, axis=1)
    ious = np.array([box_iou(a, b) for a, b in zip(truth, estimate)])
    size_error = np.abs(estimate_size - truth_size)
    return {
        "center_rmse_px": float(np.sqrt(np.mean(center_distance**2))),
        "width_mae_px": float(np.mean(size_error[:, 0])),
        "height_mae_px": float(np.mean(size_error[:, 1])),
        "mean_iou": float(np.mean(ious)),
    }


def _summarize(
    truth_xywh: FloatArray,
    estimate_xywh: FloatArray,
    valid: BoolArray,
    missing: BoolArray,
    observed_only: bool = False,
) -> dict[str, float]:
    all_frames = valid & (~missing if observed_only else True)
    missing_frames = valid & missing if not observed_only else np.zeros_like(valid)
    observed_frames = valid & ~missing
    result = {
        "valid_frames": int(valid.sum()),
        "dropped_valid_frames": int((valid & missing).sum()),
        "observed_valid_frames": int((valid & ~missing).sum()),
    }
    for group, selector in (
        ("all", all_frames),
        ("dropped", missing_frames),
        ("observed", observed_frames),
    ):
        for metric, value in _metric_values(truth_xywh, estimate_xywh, selector).items():
            result[f"{metric}_{group}"] = value
    return result


def _estimate_channel(
    observations: FloatArray,
    time_steps: FloatArray,
    measurement_std: float,
    process_density: float,
    initial_velocity_std: float,
) -> tuple[dict[str, FloatArray], dict[str, float]]:
    estimates: dict[str, FloatArray] = {}
    runtimes: dict[str, float] = {}
    for name, solver in METHODS.items():
        start = perf_counter()
        estimates[name] = solver(
            observations,
            time_steps,
            measurement_std=(measurement_std, measurement_std),
            acceleration_spectral_density=(process_density, process_density),
            initial_velocity_std=initial_velocity_std,
        )
        runtimes[name] = (perf_counter() - start) * 1000.0
    return estimates, runtimes


def _draw_box(
    image: NDArray[np.uint8],
    box: FloatArray,
    color: tuple[int, int, int],
    label: str,
) -> None:
    if not np.isfinite(box).all() or box[2] <= 0 or box[3] <= 0:
        return
    height, width = image.shape[:2]
    x1 = int(np.clip(round(box[0]), 0, width - 1))
    y1 = int(np.clip(round(box[1]), 0, height - 1))
    x2 = int(np.clip(round(box[0] + box[2]), 0, width - 1))
    y2 = int(np.clip(round(box[1] + box[3]), 0, height - 1))
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        image,
        label,
        (x1, max(18, y1 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )


def _render_video(
    output_path: Path,
    image_dir: Path,
    frame_numbers: NDArray[np.int64],
    target_id: int,
    mode: str,
    missing: BoolArray,
    truth_xywh: FloatArray,
    noisy_xywh: FloatArray,
    estimate_xywh: FloatArray,
    fps: float,
    max_state_difference: float,
) -> None:
    first_path = image_dir / f"img{frame_numbers[0]:06d}.jpg"
    first_image = cv2.imread(str(first_path))
    if first_image is None:
        raise FileNotFoundError(f"could not read sequence frame {first_path}")
    height, width = first_image.shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {output_path}")

    try:
        for index, frame_number in enumerate(frame_numbers):
            image_path = image_dir / f"img{frame_number:06d}.jpg"
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(f"could not read sequence frame {image_path}")
            _draw_box(image, noisy_xywh[index], (255, 190, 0), "Noisy detection")
            _draw_box(image, estimate_xywh[index], (0, 0, 255), "Block Cholesky")
            _draw_box(image, truth_xywh[index], (0, 220, 0), "Ground truth")

            cv2.rectangle(image, (0, 0), (width, 66), (0, 0, 0), thickness=-1)
            cv2.putText(
                image,
                f"UAVDT M0703 | track {target_id} | {mode} dropout | "
                f"frame {frame_number}/{frame_numbers[-1]}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            status = "NO SYNTHETIC DETECTION" if missing[index] else "DETECTION PRESENT"
            cv2.putText(
                image,
                f"{status} | QR/RTS max state difference: {max_state_difference:.2e}",
                (12, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 210, 255) if missing[index] else (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            writer.write(image)
    finally:
        writer.release()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty results to {path}")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_metric_plot(
    output_path: Path,
    summaries: list[dict[str, object]],
) -> None:
    methods = [
        "Noisy detections (observed frames only)",
        "Block Cholesky",
        "Dense QR",
        "RTS smoother",
    ]
    modes = ["random", "bursty"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for row_index, mode in enumerate(modes):
        matching = {
            str(item["method"]): item
            for item in summaries
            if item["dropout_mode"] == mode
        }
        x = np.arange(2)
        width = 0.18
        for column, metric, title in (
            (0, "center_rmse_px", "Center RMSE (px)"),
            (1, "mean_iou", "Mean IoU"),
        ):
            axis = axes[row_index, column]
            for method_index, method in enumerate(methods):
                row = matching[method]
                observed_value = row[f"{metric}_observed"]
                dropped_value = (
                    float("nan")
                    if method == methods[0]
                    else row[f"{metric}_dropped"]
                )
                offset = (method_index - 1.5) * width
                axis.bar(
                    x + offset,
                    [observed_value, dropped_value],
                    width,
                    label=method,
                )
            axis.set_xticks(
                x,
                ["Observed frames", "Artificially dropped frames"],
            )
            axis.set_title(f"{mode.title()} dropout: {title}")
            axis.grid(axis="y", alpha=0.25)
            if row_index == 0 and column == 0:
                axis.legend(fontsize=7)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _report_value(value: object, decimals: int) -> str:
    number = float(value)
    return f"{number:.{decimals}f}" if np.isfinite(number) else "n/a"


def _write_results_report(
    output_path: Path,
    summaries: list[dict[str, object]],
    target_id: int,
    first_frame: int,
    last_frame: int,
    seed: int,
    measurement_std: float,
    process_density: float,
    initial_velocity_std: float,
    fps: float,
    missing_rate: float,
    mean_burst_length: float,
    render_videos: bool,
) -> None:
    lines = [
        "# UAVDT M0703 single-track reconstruction",
        "",
        f"- Sequence: M0703; target ID: {target_id}; frames: {first_frame}–{last_frame}.",
        f"- Random seed: {seed}; measurement-noise standard deviation: {measurement_std:g} px.",
        f"- Missing-frame target rate: {missing_rate:.0%}; burst mean: {mean_burst_length:g} frames.",
        (
            f"- Model settings: {fps:g} fps time step, process-noise density "
            f"{process_density:g} px^2/s^3, initial velocity standard deviation "
            f"{initial_velocity_std:g} px/s."
        ),
        (
            "- Original `*_gt.txt` boxes are ground truth. Noise and dropouts are "
            "simulated; these are not detector outputs."
        ),
        "",
        (
            "Center RMSE is the root mean squared Euclidean center error. The baseline "
            "uses only visible noisy detections; estimates are scored on all valid "
            "ground-truth frames and separately on artificially dropped frames."
        ),
        "",
        (
            "| Dropout | Method | Center RMSE (all / dropped or visible, px) | "
            "Width MAE (px) | Height MAE (px) | Mean IoU (all / dropped or visible) |"
        ),
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            "| {mode} | {method} | {center_all} / {center_dropped} | "
            "{width} | {height} | {iou_all} / {iou_dropped} |".format(
                mode=row["dropout_mode"],
                method=row["method"],
                center_all=_report_value(row["center_rmse_px_all"], 3),
                center_dropped=_report_value(row["center_rmse_px_dropped"], 3),
                width=_report_value(row["width_mae_px_all"], 3),
                height=_report_value(row["height_mae_px_all"], 3),
                iou_all=_report_value(row["mean_iou_all"], 4),
                iou_dropped=_report_value(row["mean_iou_dropped"], 4),
            )
        )
    lines.extend(
        [
            "",
            (
                "The dense QR and RTS implementations should agree with block Cholesky "
                "under the same linear-Gaussian model. This one track and one seed are a "
                "reproducible demonstration, not a population-level accuracy or runtime study."
            ),
            "",
            "Files: `summary.csv`, `per_frame_metrics.csv`, and `metrics.png`."
            if not render_videos
            else (
                "Files: `summary.csv`, `per_frame_metrics.csv`, `metrics.png`, "
                f"`M0703_track{target_id}_random.mp4`, and "
                f"`M0703_track{target_id}_bursty.mp4`."
            ),
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_demo(
    annotations_path: Path,
    image_dir: Path,
    output_dir: Path,
    target_id: int = 44,
    seed: int = 42,
    fps: float = 30.0,
    measurement_std: float = 5.0,
    process_density: float = 50.0,
    initial_velocity_std: float = 50.0,
    missing_rate: float = 0.30,
    mean_burst_length: float = 8.0,
    render_videos: bool = True,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if fps <= 0:
        raise ValueError("fps must be positive")
    frame_numbers, truth_xywh, valid = load_mot_track(annotations_path, target_id)
    if not valid[0]:
        raise ValueError(
            "the first selected frame must have a valid annotation to initialize the estimator"
        )
    if not np.all(valid):
        raise ValueError(
            "this demonstration expects a valid ground-truth box for every frame "
            "between the selected track's first and last annotations"
        )

    truth_center, truth_size = xywh_to_center_size(truth_xywh)
    noise_rng = np.random.default_rng(seed)
    noisy_center = truth_center + noise_rng.normal(
        0.0,
        measurement_std,
        size=truth_center.shape,
    )
    noisy_size = truth_size + noise_rng.normal(
        0.0,
        measurement_std,
        size=truth_size.shape,
    )
    time_steps = np.full(frame_numbers.size - 1, 1.0 / fps)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []
    frame_rows: list[dict[str, object]] = []
    plot_rows: list[dict[str, object]] = []
    mode_specs = (("random", seed + 1), ("bursty", seed + 2))

    for mode, mask_seed in mode_specs:
        missing = make_dropout_mask(
            frame_numbers.size,
            mode,
            missing_rate,
            mask_seed,
            mean_burst_length,
        )
        center_observations = noisy_center.copy()
        size_observations = noisy_size.copy()
        center_observations[missing] = np.nan
        size_observations[missing] = np.nan

        center_estimates, center_runtimes = _estimate_channel(
            center_observations,
            time_steps,
            measurement_std,
            process_density,
            initial_velocity_std,
        )
        size_estimates, size_runtimes = _estimate_channel(
            size_observations,
            time_steps,
            measurement_std,
            process_density,
            initial_velocity_std,
        )
        noisy_xywh = center_size_to_xywh(noisy_center, noisy_size)
        noisy_xywh[missing] = np.nan

        state_outputs: dict[str, tuple[FloatArray, FloatArray]] = {}
        box_outputs: dict[str, FloatArray] = {}
        for method in METHODS:
            state_center = center_estimates[method]
            state_size = size_estimates[method]
            state_outputs[method] = (state_center, state_size)
            box_outputs[method] = center_size_to_xywh(
                state_center[:, :2],
                state_size[:, :2],
            )

        block_center, block_size = state_outputs["Block Cholesky"]
        differences = {
            method: max(
                float(np.max(np.abs(center - block_center))),
                float(np.max(np.abs(size - block_size))),
            )
            for method, (center, size) in state_outputs.items()
        }
        for method, difference in differences.items():
            if difference > 1e-6:
                raise RuntimeError(
                    f"{method} differs from block Cholesky by {difference:.3e}"
                )

        for method, predicted_boxes in box_outputs.items():
            metrics = _summarize(truth_xywh, predicted_boxes, valid, missing)
            summary_row: dict[str, object] = {
                "dropout_mode": mode,
                "method": method,
                "target_id": target_id,
                "seed": seed,
                "missing_frames": int(missing.sum()),
                "runtime_ms_two_channels": (
                    center_runtimes[method] + size_runtimes[method]
                ),
                "max_state_difference_from_block": differences[method],
            }
            summary_row.update(metrics)
            summary_rows.append(summary_row)
            plot_rows.append(summary_row)

            for index, frame_number in enumerate(frame_numbers):
                truth = truth_xywh[index]
                estimate = predicted_boxes[index]
                center_error = float(
                    np.linalg.norm(
                        state_outputs[method][0][index, :2] - truth_center[index]
                    )
                )
                frame_rows.append(
                    {
                        "dropout_mode": mode,
                        "method": method,
                        "frame": int(frame_number),
                        "target_id": target_id,
                        "synthetic_dropout": bool(missing[index]),
                        "gt_x": float(truth[0]),
                        "gt_y": float(truth[1]),
                        "gt_width": float(truth[2]),
                        "gt_height": float(truth[3]),
                        "estimate_x": float(estimate[0]),
                        "estimate_y": float(estimate[1]),
                        "estimate_width": float(estimate[2]),
                        "estimate_height": float(estimate[3]),
                        "center_error_px": center_error,
                        "width_abs_error_px": abs(estimate[2] - truth[2]),
                        "height_abs_error_px": abs(estimate[3] - truth[3]),
                        "iou": box_iou(truth, estimate),
                    }
                )

        baseline_metrics = _summarize(
            truth_xywh,
            noisy_xywh,
            valid,
            missing,
            observed_only=True,
        )
        baseline_row: dict[str, object] = {
            "dropout_mode": mode,
            "method": "Noisy detections (observed frames only)",
            "target_id": target_id,
            "seed": seed,
            "missing_frames": int(missing.sum()),
            "runtime_ms_two_channels": float("nan"),
            "max_state_difference_from_block": float("nan"),
        }
        baseline_row.update(baseline_metrics)
        summary_rows.append(baseline_row)
        plot_rows.append(baseline_row)

        for index, frame_number in enumerate(frame_numbers):
            truth = truth_xywh[index]
            estimate = noisy_xywh[index]
            has_estimate = np.isfinite(estimate).all()
            center_error = (
                float(np.linalg.norm(noisy_center[index] - truth_center[index]))
                if has_estimate
                else float("nan")
            )
            frame_rows.append(
                {
                    "dropout_mode": mode,
                    "method": "Noisy detections (observed frames only)",
                    "frame": int(frame_number),
                    "target_id": target_id,
                    "synthetic_dropout": bool(missing[index]),
                    "gt_x": float(truth[0]),
                    "gt_y": float(truth[1]),
                    "gt_width": float(truth[2]),
                    "gt_height": float(truth[3]),
                    "estimate_x": float(estimate[0]),
                    "estimate_y": float(estimate[1]),
                    "estimate_width": float(estimate[2]),
                    "estimate_height": float(estimate[3]),
                    "center_error_px": center_error,
                    "width_abs_error_px": abs(estimate[2] - truth[2]) if has_estimate else float("nan"),
                    "height_abs_error_px": abs(estimate[3] - truth[3]) if has_estimate else float("nan"),
                    "iou": box_iou(truth, estimate) if has_estimate else float("nan"),
                }
            )

        if render_videos:
            _render_video(
                output_dir / f"M0703_track{target_id}_{mode}.mp4",
                image_dir,
                frame_numbers,
                target_id,
                mode,
                missing,
                truth_xywh,
                noisy_xywh,
                box_outputs["Block Cholesky"],
                fps,
                max(differences.values()),
            )

    _write_csv(output_dir / "summary.csv", summary_rows)
    _write_csv(output_dir / "per_frame_metrics.csv", frame_rows)
    _write_metric_plot(output_dir / "metrics.png", plot_rows)
    _write_results_report(
        output_dir / "results.md",
        summary_rows,
        target_id,
        int(frame_numbers[0]),
        int(frame_numbers[-1]),
        seed,
        measurement_std,
        process_density,
        initial_velocity_std,
        fps,
        missing_rate,
        mean_burst_length,
        render_videos,
    )
    run_info = {
        "dataset": "UAVDT Benchmark-M",
        "sequence": "M0703",
        "annotation_format": "MOT *_gt.txt",
        "target_id": target_id,
        "first_frame": int(frame_numbers[0]),
        "last_frame": int(frame_numbers[-1]),
        "number_of_annotated_frames": int(valid.sum()),
        "seed": seed,
        "measurement_noise": "independent Gaussian, standard deviation in pixels",
        "measurement_std_px": measurement_std,
        "missing_rate_target": missing_rate,
        "dropout_modes": ["random", "Gilbert-Elliott bursty"],
        "mean_burst_length_frames": mean_burst_length,
        "fps_assumption": fps,
        "process_noise_density": process_density,
        "initial_velocity_std_px_per_second": initial_velocity_std,
        "note": (
            "The original MOT boxes are evaluation ground truth. Noise and "
            "dropouts are simulated; these are not detector outputs."
        ),
    }
    (output_dir / "run_info.json").write_text(
        json.dumps(run_info, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary_rows, frame_rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render and score a reproducible one-track UAVDT reconstruction demo."
    )
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target-id", type=int, default=44)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--measurement-std", type=float, default=5.0)
    parser.add_argument("--process-density", type=float, default=50.0)
    parser.add_argument("--initial-velocity-std", type=float, default=50.0)
    parser.add_argument("--missing-rate", type=float, default=0.30)
    parser.add_argument("--mean-burst-length", type=float, default=8.0)
    parser.add_argument(
        "--no-videos",
        action="store_true",
        help="skip the video overlays (useful for repeated accuracy runs)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary, _ = run_demo(
        annotations_path=args.annotations,
        image_dir=args.images,
        output_dir=args.output,
        target_id=args.target_id,
        seed=args.seed,
        fps=args.fps,
        measurement_std=args.measurement_std,
        process_density=args.process_density,
        initial_velocity_std=args.initial_velocity_std,
        missing_rate=args.missing_rate,
        mean_burst_length=args.mean_burst_length,
        render_videos=not args.no_videos,
    )
    print(f"Generated results in {args.output.resolve()}")
    print("dropout | method | center RMSE all/dropped | width/height MAE | IoU all/dropped")
    for row in summary:
        print(
            f"{row['dropout_mode']} | {row['method']} | "
            f"{row['center_rmse_px_all']:.3f}/{row['center_rmse_px_dropped']:.3f} px | "
            f"{row['width_mae_px_all']:.3f}/{row['height_mae_px_all']:.3f} px | "
            f"{row['mean_iou_all']:.4f}/{row['mean_iou_dropped']:.4f}"
        )


if __name__ == "__main__":
    main()
