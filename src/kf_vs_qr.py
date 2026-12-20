"""Compare offline reconstruction methods on noisy, partially missing DETRAC tracks."""

from __future__ import annotations

import argparse
import csv
import importlib.util
from collections.abc import Callable, Mapping
from pathlib import Path
from time import perf_counter
from types import ModuleType

import cv2
import numpy as np
from numpy.typing import NDArray

import detrac_test as detrac
from kalman_filter import KalmanFilter
from trajectory import (
    rts_smoother,
    solve_batch_block_cholesky,
    solve_batch_dense_qr,
)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Track = Mapping[int, tuple[float, float, float, float]]

METHODS: dict[str, Callable[..., FloatArray] | None] = {
    "Block Cholesky": solve_batch_block_cholesky,
    "Dense QR": solve_batch_dense_qr,
    "RTS smoother": rts_smoother,
    "Causal Kalman": None,
}
COLORS = {
    "Ground truth": (0, 220, 0),
    "Noisy detection": (255, 190, 0),
    "Block Cholesky": (0, 0, 255),
    "Dense QR": (255, 0, 0),
    "RTS smoother": (255, 0, 255),
    "Causal Kalman": (0, 220, 255),
}


def _load_dropout_module() -> ModuleType:
    source = Path(__file__).resolve().parents[1] / "la-code" / "bboxrecon" / "dropout.py"
    spec = importlib.util.spec_from_file_location("project_dropout", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load dropout models from {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _track_arrays(track: Track) -> tuple[NDArray[np.int64], FloatArray, BoolArray]:
    if not track:
        raise ValueError("track must contain at least one annotated frame")
    frames = np.arange(min(track), max(track) + 1, dtype=np.int64)
    boxes = np.full((frames.size, 4), np.nan)
    valid = np.zeros(frames.size, dtype=bool)
    for index, frame in enumerate(frames):
        if int(frame) in track:
            boxes[index] = track[int(frame)]
            valid[index] = True
    if not valid[0]:
        raise ValueError("the first frame must have an annotation to initialize the prior")
    return frames, boxes, valid


def _make_observations(
    truth_boxes: FloatArray,
    valid: BoolArray,
    mode: str,
    seed: int,
    sigma: float,
    missing_rate: float,
    mean_burst: float,
) -> tuple[FloatArray, BoolArray]:
    dropout = _load_dropout_module()
    rng = np.random.default_rng(seed)
    if mode == "random":
        detection_mask = dropout.random_dropout(
            len(truth_boxes), missing_rate, rng, keep_endpoints=True
        )
    elif mode == "bursty":
        detection_mask = dropout.bursty_dropout(
            len(truth_boxes),
            missing_rate,
            mean_burst,
            rng,
            keep_endpoints=True,
        )
    else:
        raise ValueError("mode must be 'random' or 'bursty'")

    observed = valid & detection_mask
    if not observed[0]:
        raise ValueError("the first frame must be observed to initialize the prior")
    noisy_boxes = np.full_like(truth_boxes, np.nan)
    noise_rng = np.random.default_rng(seed + 1)
    noisy_boxes[valid] = truth_boxes[valid] + noise_rng.normal(
        0.0, sigma, size=(int(valid.sum()), 4)
    )
    noisy_boxes[valid, 2:] = np.maximum(noisy_boxes[valid, 2:], 1.0)
    observations = noisy_boxes.copy()
    observations[~observed] = np.nan
    return observations, observed


def _estimate_channel(
    observations: FloatArray,
    time_steps: FloatArray,
    method: str,
    sigma: float,
    process_density: float,
    initial_velocity_std: float,
) -> FloatArray:
    if method == "Causal Kalman":
        filter_ = KalmanFilter(
            observations[0],
            sigma=sigma,
            qc=np.diag([process_density, process_density]),
            prior_vel_sd=initial_velocity_std,
        )
        measurements = [
            row if np.isfinite(row).all() else None for row in observations
        ]
        return filter_.run(measurements, time_steps)[0]

    solver = METHODS[method]
    if solver is None:
        raise RuntimeError(f"no solver configured for {method}")
    return solver(
        observations,
        time_steps,
        measurement_std=(sigma, sigma),
        acceleration_spectral_density=(process_density, process_density),
        initial_velocity_std=initial_velocity_std,
    )


def _estimate_boxes(
    observed_boxes: FloatArray,
    time_steps: FloatArray,
    sigma: float,
    process_density: float,
    initial_velocity_std: float,
    include_dense_qr: bool = True,
) -> tuple[dict[str, FloatArray], dict[str, float]]:
    center_observations = observed_boxes[:, :2]
    size_observations = observed_boxes[:, 2:]
    estimates: dict[str, FloatArray] = {}
    runtimes: dict[str, float] = {}
    for method in METHODS:
        if method == "Dense QR" and not include_dense_qr:
            continue
        started = perf_counter()
        center = _estimate_channel(
            center_observations,
            time_steps,
            method,
            sigma,
            process_density,
            initial_velocity_std,
        )
        size = _estimate_channel(
            size_observations,
            time_steps,
            method,
            sigma,
            process_density,
            initial_velocity_std,
        )
        runtimes[method] = (perf_counter() - started) * 1000.0
        estimates[method] = np.column_stack((center[:, :2], size[:, :2]))
    return estimates, runtimes


def _box_iou(first: FloatArray, second: FloatArray) -> float:
    if first[2] <= 0 or first[3] <= 0 or second[2] <= 0 or second[3] <= 0:
        return 0.0
    first_x1, first_y1 = first[:2]
    first_x2, first_y2 = first_x1 + first[2], first_y1 + first[3]
    second_x1, second_y1 = second[:2]
    second_x2, second_y2 = second_x1 + second[2], second_y1 + second[3]
    intersection = max(0.0, min(first_x2, second_x2) - max(first_x1, second_x1))
    intersection *= max(0.0, min(first_y2, second_y2) - max(first_y1, second_y1))
    union = first[2] * first[3] + second[2] * second[3] - intersection
    return float(intersection / union) if union > 0 else 0.0


def _metrics(
    truth_boxes: FloatArray,
    estimates: FloatArray,
    valid: BoolArray,
    observed: BoolArray,
) -> dict[str, float | int]:
    selectors = {
        "all": valid,
        "dropped": valid & ~observed,
        "observed": valid & observed,
    }
    results: dict[str, float | int] = {
        "valid_frames": int(valid.sum()),
        "dropped_valid_frames": int((valid & ~observed).sum()),
        "observed_valid_frames": int((valid & observed).sum()),
    }
    for group, selector in selectors.items():
        if not selector.any():
            values = {
                "center_rmse_px": float("nan"),
                "width_mae_px": float("nan"),
                "height_mae_px": float("nan"),
                "mean_iou": float("nan"),
            }
        else:
            truth = truth_boxes[selector]
            predicted = estimates[selector]
            center_error = np.linalg.norm(predicted[:, :2] - truth[:, :2], axis=1)
            size_error = np.abs(predicted[:, 2:] - truth[:, 2:])
            values = {
                "center_rmse_px": float(np.sqrt(np.mean(center_error**2))),
                "width_mae_px": float(size_error[:, 0].mean()),
                "height_mae_px": float(size_error[:, 1].mean()),
                "mean_iou": float(
                    np.mean([_box_iou(a, b) for a, b in zip(truth, predicted)])
                ),
            }
        for metric, value in values.items():
            results[f"{metric}_{group}"] = value
    return results


def _draw_box(
    image: NDArray[np.uint8],
    box: FloatArray,
    color: tuple[int, int, int],
    label: str,
) -> None:
    if not np.isfinite(box).all() or box[2] <= 0 or box[3] <= 0:
        return
    x1, y1 = round(float(box[0])), round(float(box[1]))
    x2, y2 = round(float(box[0] + box[2])), round(float(box[1] + box[3]))
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        image,
        label,
        (x1, max(18, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


def _render_video(
    path: Path,
    image_dir: Path,
    frames: NDArray[np.int64],
    truth_boxes: FloatArray,
    observed_boxes: FloatArray,
    estimates: dict[str, FloatArray],
    observed: BoolArray,
    fps: float,
) -> None:
    first_path = image_dir / f"img{frames[0]:05d}.jpg"
    first_image = cv2.imread(str(first_path))
    if first_image is None:
        raise FileNotFoundError(f"could not read DETRAC frame {first_path}")
    height, width = first_image.shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {path}")
    try:
        for index, frame in enumerate(frames):
            image_path = image_dir / f"img{frame:05d}.jpg"
            image = cv2.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(f"could not read DETRAC frame {image_path}")
            _draw_box(image, truth_boxes[index], COLORS["Ground truth"], "Ground truth")
            if observed[index]:
                _draw_box(
                    image,
                    observed_boxes[index],
                    COLORS["Noisy detection"],
                    "Noisy detection",
                )
            for name, boxes in estimates.items():
                _draw_box(image, boxes[index], COLORS[name], name)
            if not observed[index]:
                cv2.putText(
                    image,
                    "NO DETECTION",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            writer.write(image)
    finally:
        writer.release()


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty results to {path}")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summarize_runs(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    metrics = (
        "center_rmse_px_all",
        "center_rmse_px_dropped",
        "width_mae_px_all",
        "height_mae_px_all",
        "mean_iou_all",
        "mean_iou_dropped",
        "runtime_ms_two_channels",
    )
    summary = []
    groups = sorted({(str(row["mode"]), str(row["method"])) for row in rows})
    for mode, method in groups:
        matching = [
            row for row in rows if row["mode"] == mode and row["method"] == method
        ]
        item: dict[str, object] = {
            "mode": mode,
            "method": method,
            "runs": len(matching),
        }
        for metric in metrics:
            values = np.asarray([row[metric] for row in matching], dtype=float)
            values = values[np.isfinite(values)]
            item[f"{metric}_mean"] = float(values.mean()) if values.size else float("nan")
            item[f"{metric}_std"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        summary.append(item)
    return summary


def run_experiment(
    xml_path: Path,
    image_dir: Path,
    output_dir: Path,
    target_ids: list[int],
    seeds: list[int],
    modes: list[str],
    fps: float = 25.0,
    sigma: float = 5.0,
    process_density: float = 50.0,
    initial_velocity_std: float = 50.0,
    missing_rate: float = 0.30,
    mean_burst: float = 8.0,
    dense_qr_max_frames: int = 1000,
    render_target: int | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if fps <= 0 or sigma <= 0 or process_density <= 0:
        raise ValueError("fps, sigma, and process_density must be positive")
    if not target_ids or not seeds or not modes:
        raise ValueError("at least one target, seed, and dropout mode are required")
    if dense_qr_max_frames < 1:
        raise ValueError("dense_qr_max_frames must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, object]] = []
    frame_results: list[dict[str, object]] = []

    for target_id in target_ids:
        track = detrac.load_target_track(str(xml_path), target_id)
        frames, truth_boxes, valid = _track_arrays(track)
        time_steps = np.full(frames.size - 1, 1.0 / fps)
        for seed in seeds:
            for mode in modes:
                observed_boxes, observed = _make_observations(
                    truth_boxes,
                    valid,
                    mode,
                    seed,
                    sigma,
                    missing_rate,
                    mean_burst,
                )
                estimates, runtimes = _estimate_boxes(
                    observed_boxes,
                    time_steps,
                    sigma,
                    process_density,
                    initial_velocity_std,
                    include_dense_qr=frames.size <= dense_qr_max_frames,
                )
                reference = estimates["Block Cholesky"]
                differences = {
                    method: float(np.max(np.abs(boxes - reference)))
                    for method, boxes in estimates.items()
                }
                for method, difference in differences.items():
                    if method != "Causal Kalman" and difference > 1e-6:
                        raise RuntimeError(
                            f"{method} differs from block Cholesky by "
                            f"{difference:.3e} for target {target_id}, seed {seed}"
                        )
                    row: dict[str, object] = {
                        "target_id": target_id,
                        "seed": seed,
                        "mode": mode,
                        "method": method,
                        "frames": int(frames.size),
                        "missing_rate_valid": float(
                            (valid & ~observed).sum() / valid.sum()
                        ),
                        "runtime_ms_two_channels": runtimes[method],
                        "max_box_difference_from_block": difference,
                    }
                    row.update(_metrics(truth_boxes, estimates[method], valid, observed))
                    results.append(row)
                    for index, frame in enumerate(frames):
                        truth = truth_boxes[index]
                        estimate = estimates[method][index]
                        frame_results.append(
                            {
                                "target_id": target_id,
                                "seed": seed,
                                "mode": mode,
                                "method": method,
                                "frame": int(frame),
                                "ground_truth_valid": bool(valid[index]),
                                "measurement_observed": bool(observed[index]),
                                "center_error_px": (
                                    float(np.linalg.norm(estimate[:2] - truth[:2]))
                                    if valid[index]
                                    else float("nan")
                                ),
                                "width_abs_error_px": (
                                    float(abs(estimate[2] - truth[2]))
                                    if valid[index]
                                    else float("nan")
                                ),
                                "height_abs_error_px": (
                                    float(abs(estimate[3] - truth[3]))
                                    if valid[index]
                                    else float("nan")
                                ),
                                "iou": (
                                    _box_iou(truth, estimate)
                                    if valid[index]
                                    else float("nan")
                                ),
                            }
                        )

                if render_target == target_id and seed == seeds[0]:
                    video_path = (
                        output_dir
                        / f"detrac_t{target_id}_{mode}_seed{seed}.mp4"
                    )
                    _render_video(
                        video_path,
                        image_dir,
                        frames,
                        truth_boxes,
                        observed_boxes,
                        estimates,
                        observed,
                        fps,
                    )

    summary = _summarize_runs(results)
    _write_rows(output_dir / "per_run_results.csv", results)
    _write_rows(output_dir / "per_frame_results.csv", frame_results)
    _write_rows(output_dir / "summary.csv", summary)
    (output_dir / "EXPERIMENT_NOTES.md").write_text(
        "# UA-DETRAC reconstruction experiment\n\n"
        f"- Targets: {', '.join(map(str, target_ids))}; seeds: "
        f"{', '.join(map(str, seeds))}.\n"
        f"- Settings: {fps:g} fps, sigma={sigma:g} px, process density="
        f"{process_density:g}, initial velocity std={initial_velocity_std:g} px/s.\n"
        f"- Dropouts: {missing_rate:.0%} target rate, mean burst={mean_burst:g} frames.\n\n"
        "Ground-truth annotation boxes are perturbed with independent Gaussian "
        "measurement noise and random/bursty "
        "dropouts. This is a controlled corruption of annotations, not output "
        "from an object detector. Block Cholesky, dense QR, RTS, and the causal "
        "Kalman filter receive the same noisy observations and missing-frame "
        "mask. Dense QR is included only through "
        f"{dense_qr_max_frames} frames as a small/medium reference; its cost "
        "grows rapidly with track length.\n\n"
        "Metrics are calculated only where a ground-truth box exists; "
        "dropped-frame metrics use the valid ground-truth frames whose "
        "measurements were withheld. Videos are produced only for the selected "
        "render target and first seed.\n",
        encoding="utf-8",
    )
    return results, summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare trajectory estimators on UA-DETRAC annotations."
    )
    parser.add_argument(
        "--annotations", "--xml", dest="xml", type=Path, required=True,
        help="MVI_39031 XML or MATLAB annotation file",
    )
    parser.add_argument("--images", type=Path, required=True, help="sequence image directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path.home() / "Downloads" / "LA_DS_DETRAC_results",
    )
    parser.add_argument("--targets", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--modes", choices=("random", "bursty"), nargs="+",
                        default=["random", "bursty"])
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--sigma", type=float, default=5.0)
    parser.add_argument("--process-density", type=float, default=50.0)
    parser.add_argument("--initial-velocity-std", type=float, default=50.0)
    parser.add_argument("--missing-rate", type=float, default=0.30)
    parser.add_argument("--mean-burst", type=float, default=8.0)
    parser.add_argument("--dense-qr-max-frames", type=int, default=1000)
    parser.add_argument("--render-target", type=int)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    results, summary = run_experiment(
        xml_path=args.xml,
        image_dir=args.images,
        output_dir=args.output,
        target_ids=args.targets,
        seeds=args.seeds,
        modes=args.modes,
        fps=args.fps,
        sigma=args.sigma,
        process_density=args.process_density,
        initial_velocity_std=args.initial_velocity_std,
        missing_rate=args.missing_rate,
        mean_burst=args.mean_burst,
        dense_qr_max_frames=args.dense_qr_max_frames,
        render_target=args.render_target,
    )
    print(f"Wrote {len(results)} run rows to {args.output.resolve()}")
    for row in summary:
        print(
            f"{row['mode']:6s} | {row['method']:14s} | "
            f"center RMSE {row['center_rmse_px_all_mean']:.3f} px | "
            f"IoU {row['mean_iou_all_mean']:.4f} | "
            f"time {row['runtime_ms_two_channels_mean']:.2f} ms"
        )


if __name__ == "__main__":
    main()
