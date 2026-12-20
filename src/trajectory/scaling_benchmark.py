"""Measure structured-solver scaling and small-problem dtype/conditioning behavior."""

from __future__ import annotations

import argparse
import csv
import gc
import time
import tracemalloc
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .reconstruction import (
    _prepare_trajectory,
    _residual_factors,
    rts_smoother,
    solve_batch_block_cholesky,
    solve_batch_dense_qr,
)

FloatArray = NDArray[np.float64]
STRUCTURED_SOLVERS = {
    "Block Cholesky": solve_batch_block_cholesky,
    "RTS smoother": rts_smoother,
}


def _observations(n_frames: int) -> tuple[FloatArray, FloatArray]:
    time_steps = np.full(n_frames - 1, 1.0 / 25.0)
    frame = np.arange(n_frames, dtype=np.float64)
    observations = np.column_stack((100.0 + frame * 0.4, 80.0 + frame * 0.2))
    if n_frames > 3:
        observations[2::9] = np.nan
    return observations, time_steps


def _measure_solver(
    solver,
    observations: FloatArray,
    time_steps: FloatArray,
    measurement_std: float,
    process_density: float,
) -> tuple[float, float]:
    options = {
        "measurement_std": measurement_std,
        "acceleration_spectral_density": process_density,
    }
    gc.collect()
    start = time.perf_counter()
    result = solver(observations, time_steps, **options)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    del result

    gc.collect()
    tracemalloc.start()
    result = solver(observations, time_steps, **options)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del result
    return elapsed_ms, peak_bytes / (1024**2)


def _whitened_design(
    n_frames: int,
    measurement_std: float,
    process_density: float,
) -> tuple[FloatArray, FloatArray]:
    observations, time_steps = _observations(n_frames)
    problem = _prepare_trajectory(
        observations,
        time_steps,
        measurement_std,
        process_density,
        50.0,
    )
    rows = []
    targets = []
    for frame_blocks, target, covariance in _residual_factors(problem):
        design = np.zeros((target.size, n_frames * 4))
        for frame, block in frame_blocks:
            start = frame * 4
            design[:, start : start + 4] = block
        noise_cholesky = np.linalg.cholesky(covariance)
        rows.append(np.linalg.solve(noise_cholesky, design))
        targets.append(np.linalg.solve(noise_cholesky, target))
    return np.vstack(rows), np.concatenate(targets)


def _dtype_condition_rows(
    n_frames: int,
    measurement_std: float,
    process_density: float,
) -> list[dict[str, object]]:
    design, target = _whitened_design(n_frames, measurement_std, process_density)
    q64, r64 = np.linalg.qr(design, mode="reduced")
    reference = np.linalg.solve(r64, q64.T @ target)
    result = []
    for name, dtype in (
        ("float16", np.float16),
        ("float32", np.float32),
        ("float64", np.float64),
        ("float128", np.longdouble),
        ("int64", np.int64),
    ):
        row: dict[str, object] = {
            "dtype": name,
            "design_condition_number_float64": float(np.linalg.cond(design)),
            "max_abs_solution_error": float("nan"),
            "output_dtype": "unavailable",
            "status": "unsupported",
        }
        try:
            typed_design = design.astype(dtype)
            typed_target = target.astype(dtype)
            q, r = np.linalg.qr(typed_design, mode="reduced")
            estimate = np.linalg.solve(r, q.T @ typed_target)
            row["output_dtype"] = str(estimate.dtype)
            row["max_abs_solution_error"] = float(
                np.max(np.abs(estimate.astype(np.float64) - reference))
            )
            row["status"] = (
                "not meaningful: integer inputs quantize the design"
                if np.issubdtype(dtype, np.integer)
                else "supported"
            )
        except (TypeError, ValueError, np.linalg.LinAlgError) as error:
            row["status"] = f"unsupported: {type(error).__name__}: {error}"
        result.append(row)

    observations, time_steps = _observations(n_frames)
    options = {
        "measurement_std": measurement_std,
        "acceleration_spectral_density": process_density,
    }
    estimate64 = solve_batch_block_cholesky(observations, time_steps, **options)
    estimate32 = solve_batch_block_cholesky(
        observations.astype(np.float32),
        time_steps.astype(np.float32),
        **options,
    )
    result.append(
        {
            "dtype": "block-solver input float32",
            "design_condition_number_float64": float(np.linalg.cond(design)),
            "max_abs_solution_error": float(
                np.max(np.abs(estimate32 - estimate64))
            ),
            "output_dtype": str(estimate32.dtype),
            "status": "inputs explicitly promoted to float64 by solver",
        }
    )
    return result


def run_benchmark(
    output_dir: Path,
    lengths: list[int],
    dense_max_frames: int = 64,
    condition_frames: int = 32,
    measurement_std: float = 5.0,
    process_density: float = 50.0,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if not lengths or any(length < 1 for length in lengths):
        raise ValueError("lengths must contain positive frame counts")
    if dense_max_frames < 1 or condition_frames < 1:
        raise ValueError("dense_max_frames and condition_frames must be positive")

    scaling_rows: list[dict[str, object]] = []
    for n_frames in sorted(set(lengths)):
        observations, time_steps = _observations(n_frames)
        solvers = dict(STRUCTURED_SOLVERS)
        if n_frames <= dense_max_frames:
            solvers["Dense QR"] = solve_batch_dense_qr
        for name, solver in solvers.items():
            runtime_ms, peak_mib = _measure_solver(
                solver,
                observations,
                time_steps,
                measurement_std,
                process_density,
            )
            scaling_rows.append(
                {
                    "frames": n_frames,
                    "method": name,
                    "runtime_ms": runtime_ms,
                    "peak_traced_mib": peak_mib,
                    "input_dtype": "float64",
                }
            )

    dtype_rows = _dtype_condition_rows(
        condition_frames,
        measurement_std,
        process_density,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "scaling.csv", scaling_rows)
    _write_csv(output_dir / "dtype_conditioning.csv", dtype_rows)
    notes = [
        "# Solver scaling and numerical study",
        "",
        (
            "Runtime is a single untraced solver call. Peak memory is the maximum "
            "Python/NumPy allocation traced by `tracemalloc` during a separate "
            "solver call; it excludes arrays prepared before the call and is not "
            "process RSS."
        ),
        "",
        (
            f"Dense QR was run only through {dense_max_frames} frames because it "
            "constructs a dense design matrix. Structured methods were run at "
            f"{', '.join(map(str, sorted(set(lengths))))} frames."
        ),
        "",
        (
            "Condition numbers are for the whitened residual design matrix, not "
            "the 2-by-4 observation selector sometimes named H. Float16, float32, "
            "float64, float128, and integer QR support is measured on this NumPy/"
            "LAPACK build. Integer inputs are deliberately marked non-meaningful: "
            "they quantize the design matrix even if LAPACK accepts them. The "
            "production block solver intentionally converts inputs to float64; "
            "its float32 comparison verifies this promotion, not native float32 "
            "arithmetic."
        ),
        "",
    ]
    (output_dir / "BENCHMARK_NOTES.md").write_text(
        "\n".join(notes),
        encoding="utf-8",
    )
    return scaling_rows, dtype_rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty results to {path}")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path.home() / "Downloads" / "LA_DS_solver_benchmark",
    )
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[100, 1_000, 10_000, 50_000],
    )
    parser.add_argument("--dense-max-frames", type=int, default=64)
    parser.add_argument("--condition-frames", type=int, default=32)
    parser.add_argument("--measurement-std", type=float, default=5.0)
    parser.add_argument("--process-density", type=float, default=50.0)
    args = parser.parse_args()
    scaling, dtypes = run_benchmark(
        args.output,
        args.lengths,
        args.dense_max_frames,
        args.condition_frames,
        args.measurement_std,
        args.process_density,
    )
    print(f"Wrote {len(scaling)} scaling rows and {len(dtypes)} dtype rows")
    for row in scaling:
        print(
            f"{row['frames']:>8} | {row['method']:14s} | "
            f"{row['runtime_ms']:>10.2f} ms | "
            f"{row['peak_traced_mib']:.2f} MiB traced"
        )
    for row in dtypes:
        print(f"{row['dtype']:>24} | {row['status']}")


if __name__ == "__main__":
    main()
