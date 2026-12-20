"""Generate a small synthetic GIF illustrating offline trajectory smoothing."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from kalman_filter import KalmanFilter
from trajectory import solve_batch_block_cholesky


def main() -> None:
    frame_count = 48
    frames = np.arange(frame_count)
    time_steps = np.full(frame_count - 1, 1 / 25)
    truth = np.column_stack(
        (
            80 + 1.8 * frames + 0.018 * frames**2,
            120 - 1.1 * frames + 0.012 * frames**2,
        )
    )
    rng = np.random.default_rng(42)
    observations = truth + rng.normal(0, 3.0, truth.shape)
    missing = (frames >= 17) & (frames <= 26)
    observations[missing] = np.nan

    settings = {
        "measurement_std": 3.0,
        "acceleration_spectral_density": 35.0,
        "initial_velocity_std": 50.0,
    }
    offline = solve_batch_block_cholesky(observations, time_steps, **settings)
    measurements = [
        row if np.isfinite(row).all() else None for row in observations
    ]
    causal, _ = KalmanFilter(
        observations[0],
        sigma=3.0,
        qc=np.diag([35.0, 35.0]),
    ).run(measurements, time_steps)

    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    ax.plot(
        truth[:, 0],
        truth[:, 1],
        color="0.35",
        linewidth=1.5,
        alpha=0.65,
        label="Synthetic truth",
    )
    observed = np.isfinite(observations).all(axis=1)
    ax.scatter(
        observations[observed, 0],
        observations[observed, 1],
        color="#2a9d8f",
        s=22,
        label="Noisy observations",
        zorder=3,
    )
    ax.plot(
        offline[:, 0],
        offline[:, 1],
        color="#2166ac",
        linewidth=2.2,
        label="Offline block Cholesky",
    )
    ax.plot(
        causal[:, 0],
        causal[:, 1],
        color="#d95f02",
        linewidth=1.8,
        linestyle="--",
        label="Causal Kalman",
    )
    offline_cursor, = ax.plot([], [], "o", color="#2166ac", markersize=8)
    causal_cursor, = ax.plot([], [], "s", color="#d95f02", markersize=7)
    status = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top")

    ax.set_title("Offline reconstruction can use measurements after a gap")
    ax.set_xlabel("center x (synthetic pixels)")
    ax.set_ylabel("center y (synthetic pixels; downward)")
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", fontsize=8)

    def update(frame: int):
        offline_cursor.set_data([offline[frame, 0]], [offline[frame, 1]])
        causal_cursor.set_data([causal[frame, 0]], [causal[frame, 1]])
        measurement_status = "withheld" if missing[frame] else "observed"
        status.set_text(f"Frame {frame + 1}/{frame_count}: {measurement_status}")
        return offline_cursor, causal_cursor, status

    animation = FuncAnimation(
        fig,
        update,
        frames=frame_count,
        interval=125,
        blit=False,
        repeat=True,
    )
    output = Path(__file__).with_name("trajectory_reconstruction_demo.gif")
    animation.save(output, writer=PillowWriter(fps=8))
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
