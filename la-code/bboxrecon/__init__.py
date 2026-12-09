"""bboxrecon — завантаження та дропаут даних для реконструкції траєкторій bounding box.

Стан на кадр t: z_t = [cx, cy, w, h]  (центр, ширина, висота, у пікселях).
Траєкторія довжини T — матриця (T, 4) або стекований вектор довжини 4T.
"""
from .synthetic import SyntheticConfig, generate_track, generate_tracks
from .dropout import (
    random_dropout,
    bursty_dropout,
    add_measurement_noise,
    mask_stats,
    burst_lengths,
)
from .protocol import DropoutConfig, Episode, apply_protocol, build_benchmark, save_benchmark, load_benchmark
from .linalg_utils import stack, unstack, observed_indices, selection_matrix
from . import detrac, dashboard

__all__ = [
    "SyntheticConfig", "generate_track", "generate_tracks",
    "random_dropout", "bursty_dropout", "add_measurement_noise", "mask_stats", "burst_lengths",
    "DropoutConfig", "Episode", "apply_protocol", "build_benchmark", "save_benchmark", "load_benchmark",
    "stack", "unstack", "observed_indices", "selection_matrix", "detrac", "dashboard",
]
__version__ = "0.1.0"
