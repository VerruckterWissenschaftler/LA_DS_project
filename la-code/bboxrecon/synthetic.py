"""Синтетичний генератор траєкторій bounding box.

Модель: незалежна для кожної з 4 координат [cx, cy, w, h] модель постійної
швидкості (constant velocity, CV) з білим шумом прискорення:

    s_{t+1} = F s_t + q_t,   s_t = [p_t, v_t]^T,
    F = [[1, dt], [0, 1]],
    Q = sigma_a^2 * [[dt^3/3, dt^2/2], [dt^2/2, dt]].

Саме таку динаміку потім використовують KF/RTS та блочний Холецький
(тридіагональна блочна структура матриці точності).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SyntheticConfig:
    T: int = 200                     # кількість кадрів
    dt: float = 1.0                  # крок часу (кадр)
    # std білого шуму прискорення для [cx, cy, w, h] (пікс/кадр^2)
    accel_std: tuple = (0.15, 0.15, 0.02, 0.02)
    # кадр, у межах якого стартує bbox
    frame_size: tuple = (960, 540)
    init_size_range: tuple = (30.0, 150.0)   # початкові w, h
    init_speed_std: tuple = (1.5, 0.8, 0.1, 0.1)
    min_size: float = 5.0            # мінімальні w, h (обрізання)
    seed: int | None = 0


def cv_matrices(dt: float, accel_std: float):
    """Матриці F, Q для однієї координати (стан [p, v])."""
    F = np.array([[1.0, dt], [0.0, 1.0]])
    Q = accel_std ** 2 * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    return F, Q


def generate_track(cfg: SyntheticConfig, rng: np.random.Generator | None = None):
    """Генерує одну траєкторію.

    Returns
    -------
    gt : (T, 4) — істинні [cx, cy, w, h]
    vel : (T, 4) — істинні швидкості
    """
    rng = np.random.default_rng(cfg.seed) if rng is None else rng
    W, H = cfg.frame_size
    lo, hi = cfg.init_size_range
    p0 = np.array([
        rng.uniform(0.2 * W, 0.8 * W),
        rng.uniform(0.2 * H, 0.8 * H),
        rng.uniform(lo, hi),
        rng.uniform(lo, hi),
    ])
    v0 = rng.normal(0.0, cfg.init_speed_std)

    gt = np.empty((cfg.T, 4))
    vel = np.empty((cfg.T, 4))
    for k in range(4):
        F, Q = cv_matrices(cfg.dt, cfg.accel_std[k])
        L = np.linalg.cholesky(Q + 1e-12 * np.eye(2))
        s = np.array([p0[k], v0[k]])
        for t in range(cfg.T):
            gt[t, k], vel[t, k] = s
            s = F @ s + L @ rng.standard_normal(2)
    gt[:, 2:] = np.maximum(gt[:, 2:], cfg.min_size)
    return gt, vel


def generate_tracks(cfg: SyntheticConfig, n: int):
    """Генерує n незалежних траєкторій (відтворювано від cfg.seed)."""
    rng = np.random.default_rng(cfg.seed)
    return [generate_track(cfg, rng)[0] for _ in range(n)]
