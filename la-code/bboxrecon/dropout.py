"""Моделі пропусків (dropout) детекцій та шуму вимірювань.

Маска: bool-масив довжини T, True = кадр спостерігається, False = пропущено.

* random  — i.i.d. Бернуллі: P(пропуск) = p.
* bursty  — ланцюг Гілберта–Елліотта (2 стани: GOOD/BAD).
      P(GOOD->BAD) = a,  P(BAD->GOOD) = b = 1 / mean_burst
  Стаціонарна частка пропусків pi_BAD = a / (a + b) = p  =>  a = p*b / (1-p).
  Довжина серії пропусків ~ Geometric(b), середнє = mean_burst.
  Тобто обидва режими мають ОДНАКОВИЙ очікуваний відсоток пропусків,
  але різну структуру — це і є суть порівняння.
"""
from __future__ import annotations

import numpy as np


def _apply_endpoints(mask: np.ndarray, keep_endpoints: bool) -> np.ndarray:
    if keep_endpoints and mask.size:
        mask[0] = True
        mask[-1] = True
    return mask


def random_dropout(T: int, p: float, rng: np.random.Generator, keep_endpoints: bool = True) -> np.ndarray:
    """I.i.d. пропуски з ймовірністю p."""
    if not 0.0 <= p < 1.0:
        raise ValueError("p має бути в [0, 1)")
    mask = rng.random(T) >= p
    return _apply_endpoints(mask, keep_endpoints)


def bursty_dropout(T: int, p: float, mean_burst: float, rng: np.random.Generator,
                   keep_endpoints: bool = True) -> np.ndarray:
    """Пачкові (bursty) пропуски за моделлю Гілберта–Елліотта."""
    if not 0.0 <= p < 1.0:
        raise ValueError("p має бути в [0, 1)")
    if mean_burst < 1.0:
        raise ValueError("mean_burst >= 1")
    if p == 0.0:
        return np.ones(T, dtype=bool)
    b = 1.0 / mean_burst
    a = p * b / (1.0 - p)
    if a > 1.0:
        raise ValueError(f"Недосяжно: p={p} з mean_burst={mean_burst} дає a={a:.2f} > 1")
    mask = np.empty(T, dtype=bool)
    bad = rng.random() < p                     # старт зі стаціонарного розподілу
    u = rng.random(T)
    for t in range(T):
        mask[t] = not bad
        bad = (u[t] >= b) if bad else (u[t] < a)
    return _apply_endpoints(mask, keep_endpoints)


def add_measurement_noise(gt: np.ndarray, sigma, rng: np.random.Generator,
                          relative_wh: bool = False, min_size: float = 1.0) -> np.ndarray:
    """Додає гаусівський шум до [cx, cy, w, h].

    sigma — (sx, sy, sw, sh) у пікселях. Якщо relative_wh=True, то
    sx, sw — частки від w, а sy, sh — частки від h (шум детектора
    зазвичай пропорційний розміру об'єкта).
    """
    sigma = np.asarray(sigma, dtype=float).reshape(1, 4)
    if relative_wh:
        scale = np.stack([gt[:, 2], gt[:, 3], gt[:, 2], gt[:, 3]], axis=1)
        std = sigma * scale
    else:
        std = np.broadcast_to(sigma, gt.shape)
    y = gt + std * rng.standard_normal(gt.shape)
    y[:, 2:] = np.maximum(y[:, 2:], min_size)
    return y


def burst_lengths(mask: np.ndarray) -> np.ndarray:
    """Довжини суцільних серій пропусків (False)."""
    m = np.concatenate([[False], ~np.asarray(mask, bool), [False]]).astype(np.int8)
    d = np.diff(m)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return ends - starts


def mask_stats(mask: np.ndarray) -> dict:
    bl = burst_lengths(mask)
    return {
        "T": int(mask.size),
        "missing_rate": float(1.0 - mask.mean()) if mask.size else 0.0,
        "n_bursts": int(bl.size),
        "mean_burst": float(bl.mean()) if bl.size else 0.0,
        "max_burst": int(bl.max()) if bl.size else 0,
    }
