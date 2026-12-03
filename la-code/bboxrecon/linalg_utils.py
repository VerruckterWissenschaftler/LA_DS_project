"""Перехід між (T,4) та стекованим вектором 4T — інтерфейс для пунктів 2–3.

Порядок: x = [z_0; z_1; ...; z_{T-1}],  z_t = [cx, cy, w, h]
=> координата k кадру t має індекс 4t + k.
Оператор спостереження H (m x 4T) — вибірка рядків одиничної матриці
для спостережених кадрів:  y_obs = H x + e.
"""
from __future__ import annotations

import numpy as np

D = 4


def stack(Z: np.ndarray) -> np.ndarray:
    return np.asarray(Z).reshape(-1)


def unstack(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).reshape(-1, D)


def observed_indices(mask: np.ndarray) -> np.ndarray:
    t = np.flatnonzero(mask)
    return (D * t[:, None] + np.arange(D)[None, :]).reshape(-1)


def selection_matrix(mask: np.ndarray, sparse: bool = True):
    """H: (4*n_obs, 4T). За замовчуванням scipy.sparse (якщо доступно)."""
    T = mask.size
    idx = observed_indices(mask)
    if sparse:
        try:
            import scipy.sparse as sp
            return sp.csr_matrix((np.ones(idx.size), (np.arange(idx.size), idx)), shape=(idx.size, D * T))
        except ImportError:
            pass
    H = np.zeros((idx.size, D * T))
    H[np.arange(idx.size), idx] = 1.0
    return H
