"""Протокол дропауту: GT-трек -> епізод (спостереження з пропусками + шум).

Сітка експериментів: режим (random/bursty) x відсоток пропусків x шум x seed.
Однаковий seed на (трек, конфіг) гарантує, що всі методи (Dense,
Block Cholesky, KF/RTS) бачать ІДЕНТИЧНІ спостереження.
"""
from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass, field

import numpy as np

from .dropout import add_measurement_noise, bursty_dropout, mask_stats, random_dropout


@dataclass
class DropoutConfig:
    mode: str = "random"                       # "random" | "bursty"
    missing_rate: float = 0.3                  # частка пропущених кадрів
    mean_burst: float = 8.0                    # тільки для bursty
    sigma: tuple = (2.0, 2.0, 3.0, 3.0)        # std шуму [cx, cy, w, h]
    relative_wh: bool = False
    keep_endpoints: bool = True


@dataclass
class Episode:
    gt: np.ndarray            # (T, 4) істина
    y: np.ndarray             # (T, 4) спостереження, NaN де пропуск
    mask: np.ndarray          # (T,) True = спостерігається
    config: DropoutConfig
    source: str = "synthetic"
    track_id: str = ""
    seed: int = 0
    stats: dict = field(default_factory=dict)


def apply_protocol(gt: np.ndarray, cfg: DropoutConfig, seed: int, source: str = "synthetic",
                   track_id: str = "") -> Episode:
    rng = np.random.default_rng(seed)
    T = gt.shape[0]
    if cfg.mode == "random":
        mask = random_dropout(T, cfg.missing_rate, rng, cfg.keep_endpoints)
    elif cfg.mode == "bursty":
        mask = bursty_dropout(T, cfg.missing_rate, cfg.mean_burst, rng, cfg.keep_endpoints)
    else:
        raise ValueError(cfg.mode)
    y = add_measurement_noise(gt, cfg.sigma, rng, cfg.relative_wh)
    y[~mask] = np.nan
    return Episode(gt, y, mask, cfg, source, track_id, seed, mask_stats(mask))


def build_benchmark(tracks, modes=("random", "bursty"), rates=(0.1, 0.3, 0.5),
                    sigmas=((2, 2, 3, 3),), mean_burst=8.0, n_seeds=3, source="synthetic",
                    track_ids=None, relative_wh=False, base_seed=0) -> list[Episode]:
    """Декартова сітка конфігурацій над списком GT-треків (T_i, 4)."""
    eps = []
    track_ids = track_ids or [str(i) for i in range(len(tracks))]
    for (i, gt), mode, p, sg, s in itertools.product(enumerate(tracks), modes, rates, sigmas, range(n_seeds)):
        cfg = DropoutConfig(mode, p, mean_burst, tuple(sg), relative_wh)
        seed = base_seed + 1_000_003 * i + 1009 * s + int(p * 1000) + (0 if mode == "random" else 7)
        eps.append(apply_protocol(np.asarray(gt, float), cfg, seed, source, track_ids[i]))
    return eps


def save_benchmark(episodes: list[Episode], path: str) -> None:
    """Зберігає епізоди змінної довжини в один .npz (конкатенація + offsets)."""
    lens = np.array([e.gt.shape[0] for e in episodes])
    meta = [{"config": asdict(e.config), "source": e.source, "track_id": e.track_id,
             "seed": e.seed, "stats": e.stats} for e in episodes]
    np.savez_compressed(
        path,
        gt=np.concatenate([e.gt for e in episodes]),
        y=np.concatenate([e.y for e in episodes]),
        mask=np.concatenate([e.mask for e in episodes]),
        offsets=np.concatenate([[0], np.cumsum(lens)]),
        meta=np.array(json.dumps(meta)),
    )


def load_benchmark(path: str) -> list[Episode]:
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    off = d["offsets"]
    out = []
    for i, m in enumerate(meta):
        sl = slice(off[i], off[i + 1])
        cfg = m["config"]
        cfg["sigma"] = tuple(cfg["sigma"])
        out.append(Episode(d["gt"][sl], d["y"][sl], d["mask"][sl], DropoutConfig(**cfg),
                           m["source"], m["track_id"], m["seed"], m["stats"]))
    return out
