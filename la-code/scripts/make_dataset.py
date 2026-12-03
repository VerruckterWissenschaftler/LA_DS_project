#!/usr/bin/env python
"""Генерація benchmark-датасету (пункт 1) + HTML-дашборд.

Приклади:
    # синтетика
    python scripts/make_dataset.py synthetic --n-tracks 20 --T 200 --out data/synthetic.npz

    # UA-DETRAC (локальна тека з XML або --download через kagglehub)
    python scripts/make_dataset.py detrac --root /path/to/DETRAC-Train-Annotations-XML \
        --min-len 100 --max-tracks 50 --out data/detrac.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bboxrecon import SyntheticConfig, build_benchmark, generate_tracks, save_benchmark  # noqa: E402
from bboxrecon import detrac  # noqa: E402
from bboxrecon.dashboard import build_html_dashboard, summary_table  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", choices=["synthetic", "detrac"])
    p.add_argument("--out", required=True, help="шлях .npz")
    p.add_argument("--rates", type=float, nargs="+", default=[0.1, 0.3, 0.5], help="частки пропусків")
    p.add_argument("--modes", nargs="+", default=["random", "bursty"], choices=["random", "bursty"])
    p.add_argument("--mean-burst", type=float, default=8.0)
    p.add_argument("--sigma", type=float, nargs=4, default=[2.0, 2.0, 3.0, 3.0],
                   metavar=("SX", "SY", "SW", "SH"), help="std шуму [cx cy w h]")
    p.add_argument("--relative-wh", action="store_true", help="sigma як частка від w/h")
    p.add_argument("--n-seeds", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-dashboard", action="store_true")
    # synthetic
    p.add_argument("--n-tracks", type=int, default=20)
    p.add_argument("--T", type=int, default=200)
    # detrac
    p.add_argument("--root", help="тека з XML-анотаціями UA-DETRAC")
    p.add_argument("--download", action="store_true", help="завантажити через kagglehub")
    p.add_argument("--min-len", type=int, default=100)
    p.add_argument("--max-tracks", type=int, default=50)
    p.add_argument("--max-sequences", type=int, default=None)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.source == "synthetic":
        tracks = generate_tracks(SyntheticConfig(T=a.T, seed=a.seed), a.n_tracks)
        ids = [f"syn{i:03d}" for i in range(len(tracks))]
    else:
        root = detrac.download() if a.download else a.root
        if not root:
            sys.exit("Вкажіть --root або --download")
        trs = detrac.load_tracks(root, min_len=a.min_len, max_tracks=a.max_tracks,
                                 max_sequences=a.max_sequences)
        print("DETRAC:", json.dumps(detrac.dataset_summary(trs), ensure_ascii=False))
        tracks = [t.boxes for t in trs]
        ids = [f"{t.sequence}:{t.track_id}" for t in trs]

    eps = build_benchmark(tracks, modes=a.modes, rates=a.rates, sigmas=[tuple(a.sigma)],
                          mean_burst=a.mean_burst, n_seeds=a.n_seeds, source=a.source,
                          track_ids=ids, relative_wh=a.relative_wh, base_seed=a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    save_benchmark(eps, a.out)
    print(f"Збережено {len(eps)} епізодів -> {a.out}")
    for r in summary_table(eps):
        print(f"  {r['mode']:>6} p={r['target_rate']:.2f}: факт={r['realized_rate']:.3f} "
              f"сер.серія={r['mean_burst']:.2f} макс={r['max_burst']}")
    if not a.no_dashboard:
        html = os.path.splitext(a.out)[0] + "_dashboard.html"
        build_html_dashboard(eps, html)
        print("Дашборд:", html)


if __name__ == "__main__":
    main()
