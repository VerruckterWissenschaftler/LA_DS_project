import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bboxrecon import (DropoutConfig, SyntheticConfig, apply_protocol, build_benchmark,  # noqa: E402
                       burst_lengths, bursty_dropout, detrac, generate_track, generate_tracks,
                       load_benchmark, mask_stats, observed_indices, random_dropout, save_benchmark,
                       selection_matrix, stack, unstack)
from bboxrecon.dashboard import build_html_dashboard, summary_table  # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.mark.parametrize("p", [0.1, 0.3, 0.5])
def test_random_rate(p):
    m = random_dropout(200_000, p, np.random.default_rng(0), keep_endpoints=False)
    assert abs((1 - m.mean()) - p) < 0.005


@pytest.mark.parametrize("p,L", [(0.1, 4), (0.3, 8), (0.5, 15)])
def test_bursty_rate_and_burst(p, L):
    m = bursty_dropout(400_000, p, L, np.random.default_rng(1), keep_endpoints=False)
    s = mask_stats(m)
    assert abs(s["missing_rate"] - p) < 0.015
    assert abs(s["mean_burst"] - L) / L < 0.05


def test_bursty_longer_than_random():
    rng = np.random.default_rng(2)
    r = mask_stats(random_dropout(50_000, .3, rng))["mean_burst"]
    b = mask_stats(bursty_dropout(50_000, .3, 8, rng))["mean_burst"]
    assert b > 3 * r


def test_endpoints_kept():
    m = bursty_dropout(100, .9 - 1e-9, 50, np.random.default_rng(3))
    assert m[0] and m[-1]


def test_burst_lengths():
    m = np.array([1, 0, 0, 1, 0, 1, 1, 0, 0, 0], bool)
    assert burst_lengths(m).tolist() == [2, 1, 3]


def test_synthetic_shapes_and_positive_size():
    gt, vel = generate_track(SyntheticConfig(T=300, seed=4))
    assert gt.shape == (300, 4) and vel.shape == (300, 4)
    assert (gt[:, 2:] > 0).all()


def test_noise_std():
    gt = np.tile([100., 100., 50., 50.], (100_000, 1))
    ep = apply_protocol(gt, DropoutConfig("random", 0.0, sigma=(1, 2, 3, 4)), seed=5)
    assert np.allclose((ep.y - gt).std(0), [1, 2, 3, 4], rtol=0.02)


def test_protocol_nan_and_reproducible():
    gt = generate_track(SyntheticConfig(T=100, seed=6))[0]
    cfg = DropoutConfig("bursty", 0.4, 6)
    a, b = apply_protocol(gt, cfg, 7), apply_protocol(gt, cfg, 7)
    assert np.array_equal(a.mask, b.mask)
    assert np.isnan(a.y[~a.mask]).all() and not np.isnan(a.y[a.mask]).any()


def test_stack_and_selection():
    Z = np.arange(20.).reshape(5, 4)
    x = stack(Z)
    assert np.array_equal(unstack(x), Z) and x[4 * 2 + 3] == Z[2, 3]
    mask = np.array([1, 0, 1, 1, 0], bool)
    H = selection_matrix(mask, sparse=False)
    assert H.shape == (12, 20)
    assert np.array_equal(H @ x, Z[mask].reshape(-1))
    assert np.array_equal(observed_indices(mask)[:4], [0, 1, 2, 3])


def test_save_load_roundtrip(tmp_path):
    eps = build_benchmark(generate_tracks(SyntheticConfig(T=50), 3), n_seeds=2)
    path = tmp_path / "b.npz"
    save_benchmark(eps, str(path))
    back = load_benchmark(str(path))
    assert len(back) == len(eps)
    for e, f in zip(eps, back):
        assert np.array_equal(e.mask, f.mask) and np.allclose(e.gt, f.gt)
        assert np.array_equal(np.isnan(e.y), np.isnan(f.y)) and e.config == f.config


def test_detrac_parser():
    tracks = detrac.parse_sequence(os.path.join(FIX, "MVI_00001.xml"))
    assert set(tracks) == {1, 2}
    t1 = tracks[1]
    assert t1.frames.tolist() == [1, 2, 3, 5, 6] and t1.vehicle_type == "car"
    assert np.allclose(t1.boxes[0], [120, 215, 40, 30])          # центр = left + w/2
    gt, nm = t1.to_dense()
    assert gt.shape == (6, 4) and nm.tolist() == [1, 1, 1, 0, 1, 1]
    assert t1.longest_contiguous().frames.tolist() == [1, 2, 3]
    assert len(detrac.load_tracks(FIX, min_len=3)) == 1


def test_dashboard(tmp_path):
    eps = build_benchmark(generate_tracks(SyntheticConfig(T=60), 2), n_seeds=1)
    out = build_html_dashboard(eps, str(tmp_path / "d.html"))
    html = open(out, encoding="utf-8").read()
    assert html.startswith("<!DOCTYPE html>") and "NaN" not in html
    assert len(summary_table(eps)) == 6
