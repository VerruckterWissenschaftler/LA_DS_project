"""Kalman filter vs QR least squares on DETRAC tracks with lost frames.

Lost frames come from la-code's dropout models (bboxrecon/dropout.py):
  random  - i.i.d. Bernoulli dropouts with missing rate P_MISS
  bursty  - Gilbert-Elliott bursts with the same rate and mean burst MEAN_BURST
Both modes keep the first and last frame of each track (keep_endpoints=True).
Each run: same sigma and Qc for both methods, per-run error and runtime to CSV,
and an mp4 with the growing paths in pixel space
(recorded = green, Kalman = blue, QR = red, red 'gap' label on lost frames).
"""

import csv
import importlib.util
import os
import time

import cv2
import numpy as np

import detrac_test as d
import la_utils as lu
from kalman_filter import KalmanFilter

# la-code dropout models, loaded by path so the bboxrecon package __init__ is not run
_DROPOUT_PATH = r"C:\Users\User\OneDrive\Desktop\LA\project\la-code\bboxrecon\dropout.py"
_spec = importlib.util.spec_from_file_location("dropout", _DROPOUT_PATH)
dropout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dropout)

SIGMA = 5.0                       # measurement std (px), same for both methods
QC = np.diag([50.0, 50.0])        # process noise, same for both methods
P_MISS = 0.3                      # missing rate
MEAN_BURST = 8.0                  # mean burst length (bursty mode)
MODES = ["random", "bursty"]
TARGETS = [4, 11, 7, 9, 10, 17, 16, 1, 2, 8]
MIN_FRAMES = 300
OUT = r"C:\Users\User\OneDrive\Desktop\LA\project\outputs\kf_vs_qr"

BGR_RECORDED = (0, 255, 0)
BGR_KF = (255, 0, 0)
BGR_QR = (0, 0, 255)


def make_gap(track, mode, seed):
    """Lost-frame set for one track, from la-code dropout. Returns (gap set, mask stats)."""
    first, last = min(track), max(track)
    T = last - first + 1
    rng = np.random.default_rng(seed)
    if mode == "random":
        mask = dropout.random_dropout(T, P_MISS, rng, keep_endpoints=True)
    else:
        mask = dropout.bursty_dropout(T, P_MISS, MEAN_BURST, rng, keep_endpoints=True)
    gap = {first + int(i) for i in np.flatnonzero(~mask)}
    return gap, dropout.mask_stats(mask)


def build_W(dts, sigma, qc, n):
    """Noise covariance for the full (un-dropped) system, using this run's sigma and qc."""
    from scipy.linalg import block_diag
    P0_ = np.diag([sigma**2, sigma**2, d.PRIOR_VEL_SD**2, d.PRIOR_VEL_SD**2])
    blocks = [P0_] + [lu.construct_Q(dt, qc) for dt in dts] + [sigma**2 * lu.I4] * n
    return block_diag(*blocks)


def qr_run(track, gap, column=slice(0, 2)):
    first, last = min(track), max(track)
    frames = list(range(first, last + 1))
    n = len(frames)
    dts = np.full(n - 1, 1.0 / d.DETRAC_FPS)
    meas = np.array([track[f][column] if f in track else (0.0, 0.0) for f in frames], dtype=float)
    y = np.column_stack([meas, np.zeros((n, 2))])
    H = lu.construct_H(dts)
    z = lu.construct_z(y[0], y)
    W = build_W(dts, SIGMA, QC, n)
    dropped = [i for i, f in enumerate(frames) if f not in track or f in gap]
    H, W, z = lu.drop_measurements(H, W, z, n, dropped)
    t0 = time.perf_counter()
    X = lu.solve_QR(H, W, z).reshape(-1, 4)
    return X, frames, time.perf_counter() - t0


def kf_run(track, gap, column=slice(0, 2)):
    first, last = min(track), max(track)
    frames = list(range(first, last + 1))
    meas = [track[f][column] if (f in track and f not in gap) else None for f in frames]
    dts = np.full(len(frames) - 1, 1.0 / d.DETRAC_FPS)
    kf = KalmanFilter(meas[0], sigma=SIGMA, qc=QC, prior_vel_sd=d.PRIOR_VEL_SD)
    t0 = time.perf_counter()
    S, _ = kf.run(meas, dts)
    return S, time.perf_counter() - t0


def errors(est_rows, frames, track):
    """est_rows[k] is the estimate for frames[k]; compare its centre with the recorded centre."""
    return np.array([np.linalg.norm(est_rows[k, :2] - np.asarray(track[f][:2]))
                     for k, f in enumerate(frames)])


def safe_mean(a):
    return float(a.mean()) if a.size else float("nan")


def safe_max(a):
    return float(a.max()) if a.size else float("nan")


def render(path, frames, track, gap, qr_xy, kf_xy, img_dir):
    first_img = cv2.imread(os.path.join(img_dir, f"img{frames[0]:05d}.jpg"))
    h, w = first_img.shape[:2]
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), d.DETRAC_FPS, (w, h))
    rec, kf_t, qr_t = [], [], []
    for i, f in enumerate(frames):
        img = cv2.imread(os.path.join(img_dir, f"img{f:05d}.jpg"))
        if img is None:
            continue
        if f in track and f not in gap:
            rec.append(track[f][:2])
        kf_t.append(kf_xy[i])
        qr_t.append(qr_xy[i])
        for pts, col in [(rec, BGR_RECORDED), (kf_t, BGR_KF), (qr_t, BGR_QR)]:
            if len(pts) > 1:
                cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], False, col, 2)
        markers = [([kf_xy[i]], BGR_KF), ([qr_xy[i]], BGR_QR)]
        if f in track and f not in gap:
            markers.append(([track[f][:2]], BGR_RECORDED))
        for pts, col in markers:
            for p in pts:
                cv2.circle(img, (int(p[0]), int(p[1])), 5, col, -1)
        label = f"frame {f}  green=recorded  blue=Kalman  red=QR"
        cv2.putText(img, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if f in gap:
            cv2.putText(img, "gap", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8)
            cv2.putText(img, "gap", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 3)
        vw.write(img)
    vw.release()


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for tid in TARGETS:
        track = d.load_target_track(d.DETRAC_XML, tid)
        span = max(track) - min(track) + 1
        if span < MIN_FRAMES:
            raise ValueError(f"target {tid} spans only {span} frames")
        for mi, mode in enumerate(MODES):
            seed = 2 * tid + mi
            gap, st = make_gap(track, mode, seed)
            X_qr, frames, t_qr = qr_run(track, gap)
            S_kf, t_kf = kf_run(track, gap)

            gap_frames = [f for f in frames if f in gap and f in track]
            meas_frames = [f for f in frames if f in track and f not in gap]
            idx_g = [frames.index(f) for f in gap_frames]
            idx_m = [frames.index(f) for f in meas_frames]
            e_qr_g = errors(X_qr[idx_g], gap_frames, track)
            e_kf_g = errors(S_kf[idx_g], gap_frames, track)
            e_qr_m = errors(X_qr[idx_m], meas_frames, track)
            e_kf_m = errors(S_kf[idx_m], meas_frames, track)

            row = {
                "target": tid, "mode": mode, "seed": seed, "frames": len(frames),
                "missing_rate": round(st["missing_rate"], 3), "n_bursts": st["n_bursts"],
                "mean_burst": round(st["mean_burst"], 2), "max_burst": st["max_burst"],
                "n_gap_frames": len(gap_frames),
                "qr_gap_mean": safe_mean(e_qr_g), "qr_gap_max": safe_max(e_qr_g),
                "kf_gap_mean": safe_mean(e_kf_g), "kf_gap_max": safe_max(e_kf_g),
                "qr_meas_mean": safe_mean(e_qr_m), "kf_meas_mean": safe_mean(e_kf_m),
                "qr_time_ms": 1e3 * t_qr, "kf_time_ms": 1e3 * t_kf,
            }
            rows.append(row)
            print(f"target {tid:2d} {mode:6s}  missing {row['missing_rate']:.3f}  "
                  f"bursts {row['n_bursts']:3d}  gap frames {row['n_gap_frames']:3d}  "
                  f"gap mean QR {row['qr_gap_mean']:.2f} KF {row['kf_gap_mean']:.2f}  "
                  f"meas mean QR {row['qr_meas_mean']:.2f} KF {row['kf_meas_mean']:.2f}")

            path = os.path.join(OUT, f"kf_vs_qr_t{tid}_{mode}.mp4")
            render(path, frames, track, gap, X_qr[:, :2], S_kf[:, :2], d.DETRAC_IMG_DIR)
            print(f"   wrote {path}")

    csv_path = os.path.join(OUT, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
