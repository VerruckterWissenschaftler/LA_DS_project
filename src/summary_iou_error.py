"""Average IoU and pixel error over all kf_vs_qr runs (20 = 10 targets x random/bursty).

Each run gives, per frame, the pixel error of the predicted box centre and the IoU between
the predicted and recorded boxes. Frames are aligned by offset from the first frame of the
track, and the mean and standard deviation over runs are plotted for QR and Kalman.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import detrac_test as d
import kf_vs_qr as k


def run_metrics(tid, mode, mi):
    track = d.load_target_track(d.DETRAC_XML, tid)
    seed = 2 * tid + mi
    gap, _ = k.make_gap(track, mode, seed)
    X_qr, frames, _ = k.qr_run(track, gap)
    S_kf, _ = k.kf_run(track, gap)
    WH_qr, _, _ = k.qr_run(track, gap, column=slice(2, 4))
    WH_kf, _ = k.kf_run(track, gap, column=slice(2, 4))

    out = {}
    for name, P, WH in [("qr", X_qr, WH_qr), ("kf", S_kf, WH_kf)]:
        err = np.full(len(frames), np.nan)
        iou = np.full(len(frames), np.nan)
        for i, f in enumerate(frames):
            if f not in track:
                continue
            cx, cy, w, h = track[f]
            err[i] = np.hypot(P[i, 0] - cx, P[i, 1] - cy)
            iou[i] = d.box_iou(track[f], (P[i, 0], P[i, 1], WH[i, 0], WH[i, 1]))
        out[name] = (err, iou)
    return len(frames), out


def stack_by_offset(curves, max_len):
    """curves: list of 1-D arrays indexed by offset. Returns mean and sd per offset."""
    arr = np.full((len(curves), max_len), np.nan)
    for r, c in enumerate(curves):
        arr[r, :len(c)] = c
    with np.errstate(all="ignore"):
        return np.nanmean(arr, axis=0), np.nanstd(arr, axis=0, ddof=1), np.sum(~np.isnan(arr), axis=0)


def main():
    runs = []
    for tid in k.TARGETS:
        for mi, mode in enumerate(k.MODES):
            n, m = run_metrics(tid, mode, mi)
            runs.append((tid, mode, n, m))
            print(f"target {tid:2d} {mode:6s} done")

    max_len = max(n for _, _, n, _ in runs)
    summary = {}
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    for name, color in [("qr", "tab:red"), ("kf", "tab:blue")]:
        for j, (key, label) in enumerate([("err", "pixel error (px)"), ("iou", "IoU")]):
            curves = [m[name][0 if key == "err" else 1] for _, _, _, m in runs]
            mean, sd, count = stack_by_offset(curves, max_len)
            x = np.arange(max_len)
            ok = count >= 5          # only offsets seen in at least 5 runs
            axes[j].plot(x[ok], mean[ok], color=color, lw=1.4,
                         label=("QR" if name == "qr" else "Kalman"))
            axes[j].fill_between(x[ok], (mean - sd)[ok], (mean + sd)[ok], color=color, alpha=0.15)
            axes[j].set_ylabel(label)
            axes[j].grid(alpha=0.3)
            values = np.concatenate([np.ravel(c[~np.isnan(c)]) for c in curves])
            summary[(name, key)] = (float(np.mean(values)), float(np.median(values)))
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("frame offset from start of track")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Average over 20 runs (mean, band = ±1 SD across runs)")
    fig.tight_layout()
    os.makedirs(os.path.join(k.OUT, "plots"), exist_ok=True)
    path = os.path.join(k.OUT, "plots", "average_iou_pixel_error.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("wrote", path)
    for (name, key), (mean, med) in summary.items():
        print(f"{name:3s} {key:3s} mean {mean:.3f} median {med:.3f}")


if __name__ == "__main__":
    main()
