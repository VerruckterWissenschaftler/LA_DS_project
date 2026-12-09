"""Per-frame errors of Kalman filter vs QR for position, width and height.

One PNG per run (target x dropout mode), same runs as kf_vs_qr.py.
Gap frames (lost by the dropout model) are shaded orange.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import detrac_test as d
import kf_vs_qr as k

PLOT_DIR = os.path.join(k.OUT, "plots")


def run_errors(tid, mode, mi):
    track = d.load_target_track(d.DETRAC_XML, tid)
    seed = 2 * tid + mi
    gap, st = k.make_gap(track, mode, seed)

    X_qr, frames, _ = k.qr_run(track, gap)
    S_kf, _ = k.kf_run(track, gap)
    WH_qr, _, _ = k.qr_run(track, gap, column=slice(2, 4))
    WH_kf, _ = k.kf_run(track, gap, column=slice(2, 4))

    n = len(frames)
    pos_qr = np.full(n, np.nan); pos_kf = np.full(n, np.nan)
    w_qr = np.full(n, np.nan); w_kf = np.full(n, np.nan)
    h_qr = np.full(n, np.nan); h_kf = np.full(n, np.nan)
    for i, f in enumerate(frames):
        if f not in track:
            continue
        cx, cy, w, h = track[f]
        pos_qr[i] = np.hypot(X_qr[i, 0] - cx, X_qr[i, 1] - cy)
        pos_kf[i] = np.hypot(S_kf[i, 0] - cx, S_kf[i, 1] - cy)
        w_qr[i] = abs(WH_qr[i, 0] - w); h_qr[i] = abs(WH_qr[i, 1] - h)
        w_kf[i] = abs(WH_kf[i, 0] - w); h_kf[i] = abs(WH_kf[i, 1] - h)
    gap_mask = np.array([f in gap for f in frames])
    return frames, gap_mask, st, dict(pos_qr=pos_qr, pos_kf=pos_kf, w_qr=w_qr, w_kf=w_kf,
                                      h_qr=h_qr, h_kf=h_kf)


def plot_run(tid, mode, frames, gap_mask, st, e):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 8))
    rows = [("position error (px)", "pos_qr", "pos_kf"),
            ("width error (px)", "w_qr", "w_kf"),
            ("height error (px)", "h_qr", "h_kf")]
    x = np.array(frames)
    for ax, (label, kq, kk) in zip(axes, rows):
        ax.fill_between(x, 0, 1, where=gap_mask, transform=ax.get_xaxis_transform(),
                        color="orange", alpha=0.25, label="lost frames")
        ax.plot(x, e[kq], color="tab:red", lw=1.2, label="QR")
        ax.plot(x, e[kk], color="tab:blue", lw=1.2, label="Kalman")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("frame")
    axes[0].set_title(f"target {tid}, {mode} dropout (missing {st['missing_rate']:.2f}, "
                      f"{st['n_bursts']} bursts)")
    fig.tight_layout()
    os.makedirs(PLOT_DIR, exist_ok=True)
    path = os.path.join(PLOT_DIR, f"err_t{tid}_{mode}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    for tid in k.TARGETS:
        for mi, mode in enumerate(k.MODES):
            frames, gap_mask, st, e = run_errors(tid, mode, mi)
            print("wrote", plot_run(tid, mode, frames, gap_mask, st, e))


if __name__ == "__main__":
    main()
