"""DETRAC single-object tracking: bbox measurements, solved with weighted least squares.
Matrix construction and the solver live in la_utils."""

import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from la_utils import build_system, drop_measurements, solve_casually, solve_cholesky, solve_QR

# ---------------------------------------------------------------------------
DETRAC_XML = r"D:\detrac\archive\DETRAC-Test-Annotations-XML\DETRAC-Test-Annotations-XML\MVI_39031.xml"
DETRAC_IMG_DIR = r"D:\detrac\archive\DETRAC-Images\DETRAC-Images\MVI_39031"
DETRAC_FPS = 25          # UA-DETRAC is recorded at 25 fps
PRIOR_VEL_SD = 50.0      # prior std of velocity (px/s); not measured, so kept loose


def load_target_track(xml_path, target_id):
    """Return {frame_num: (cx, cy, w, h)} in pixels for one target id."""
    root = ET.parse(xml_path).getroot()
    track = {}
    for frame in root.findall('frame'):
        num = int(frame.get('num'))
        for t in frame.iter('target'):
            if t.get('id') == str(target_id):
                b = t.find('box')
                l, tp = float(b.get('left')), float(b.get('top'))
                w, h = float(b.get('width')), float(b.get('height'))
                track[num] = (l + w / 2, tp + h / 2, w, h)
    if not track:
        raise ValueError(f"target {target_id} not found in {xml_path}")
    return track


def solve_track(track, gap, sigma, qc, column, fps=DETRAC_FPS):
    """Solve one channel of the track: column slice(0, 2) for the centre,
    slice(2, 4) for width and height. Frames missing from the XML or in `gap`
    have their measurement rows dropped. Returns X (4 values per frame) and frame_nums."""
    first, last = min(track), max(track)
    frame_nums = list(range(first, last + 1))
    n = len(frame_nums)
    dts = np.full(n - 1, 1.0 / fps)
    meas = np.array([track[f][column] if f in track else (0.0, 0.0) for f in frame_nums],
                    dtype=float)
    dropped = [i for i, f in enumerate(frame_nums) if f not in track or f in gap]
    H, W, z = build_system(meas, dts)
    H, W, z = drop_measurements(H, W, z, n, dropped)
    # X = solve_casually(H, W, z).reshape(-1, 4)
    X = solve_QR(H, W, z).reshape(-1, 4)
    return X, frame_nums


def pick_gap(track, gap_len, seed):
    """Random segment of `gap_len` consecutive frames inside the track.

    The first frame is never removed, since the prior is built from it.
    """
    first, last = min(track), max(track)
    rng = np.random.default_rng(seed)
    start = int(rng.integers(first + 1, last - gap_len + 2))
    return set(range(start, start + gap_len))


def box_iou(a, b):
    """IoU of two boxes given as (cx, cy, w, h)."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def plot_errors(frames, delta, iou_v, unmeasured, target_id):
    """Position error and IoU over time; orange shading marks frames without measurements."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    for ax in (ax1, ax2):
        ax.fill_between(frames, 0, 1, where=unmeasured, transform=ax.get_xaxis_transform(),
                        color="orange", alpha=0.25, label="not measured")
    ax1.plot(frames, delta, color="tab:red", label="position error")
    ax1.set_ylabel("position error (px)")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right")
    ax2.plot(frames, iou_v, color="tab:blue", label="IoU")
    ax2.set_ylabel("IoU")
    ax2.set_ylim(0, 1)
    ax2.set_xlabel("frame")
    ax2.grid(alpha=0.3)
    fig.suptitle(f"target {target_id}: predicted vs true box")
    fig.tight_layout()
    plt.show()


def run_detrac_demo(target_id=4, sigma=5.0, qc=(50.0, 50.0), fps=DETRAC_FPS,
                    gap_len=15, gap_seed=0, size_sigma=5.0, size_qc=(50.0, 50.0),
                    xml_path=DETRAC_XML, img_dir=DETRAC_IMG_DIR, show=True, plot=True):
    """Track one object: solve the Kalman-style least squares, overlay on frames."""
    track = load_target_track(xml_path, target_id)
    gap = pick_gap(track, gap_len, gap_seed) if gap_len > 0 else set()

    # centre model
    Qc_ = np.diag([float(qc[0]), float(qc[1])])
    X, frame_nums = solve_track(track, gap, sigma, Qc_, slice(0, 2), fps)
    pred = X[:, :2]

    # size model: width/height and their rates of change, same gap
    Qs_ = np.diag([float(size_qc[0]), float(size_qc[1])])
    Xs, _ = solve_track(track, gap, size_sigma, Qs_, slice(2, 4), fps)
    size_pred = Xs[:, :2]

    # error over all track frames, split into measured and gap frames
    err_all = {f: np.linalg.norm(pred[i] - np.asarray(track[f][:2]))
               for i, f in enumerate(frame_nums) if f in track}
    err = np.array([e for f, e in err_all.items() if f not in gap])
    print(f"target {target_id}: {len(frame_nums)} frames, "
          f"{len(err)} measured, sigma={sigma}, Qc={tuple(qc)}")
    if gap:
        print(f"gap: frames {min(gap)}-{max(gap)} ({len(gap)} frames, no measurements)")
        gap_err = np.array([err_all[f] for f in gap if f in err_all])
        if gap_err.size:
            print(f"gap centre error (px): mean {gap_err.mean():.2f}, max {gap_err.max():.2f}")
    print(f"measured centre error (px): mean {err.mean():.2f}, max {err.max():.2f}")

    size_err = np.array([np.abs(size_pred[i] - np.asarray(track[f][2:4])).mean()
                         for i, f in enumerate(frame_nums) if f in track])
    print(f"size error (px, mean of |dw|,|dh|): mean {size_err.mean():.2f}, max {size_err.max():.2f}")
    print(f"estimated size change rate (px/s): mean |dw/dt| {np.abs(Xs[:, 2]).mean():.2f}, "
          f"mean |dh/dt| {np.abs(Xs[:, 3]).mean():.2f}")

    if show:
        delay = max(1, int(1000 / fps))
        for i, f in enumerate(frame_nums):
            img = cv2.imread(os.path.join(img_dir, f"img{f:05d}.jpg"))
            if img is None:
                continue
            if f in track:
                cx, cy, w, h = track[f]
                x1, y1 = int(cx - w / 2), int(cy - h / 2)
                cv2.rectangle(img, (x1, y1), (int(x1 + w), int(y1 + h)), (0, 255, 0), 1)
                cv2.circle(img, (int(cx), int(cy)), 4, (0, 255, 0), -1)   # true centre
            px, py = pred[i]
            cv2.circle(img, (int(px), int(py)), 4, (0, 0, 255), -1)       # predicted centre
            sw, sh = size_pred[i]
            cv2.rectangle(img, (int(px - sw / 2), int(py - sh / 2)),
                          (int(px + sw / 2), int(py + sh / 2)), (0, 0, 255), 1)   # predicted box
            label = f"frame {f}  green=true  red=predicted"
            cv2.putText(img, label, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if f in gap:
                cv2.putText(img, "gap", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8)
                cv2.putText(img, "gap", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 3)
            cv2.imshow("DETRAC tracking", img)
            if cv2.waitKey(delay) & 0xFF == ord('q'):
                break
        cv2.destroyAllWindows()
    if plot:
        frames = np.array(frame_nums)
        delta = np.full(len(frames), np.nan)
        iou_v = np.full(len(frames), np.nan)
        for i, f in enumerate(frame_nums):
            if f in track:
                delta[i] = np.linalg.norm(pred[i] - np.asarray(track[f][:2]))
                iou_v[i] = box_iou(track[f], (pred[i, 0], pred[i, 1], size_pred[i, 0], size_pred[i, 1]))
        unmeasured = np.array([(f not in track) or (f in gap) for f in frame_nums])
        plot_errors(frames, delta, iou_v, unmeasured, target_id)

    return X, Xs, track, frame_nums


if __name__ == "__main__":
    run_detrac_demo(gap_len=120, gap_seed=1)
