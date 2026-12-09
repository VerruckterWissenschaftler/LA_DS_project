"""Завантажувач UA-DETRAC (XML-анотації).

Датасет: https://www.kaggle.com/datasets/bratjay/ua-detrac-orig

Формат XML (одна послідовність = один файл, напр. MVI_20011.xml):

    <sequence name="MVI_20011">
      <frame density="7" num="1">
        <target_list>
          <target id="1">
            <box left="592.75" top="378.8" width="160.05" height="162.2"/>
            <attribute orientation="18.488" speed="6.859" trajectory_length="5"
                       truncation_ratio="0.1" vehicle_type="car"/>
          </target>
          ...

Box у DETRAC — top-left (left, top, width, height). Ми переводимо в
центр: cx = left + w/2, cy = top + h/2.
Трек може мати власні «природні» пропуски (кадри без цілі) — їх
повертаємо у native_mask, щоб не плутати з нашим штучним дропаутом.
"""
from __future__ import annotations

import glob
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

KAGGLE_SLUG = "bratjay/ua-detrac-orig"


@dataclass
class Track:
    sequence: str
    track_id: int
    frames: np.ndarray            # (n,) номери кадрів, де ціль присутня
    boxes: np.ndarray             # (n, 4) [cx, cy, w, h]
    vehicle_type: str = ""
    truncation: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def span(self) -> int:
        return int(self.frames[-1] - self.frames[0] + 1)

    def to_dense(self):
        """Щільне представлення на [first_frame, last_frame].

        Returns gt (span, 4) з NaN у природних пропусках, native_mask (span,).
        """
        f0 = self.frames[0]
        gt = np.full((self.span, 4), np.nan)
        mask = np.zeros(self.span, dtype=bool)
        gt[self.frames - f0] = self.boxes
        mask[self.frames - f0] = True
        return gt, mask

    def longest_contiguous(self) -> "Track":
        """Найдовший відрізок без природних пропусків (чисте GT для протоколу)."""
        breaks = np.flatnonzero(np.diff(self.frames) != 1)
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks + 1, [self.frames.size]])
        i = int(np.argmax(ends - starts))
        s, e = starts[i], ends[i]
        return Track(self.sequence, self.track_id, self.frames[s:e], self.boxes[s:e],
                     self.vehicle_type, self.truncation[s:e] if self.truncation.size else self.truncation)


def download(path: str | None = None) -> str:
    """Завантажує датасет через kagglehub (потрібен ~/.kaggle/kaggle.json
    або KAGGLE_USERNAME/KAGGLE_KEY). Повертає локальний шлях."""
    import kagglehub  # noqa: WPS433
    root = kagglehub.dataset_download(KAGGLE_SLUG)
    if path:
        os.makedirs(path, exist_ok=True)
    return root


def find_annotation_files(root: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(root, "**", "*.xml"), recursive=True))
    # пропускаємо службові xml без <sequence>
    return [f for f in files if os.path.basename(f).upper().startswith("MVI")] or files


def parse_sequence(xml_path_or_string: str) -> dict[int, Track]:
    """Парсить один XML DETRAC -> {track_id: Track}."""
    if os.path.exists(xml_path_or_string):
        root = ET.parse(xml_path_or_string).getroot()
    else:
        root = ET.fromstring(xml_path_or_string)
    seq_name = root.get("name", "unknown")

    acc: dict[int, dict] = {}
    for frame in root.iter("frame"):
        fnum = int(frame.get("num"))
        for target in frame.iter("target"):
            tid = int(target.get("id"))
            box = target.find("box")
            attr = target.find("attribute")
            l, t = float(box.get("left")), float(box.get("top"))
            w, h = float(box.get("width")), float(box.get("height"))
            d = acc.setdefault(tid, {"f": [], "b": [], "tr": [], "vt": ""})
            d["f"].append(fnum)
            d["b"].append([l + w / 2, t + h / 2, w, h])
            d["tr"].append(float(attr.get("truncation_ratio", 0)) if attr is not None else 0.0)
            if attr is not None and not d["vt"]:
                d["vt"] = attr.get("vehicle_type", "")

    tracks = {}
    for tid, d in acc.items():
        order = np.argsort(d["f"])
        tracks[tid] = Track(seq_name, tid, np.asarray(d["f"])[order],
                            np.asarray(d["b"], float)[order], d["vt"], np.asarray(d["tr"])[order])
    return tracks


def load_tracks(root: str, min_len: int = 50, max_sequences: int | None = None,
                contiguous: bool = True, max_tracks: int | None = None) -> list[Track]:
    """Завантажує треки з усіх XML у root.

    contiguous=True — беремо найдовший відрізок без природних пропусків,
    щоб GT був повним, а пропуски задавались тільки нашим протоколом.
    """
    out: list[Track] = []
    files = find_annotation_files(root)
    if max_sequences:
        files = files[:max_sequences]
    for f in files:
        for tr in parse_sequence(f).values():
            if contiguous:
                tr = tr.longest_contiguous()
            if tr.frames.size >= min_len:
                out.append(tr)
                if max_tracks and len(out) >= max_tracks:
                    return out
    return out


def dataset_summary(tracks: list[Track]) -> dict:
    lens = np.array([t.frames.size for t in tracks])
    types: dict[str, int] = {}
    for t in tracks:
        types[t.vehicle_type] = types.get(t.vehicle_type, 0) + 1
    return {
        "n_tracks": len(tracks),
        "n_sequences": len({t.sequence for t in tracks}),
        "len_mean": float(lens.mean()) if lens.size else 0,
        "len_median": float(np.median(lens)) if lens.size else 0,
        "len_max": int(lens.max()) if lens.size else 0,
        "vehicle_types": types,
    }
