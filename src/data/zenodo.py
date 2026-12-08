"""Read the Zenodo 23921320 wrist-PPG / ECG files (MATLAB v7.3 = HDF5).

File layout: docs/zenodo_format.md. Only what the pipeline needs is read; the
raw 500 Hz ECG signal (~2.6 GB per subject in memory) is not loaded.

Times are in seconds on the ECG clock: ``(startday - 1) * 86400 + starttime``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

ECG_FS = 500.0
PPG_FS = 100.0
PPG_ACC_FS = 50.0


@dataclass
class ZenodoECG:
    subject: str
    start_s: float        # ECG recording start, ECG clock
    qrs: np.ndarray       # (n_beats,) 0-based sample index at ECG_FS
    rr: np.ndarray        # (n_beats - 1,) seconds
    af: np.ndarray        # (n_beats - 1,) int8, 1 = AF, per RR interval


@dataclass
class PPGSegment:
    start_s: float        # segment start, ECG clock
    sync: str             # "beat" or "coarse"
    green: np.ndarray     # (n,) PPG_GREEN at PPG_FS
    acc: np.ndarray       # (m, 3) wrist accelerometer X/Y/Z at PPG_ACC_FS, g


def clock_seconds(day: str, time: str) -> float:
    """``("02", "08:14:50.610")`` -> seconds since day 01 00:00:00."""
    h, m, s = time.split(":")
    return (int(day) - 1) * 86400 + int(h) * 3600 + int(m) * 60 + float(s)


def _char(obj) -> str:
    return "".join(map(chr, np.asarray(obj[()]).ravel()))


def _cells(f: h5py.File, name: str) -> list:
    return [f[ref] for ref in f[name][()].ravel()]


def load_ecg(path: Path) -> ZenodoECG:
    with h5py.File(path, "r") as f:
        qrs = f["QRSindex"][()].ravel()
        rr = f["rr"][()].ravel()
        af = f["AF_annotation"][()].ravel()
        start = clock_seconds(_char(f["recording_startday"]), _char(f["recording_starttime"]))
    return ZenodoECG(subject=Path(path).name.split("_")[0], start_s=start,
                     qrs=qrs.astype(np.int64) - 1,  # MATLAB 1-based -> 0-based
                     rr=rr, af=af.astype(np.int8))


def load_ppg(path: Path) -> list[PPGSegment]:
    with h5py.File(path, "r") as f:
        days = [_char(c) for c in _cells(f, "recording_startday")]
        times = [_char(c) for c in _cells(f, "recording_starttime")]
        syncs = [_char(c) for c in _cells(f, "sync_method")]
        green = [c[()].ravel() for c in _cells(f, "PPG_GREEN")]
        acc = [np.column_stack([c[()].ravel() for c in cs])
               for cs in zip(*(_cells(f, f"Accelerometer_{a}") for a in "XYZ"))]
    return [PPGSegment(start_s=clock_seconds(d, t), sync=s, green=g, acc=a)
            for d, t, s, g, a in zip(days, times, syncs, green, acc)]
