"""Read the Zenodo 23921320 wrist-PPG / ECG files (MATLAB v7.3 = HDF5).

File layout: docs/zenodo_format.md. Only what the pipeline needs is read; the
raw 500 Hz ECG signal (~2.6 GB per subject in memory) is not loaded.

A source is a local path or a Zenodo URL (``zenodo_url(name)``). URLs are read
remotely with HTTP Range requests through fsspec, so only the bytes of the
variables (and, for PPG, the time ranges) actually read are transferred. The
files are gzip-chunked (~8k samples per chunk), so a PPG time range costs
roughly its own size. Decided 2026-12-08: all 35 PPG patients, read remotely
with a per-patient cap on PPG hours, instead of downloading whole files.

Times are in seconds on the ECG clock: ``(startday - 1) * 86400 + starttime``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import fsspec
import h5py
import numpy as np

ECG_FS = 500.0
PPG_FS = 100.0
PPG_ACC_FS = 50.0
RECORD = "23921320"
BLOCK_SIZE = 1 << 20  # bytes per HTTP range request


@dataclass
class ZenodoECG:
    subject: str
    start_s: float        # ECG recording start, ECG clock
    qrs: np.ndarray       # (n_beats,) 0-based sample index at ECG_FS
    rr: np.ndarray        # (n_beats - 1,) seconds
    af: np.ndarray        # (n_beats - 1,) int8 per RR interval: 1 AF, 0 non-AF,
                          # -1 unannotated (NaN in the file, as AFDB UNKNOWN)


@dataclass
class PPGInfo:
    index: int            # cell index in the PPG file
    start_s: float        # segment start, ECG clock
    sync: str             # "beat" or "coarse"
    n: int                # PPG_GREEN samples at PPG_FS


@dataclass
class PPGSegment:
    start_s: float        # start of the samples below, ECG clock
    sync: str             # "beat" or "coarse"
    green: np.ndarray     # (n,) PPG_GREEN at PPG_FS
    acc: np.ndarray       # (m, 3) wrist accelerometer X/Y/Z at PPG_ACC_FS, g


def zenodo_url(name: str, record: str = RECORD) -> str:
    return f"https://zenodo.org/records/{record}/files/{name}?download=1"


def clock_seconds(day: str, time: str) -> float:
    """``("02", "08:14:50.610")`` -> seconds since day 01 00:00:00."""
    h, m, s = time.split(":")
    return (int(day) - 1) * 86400 + int(h) * 3600 + int(m) * 60 + float(s)


@contextmanager
def open_h5(src):
    """h5py.File for a local path or an http(s) URL."""
    if str(src).startswith("http"):
        with fsspec.open(str(src), "rb", block_size=BLOCK_SIZE, cache_type="blockcache") as fo, \
                h5py.File(fo, "r") as f:
            yield f
    else:
        with h5py.File(src, "r") as f:
            yield f


def _subject(src) -> str:
    return str(src).split("?")[0].rsplit("/", 1)[-1].split("_")[0]


def _char(obj) -> str:
    return "".join(map(chr, np.asarray(obj[()]).ravel()))


def _cells(f: h5py.File, name: str) -> list:
    return [f[ref] for ref in f[name][()].ravel()]


def load_ecg(src) -> ZenodoECG:
    with open_h5(src) as f:
        qrs = f["QRSindex"][()].ravel()
        rr = f["rr"][()].ravel()
        af = f["AF_annotation"][()].ravel()
        start = clock_seconds(_char(f["recording_startday"]), _char(f["recording_starttime"]))
    if np.isnan(qrs).any():
        raise ValueError(f"{src}: NaN in QRSindex")
    return ZenodoECG(subject=_subject(src), start_s=start,
                     qrs=qrs.astype(np.int64) - 1,  # MATLAB 1-based -> 0-based
                     rr=rr, af=np.where(np.isnan(af), -1, af).astype(np.int8))


def ppg_info(f: h5py.File) -> list[PPGInfo]:
    """Segment start, sync method and length, without reading the signals."""
    days = [_char(c) for c in _cells(f, "recording_startday")]
    times = [_char(c) for c in _cells(f, "recording_starttime")]
    syncs = [_char(c) for c in _cells(f, "sync_method")]
    ns = [c.size for c in _cells(f, "PPG_GREEN")]
    return [PPGInfo(index=i, start_s=clock_seconds(d, t), sync=s, n=n)
            for i, (d, t, s, n) in enumerate(zip(days, times, syncs, ns))]


def read_ppg(f: h5py.File, info: PPGInfo, a: int = 0, b: int | None = None) -> PPGSegment:
    """PPG samples [a, b) of one segment, with the matching accelerometer part."""
    b = info.n if b is None else b
    i = info.index
    ka, kb = int(a * PPG_ACC_FS / PPG_FS), int(b * PPG_ACC_FS / PPG_FS)
    green = _cells(f, "PPG_GREEN")[i][0, a:b]
    acc = np.column_stack([_cells(f, f"Accelerometer_{x}")[i][0, ka:kb] for x in "XYZ"])
    return PPGSegment(start_s=info.start_s + a / PPG_FS, sync=info.sync, green=green, acc=acc)


def load_ppg(src) -> list[PPGSegment]:
    """All PPG segments of a file, in full."""
    with open_h5(src) as f:
        return [read_ppg(f, info) for info in ppg_info(f)]
