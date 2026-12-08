"""Pulse peak detection on wrist PPG (Zenodo ``PPG_GREEN``).

Rules (agreed 2026-12-08, from the patient 006 check):
* Polarity: ``PPG_GREEN`` is used as stored, not inverted. Its peaks follow
  the ECG R-peak by ~0.29 s, matching the dataset's 0.3 s sync assumption.
* Detection over a whole multi-hour segment fails (006 seg 0: 1,091 peaks for
  9,974 ECG beats; the raw signal has large level jumps and artefacts).
  Detection therefore runs on overlapping windows: each WIN_S window is cleaned and searched with
  neurokit2, and only peaks in its central CORE_S part are kept, so the cores
  tile the segment and the output is one continuous peak sequence.
* Samples at the ADC ceiling (SATURATED) are flagged; segments containing them
  are dropped later, not here.
"""

from __future__ import annotations

import neurokit2 as nk
import numpy as np

SATURATED = 2**21 - 1
WIN_S = 60.0
CORE_S = 30.0


def detect_peaks(green: np.ndarray, fs: float, win_s: float = WIN_S,
                 core_s: float = CORE_S) -> np.ndarray:
    """Sample indices of pulse peaks in one PPG segment, sorted and unique.

    A window containing NaN is skipped, and a window where neurokit2 finds no
    pulse wave at all (e.g. flat at the ADC ceiling) yields no peaks.
    """
    n = len(green)
    core = int(core_s * fs)
    pad = int((win_s - core_s) / 2 * fs)
    peaks = []
    for c0 in range(0, n, core):
        a, b = max(0, c0 - pad), min(n, c0 + core + pad)
        x = green[a:b]
        if np.isnan(x).any():
            continue
        clean = nk.ppg_clean(x, sampling_rate=fs)
        try:
            p = a + nk.ppg_findpeaks(clean, sampling_rate=fs)["PPG_Peaks"]
        except IndexError:  # neurokit2 Elgendi: no wave above threshold
            continue
        peaks.append(p[(p >= c0) & (p < c0 + core)])
    return np.concatenate(peaks).astype(np.int64) if peaks else np.array([], np.int64)
