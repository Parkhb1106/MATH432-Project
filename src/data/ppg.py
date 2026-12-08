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
* Each pulse-to-pulse interval (PPI) takes the ECG rhythm at its ending peak
  minus PULSE_DELAY_S (the R-to-pulse delay the dataset assumed when syncing,
  0.29-0.34 s measured on 006, 013, 038), like an AFDB RR interval takes the
  rhythm at its ending beat.
"""

from __future__ import annotations

import neurokit2 as nk
import numpy as np

from src.data.afdb import AFIB, N, UNKNOWN

SATURATED = 2**21 - 1
WIN_S = 60.0
CORE_S = 30.0
PULSE_DELAY_S = 0.3
TEMPLATE_S = (-0.3, 0.4)  # beat window around each peak for template matching


def process_ppg(green: np.ndarray, fs: float, win_s: float = WIN_S,
                core_s: float = CORE_S) -> tuple[np.ndarray, np.ndarray]:
    """(peaks, clean): sample indices of pulse peaks, sorted and unique, and the
    cleaned signal stitched from the window cores (NaN where no core was used).

    A window containing NaN is skipped, and a window where neurokit2 finds no
    pulse wave at all (e.g. flat at the ADC ceiling) yields no peaks.
    """
    n = len(green)
    core = int(core_s * fs)
    pad = int((win_s - core_s) / 2 * fs)
    peaks, out = [], np.full(n, np.nan)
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
        c1 = min(c0 + core, n)
        out[c0:c1] = clean[c0 - a:c1 - a]
        peaks.append(p[(p >= c0) & (p < c1)])
    p = np.concatenate(peaks).astype(np.int64) if peaks else np.array([], np.int64)
    return p, out


def detect_peaks(green: np.ndarray, fs: float, win_s: float = WIN_S,
                 core_s: float = CORE_S) -> np.ndarray:
    """Sample indices of pulse peaks in one PPG segment (see process_ppg)."""
    return process_ppg(green, fs, win_s, core_s)[0]


def label_ppi(peak_t: np.ndarray, ecg_t: np.ndarray, ecg_af: np.ndarray,
              delay: float = PULSE_DELAY_S) -> np.ndarray:
    """Rhythm code (N / AFIB / UNKNOWN) of each PPI between consecutive peaks.

    ``peak_t`` and ``ecg_t`` (R-peak times) share one clock in seconds;
    ``ecg_af[j]`` is the label (1, 0, -1) of the RR interval ecg_t[j]..ecg_t[j+1].
    """
    tau = peak_t[1:] - delay
    j = np.searchsorted(ecg_t, tau, side="right") - 1
    inside = (j >= 0) & (j < len(ecg_af))
    lab = np.full(len(tau), -1, dtype=np.int8)
    lab[inside] = ecg_af[j[inside]]
    return np.select([lab == 1, lab == 0], [AFIB, N], UNKNOWN).astype(np.int8)


def template_corr(clean: np.ndarray, peaks: np.ndarray, fs: float,
                  window_s: tuple[float, float] = TEMPLATE_S) -> float:
    """Mean Pearson correlation of each beat with the mean beat (template).

    Beats whose window leaves the signal or touches NaN are left out; NaN if
    fewer than 2 beats remain.
    """
    lo, hi = int(window_s[0] * fs), int(window_s[1] * fs)
    beats = [clean[p + lo:p + hi] for p in peaks
             if p + lo >= 0 and p + hi <= len(clean)]
    beats = np.array([b for b in beats if not np.isnan(b).any()])
    if len(beats) < 2:
        return np.nan
    tpl = beats.mean(axis=0)
    return float(np.mean([np.corrcoef(b, tpl)[0, 1] for b in beats]))
