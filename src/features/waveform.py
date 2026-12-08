"""Persistent homology of the PPG waveform itself (not of the beat intervals).

Settings (agreed 2026-12-09):
* Input: the cleaned PPG (src.data.ppg.process_ppg) over one 60-PPI segment.
* Downsampled to TARGET_FS by taking every k-th sample; the cleaned signal is
  band-limited to 8 Hz by neurokit2's PPG filter, so 25 Hz keeps the shape.
* Robust scaling (x - median) / IQR: wrist contact changes the amplitude, and
  a few artefact spikes would otherwise set the scale of the whole cloud.
* Delay embedding d = 3, fixed tau = TAU_S (about a quarter of a typical pulse
  period, so one beat traces one open loop). Fixed rather than adapted to the
  heart rate, so the embedding carries the wave shape, not the rate.
* Vietoris-Rips H0/H1 by ripser on N_LANDMARKS greedy (max-min) landmark
  points of the cloud (ripser ``n_perm``), for speed.
A regular rhythm repeats one loop, giving one dominant H1 point; AF varies
the beat shape and timing, giving many medium loops.

Summaries reuse src.features.topology.diagram_summary with ``wav_`` in place
of ``top_``.
"""

from __future__ import annotations

import numpy as np
from ripser import ripser

from src.features.topology import delay_embed, diagram_summary

TARGET_FS = 25.0
TAU_S = 0.2
DIM = 3
N_LANDMARKS = 300


def robust_scale(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    s = q3 - q1 if q3 > q1 else x.std()
    return (x - med) / s if s > 0 else x - med


def waveform_cloud(clean: np.ndarray, fs: float) -> np.ndarray:
    x = robust_scale(clean[::int(round(fs / TARGET_FS))])
    return delay_embed(x, DIM, int(round(TAU_S * TARGET_FS)))


def waveform_diagrams(clean: np.ndarray, fs: float) -> list[np.ndarray]:
    """[H0, H1] finite pairs of one segment's waveform cloud."""
    X = waveform_cloud(clean, fs)
    dgms = ripser(X, maxdim=1, n_perm=min(N_LANDMARKS, len(X)))["dgms"]
    return [dg[np.isfinite(dg[:, 1])] for dg in dgms]


def waveform_summary(dgms: list[np.ndarray]) -> dict[str, float]:
    return {k.replace("top_", "wav_"): v for k, v in diagram_summary(dgms).items()}
