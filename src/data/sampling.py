"""Choose which Zenodo PPG time ranges to read (per-patient cap).

Rules (agreed 2026-12-08):
* PPG segments are tiled into non-overlapping BLOCK_S blocks from each
  segment's start; the incomplete tail of a segment is dropped. Both ``beat``
  and ``coarse`` segments are used.
* A block is classed AF if at least half of its annotated ECG RR intervals
  are AF, else non-AF. This class only decides what is read; the 60-beat
  segments get their own labels later with the AFDB rules.
* Blocks with fewer than MIN_BEATS annotated ECG intervals (ECG gap or
  missing annotation) are not candidates.
* Per patient and class, up to CAP_BLOCKS blocks are drawn at random without
  replacement (3 h AF + 3 h non-AF at most). The cap is on raw time, before
  any quality filter. A patient with fewer blocks of a class gets all of them.
"""

from __future__ import annotations

import numpy as np

from src.data.zenodo import ECG_FS, PPG_FS

BLOCK_S = 600
CAP_BLOCKS = 18
MIN_BEATS = 300  # 30 bpm over 10 min


def candidate_blocks(ecg_start_s: float, qrs: np.ndarray, af: np.ndarray,
                     ppg_start_s, ppg_n, block_s: int = BLOCK_S,
                     min_beats: int = MIN_BEATS) -> list[dict]:
    """All full blocks with their AF share; ``seg``/``a`` locate the block in the PPG file."""
    t = qrs[:-1] / ECG_FS  # each RR interval at its first beat, from ECG start
    width = int(block_s * PPG_FS)
    out = []
    for seg, (st, n) in enumerate(zip(ppg_start_s, ppg_n)):
        off = st - ecg_start_s
        for a in range(0, int(n) - width + 1, width):
            t0 = off + a / PPG_FS
            lo, hi = np.searchsorted(t, [t0, t0 + block_s])
            lab = af[lo:hi][af[lo:hi] >= 0]
            if len(lab) < min_beats:
                continue
            frac = float(lab.mean())
            out.append(dict(seg=seg, a=a, af_frac=frac, block_af=int(frac >= 0.5)))
    return out


def select_blocks(cands: list[dict], rng: np.random.Generator,
                  cap: int = CAP_BLOCKS) -> list[dict]:
    """Up to ``cap`` random blocks per class, returned in file order."""
    chosen = []
    for cls in (0, 1):
        pool = [c for c in cands if c["block_af"] == cls]
        k = min(cap, len(pool))
        chosen += [pool[i] for i in rng.choice(len(pool), size=k, replace=False)]
    return sorted(chosen, key=lambda c: (c["seg"], c["a"]))
