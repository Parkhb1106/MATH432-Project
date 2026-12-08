import numpy as np

from src.data.ppg import detect_peaks

FS = 100.0


def synthetic_ppg(beat_times, n):
    t = np.arange(n) / FS
    x = np.zeros(n)
    for b in beat_times:
        x += np.exp(-0.5 * ((t - b) / 0.08) ** 2)
    return x * 1e4


def _matched(true_t, peaks):
    found = peaks / FS
    return np.mean([np.min(np.abs(found - b)) < 0.05 for b in true_t])


def test_recovers_irregular_beats_across_windows():
    rng = np.random.default_rng(0)
    beats = np.cumsum(rng.uniform(0.5, 1.2, 300)) + 1.0
    n = int((beats[-1] + 2) * FS)
    x = synthetic_ppg(beats, n)
    p = detect_peaks(x, FS)
    assert _matched(beats[1:-1], p) > 0.95
    assert np.all(np.diff(p) > 0)                      # sorted, no duplicates
    assert len(p) <= len(beats)


def test_nan_window_is_skipped():
    beats = np.arange(1.0, 200.0, 0.8)
    x = synthetic_ppg(beats, int(201 * FS))
    x[int(100 * FS)] = np.nan
    p = detect_peaks(x, FS) / FS
    assert not np.any((p > 75) & (p < 120))            # cores touching the NaN
    assert np.any(p < 60) and np.any(p > 150)


def test_flat_window_yields_no_peaks():
    beats = np.arange(1.0, 120.0, 0.8)
    x = synthetic_ppg(beats, int(121 * FS))
    x[int(30 * FS):int(100 * FS)] = 2**21 - 1         # saturated stretch
    p = detect_peaks(x, FS) / FS
    assert not np.any((p > 31) & (p < 99))             # nothing inside the flat part
    assert len(detect_peaks(np.full(int(121 * FS), 2.0**21 - 1), FS)) == 0
