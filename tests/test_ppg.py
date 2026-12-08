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


def test_label_ppi_uses_ending_peak_minus_delay():
    from src.data.afdb import AFIB, N, UNKNOWN
    from src.data.ppg import label_ppi
    ecg_t = np.array([0.0, 1.0, 2.0, 3.0])          # RR intervals [0,1) [1,2) [2,3)
    ecg_af = np.array([0, 1, -1], dtype=np.int8)
    peaks = np.array([0.3, 1.2, 2.25, 3.3, 4.0])     # PPIs end at 1.2, 2.25, 3.3, 4.0
    # ending peak - 0.3 s -> 0.9 (N), 1.95 (AF), 3.0 (outside), 3.7 (outside)
    assert label_ppi(peaks, ecg_t, ecg_af).tolist() == [N, AFIB, UNKNOWN, UNKNOWN]
    assert label_ppi(np.array([1.0, 2.6]), ecg_t, ecg_af).tolist() == [UNKNOWN]  # 2.3 -> -1


def test_template_corr_clean_vs_noise():
    from src.data.ppg import process_ppg, template_corr
    beats = np.arange(1.0, 120.0, 0.8)
    x = synthetic_ppg(beats, int(121 * FS))
    p, clean = process_ppg(x, FS)
    assert template_corr(clean, p, FS) > 0.95
    noise = np.random.default_rng(0).normal(size=len(x))
    assert template_corr(noise, p, FS) < 0.5
    assert np.isnan(template_corr(clean, p[:1], FS))
