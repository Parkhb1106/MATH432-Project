"""Build the Ref dataset: ECG RR segments matched to the quality_ok PPG segments.

Usage:
    python scripts/build_zenodo_ecg.py

For every quality_ok segment of data/processed/T_zenodo.npz, the 60 ECG RR
intervals (data/processed/zenodo_ecg/) starting at the first R-peak at or
after the PPG segment's start minus PULSE_DELAY_S form one Ref segment. Same
patient, same moment, measured by ECG instead of the wrist (agreed
2026-12-09; an earlier version used every 10-min block, motion included, so
it was not comparable with the filtered PPG). AFDB rules apply
(src.data.segment): an RR outside RR_MIN..RR_MAX or unannotated drops the
segment. The ECG R-peaks come from the dataset and are used as given.

Writes data/processed/T_zenodo_ecg.npz: keys of src.data.segment plus
ppg_index (row of the matched segment in T_zenodo.npz).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.afdb import AFIB, N, RR_MAX, RR_MIN, UNKNOWN, RecordRR  # noqa: E402
from src.data.ppg import PULSE_DELAY_S  # noqa: E402
from src.data.segment import SEGMENT_BEATS, save_segments, segment_record  # noqa: E402
from src.data.zenodo import ECG_FS  # noqa: E402

ECG_CACHE = Path("data/processed/zenodo_ecg")
PPG = Path("data/processed/T_zenodo.npz")
OUT = Path("data/processed/T_zenodo_ecg.npz")


def main() -> None:
    ppg = np.load(PPG)
    ok = np.where(ppg["quality_ok"])[0]
    parts, cache = [], {}
    for i in ok:
        s = str(ppg["record"][i])
        if s not in cache:
            cache[s] = np.load(ECG_CACHE / f"{s}.npz")
        z = cache[s]
        t0 = ppg["start_s"][i] - z["start_s"] - PULSE_DELAY_S
        lo = np.searchsorted(z["qrs"] / ECG_FS, t0)
        beats = z["qrs"][lo:lo + SEGMENT_BEATS + 1]
        if len(beats) < SEGMENT_BEATS + 1:
            continue
        rr = np.diff(beats) / ECG_FS
        af = z["af"][lo:lo + SEGMENT_BEATS]
        rec = RecordRR(record=s, fs=ECG_FS, beat_source="ecg", has_signal=False,
                       beats=beats, rr=rr,
                       rhythm=np.select([af == 1, af == 0], [AFIB, N], UNKNOWN).astype(np.int8),
                       valid=(rr >= RR_MIN) & (rr <= RR_MAX))
        seg = segment_record(rec)
        seg["ppg_index"] = np.full(len(seg["rr"]), i)
        parts.append(seg)
    seg = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    save_segments(seg, OUT)
    agree = (seg["label_50"] == ppg["label_50"][seg["ppg_index"]]).mean()
    print(f"{OUT}: {len(seg['rr'])} of {len(ok)} quality_ok PPG segments matched, "
          f"AF {seg['label_50'].mean():.1%}, label_50 agrees with PPG segment {agree:.1%}")


if __name__ == "__main__":
    main()
