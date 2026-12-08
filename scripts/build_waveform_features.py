"""PPG waveform PH features for every Zenodo segment.

Usage:
    python scripts/build_waveform_features.py

For each block of data/processed/zenodo_blocks/, the cleaned PPG (the same
src.data.ppg.process_ppg used to find the peaks) is cut at the segments'
start_samp..end_samp from data/processed/T_zenodo.npz, and
src.features.waveform turns each piece into H0/H1 diagrams and wav_* summaries.

Writes (rows in T_zenodo.npz order):
    data/processed/features_zenodo_wave.csv     record, label_50, wav_*
    data/processed/diagrams_zenodo_wave.npz     packed H0/H1 diagrams
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.ppg import process_ppg  # noqa: E402
from src.data.zenodo import PPG_FS  # noqa: E402
from src.features.topology import pack_diagrams  # noqa: E402
from src.features.waveform import waveform_diagrams, waveform_summary  # noqa: E402

SEG = Path("data/processed/T_zenodo.npz")
BLOCKS = Path("data/processed/zenodo_blocks")
OUT = Path("data/processed/features_zenodo_wave.csv")
DIAG = Path("data/processed/diagrams_zenodo_wave.npz")


def subject_rows(s: str) -> list[tuple[int, dict, list]]:
    z = np.load(SEG)
    rows = np.where(z["record"] == s)[0]
    b = np.load(BLOCKS / f"{s}.npz")
    out = []
    for k in np.unique(z["block"][rows]):
        clean = process_ppg(b["green"][k].astype(float), PPG_FS)[1]
        for i in rows[z["block"][rows] == k]:
            piece = clean[z["start_samp"][i]:z["end_samp"][i] + 1]
            if np.isnan(piece).any():  # a skipped window inside the segment
                out.append((int(i), {}, [np.zeros((0, 2)), np.zeros((0, 2))]))
                continue
            dg = waveform_diagrams(piece, PPG_FS)
            out.append((int(i), waveform_summary(dg), dg))
    return out


def main() -> None:
    z = np.load(SEG)
    subjects = sorted(np.unique(z["record"]))
    with Pool(8) as pool:
        res = sorted((r for rs in pool.map(subject_rows, subjects) for r in rs), key=lambda r: r[0])
    assert [r[0] for r in res] == list(range(len(z["record"]))), "segments missing"
    df = pd.DataFrame([r[1] for r in res])
    df.insert(0, "label_50", z["label_50"])
    df.insert(0, "record", z["record"])
    df.to_csv(OUT, index=False)
    p0, o0 = pack_diagrams([r[2][0] for r in res])
    p1, o1 = pack_diagrams([r[2][1] for r in res])
    np.savez_compressed(DIAG, h0_pts=p0, h0_off=o0, h1_pts=p1, h1_off=o1, record=z["record"])
    print(f"wrote {OUT} ({df.shape[0]} x {df.shape[1]}), undefined (NaN in clean): "
          f"{df.iloc[:, 2].isna().sum()}")


if __name__ == "__main__":
    main()
