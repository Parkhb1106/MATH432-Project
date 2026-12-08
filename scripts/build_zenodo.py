"""Build the Zenodo wrist-PPG segment dataset from the sampled blocks.

Usage:
    python scripts/build_zenodo.py

Needs data/processed/zenodo_ecg/ (scripts/index_zenodo.py) and
data/processed/zenodo_blocks/ (scripts/sample_zenodo.py). For every block:
pulse peaks -> PPIs labelled from the ECG (src/data/ppg.py) -> 60-PPI segments
with the AFDB rules (src/data/segment.py). Segments containing an unannotated
PPI are dropped (no label); all others are kept, with quality columns.

Quality rule (agreed 2026-12-09), ``quality_ok`` = all of
* tc >= TC_MIN: mean template correlation of the segment's beats. Of the
  candidate measures it best predicts whether the PPG peaks match ECG beats
  (Spearman 0.72 non-AF / 0.68 AF with ecg_prec over 9,017 segments);
* no sample at the ADC ceiling in the segment;
* every PPI within the AFDB range RR_MIN..RR_MAX.
Main experiments use quality_ok segments; the rest is kept for the motion
analysis (RQ4) and the "cannot judge" output.

Writes data/processed/T_zenodo.npz with the keys of src.data.segment plus
    block, sync, start_s (ECG clock), tc, saturated, bad_ppi (share outside
    range), acc_std (std of wrist |acc| in g), quality_ok,
    ecg_prec, ecg_cover  analysis only, need the ECG - never model inputs:
        share of PPG peaks with an R-peak 0.1-0.6 s before, and share of
        R-peaks with a PPG peak 0.1-0.6 s after
and results/zenodo_segment_counts.csv (per subject and label), and
results/folds_zenodo.json: patient-level 5-fold split (src.data.folds) made on
the quality_ok segments, so every fold gets a similar AF share.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.folds import make_folds, save_folds  # noqa: E402
from src.data.afdb import RR_MAX, RR_MIN, RecordRR  # noqa: E402
from src.data.ppg import SATURATED, label_ppi, process_ppg, template_corr  # noqa: E402
from src.data.segment import save_segments, segment_record  # noqa: E402
from src.data.zenodo import ECG_FS, PPG_ACC_FS, PPG_FS  # noqa: E402

ECG_CACHE = Path("data/processed/zenodo_ecg")
BLOCKS = Path("data/processed/zenodo_blocks")
OUT = Path("data/processed/T_zenodo.npz")
COUNTS = Path("results/zenodo_segment_counts.csv")
FOLDS = Path("results/folds_zenodo.json")
TC_MIN = 0.85
LAG = (0.1, 0.6)  # R-peak to pulse peak window for the ECG checks, s


def ecg_checks(pt: np.ndarray, R: np.ndarray) -> tuple[float, float]:
    """(prec, cover) of PPG peak times ``pt`` against R-peak times ``R``."""
    jr = np.searchsorted(R, pt - LAG[0]) - 1
    prec = float(np.mean((jr >= 0) & (R[np.maximum(jr, 0)] > pt - LAG[1])))
    Rs = R[(R >= pt[0]) & (R < pt[-1] - LAG[1])]
    if len(Rs) == 0:
        return prec, np.nan
    j = np.searchsorted(pt, Rs + LAG[0])
    cover = float(np.mean((j < len(pt)) & (pt[np.minimum(j, len(pt) - 1)] < Rs + LAG[1])))
    return prec, cover


def block_segments(s: str, k: int, z, b) -> dict | None:
    green = b["green"][k].astype(float)
    peaks, clean = process_ppg(green, PPG_FS)
    if len(peaks) < 2:
        return None
    t0 = float(b["start_s"][k] - z["start_s"])  # block start, s from ECG start
    R = z["qrs"] / ECG_FS
    ppi = np.diff(peaks) / PPG_FS
    rec = RecordRR(record=s, fs=PPG_FS, beat_source="ppg", has_signal=True, beats=peaks,
                   rr=ppi, rhythm=label_ppi(t0 + peaks / PPG_FS, R, z["af"]),
                   valid=np.ones(len(ppi), bool))  # range is a quality column, not a drop
    seg = segment_record(rec)
    n = len(seg["rr"])
    if n == 0:
        return None
    mag = np.linalg.norm(b["acc"][k], axis=1)
    extra = {c: [] for c in ("tc", "saturated", "bad_ppi", "acc_std", "ecg_prec", "ecg_cover")}
    for a, e, rr in zip(seg["start_samp"], seg["end_samp"], seg["rr"]):
        pk = peaks[(peaks >= a) & (peaks <= e)]
        extra["tc"].append(template_corr(clean, pk, PPG_FS))
        extra["saturated"].append(bool((green[a:e] >= SATURATED).any()))
        extra["bad_ppi"].append(float(np.mean((rr < RR_MIN) | (rr > RR_MAX))))
        extra["acc_std"].append(float(mag[int(a * PPG_ACC_FS / PPG_FS):int(e * PPG_ACC_FS / PPG_FS)].std()))
        p, c = ecg_checks(t0 + pk / PPG_FS, R)
        extra["ecg_prec"].append(p)
        extra["ecg_cover"].append(c)
    seg.update({c: np.asarray(v) for c, v in extra.items()})
    seg["block"] = np.full(n, k)
    seg["sync"] = np.full(n, str(b["sync"][k]))
    seg["start_s"] = b["start_s"][k] + seg["start_samp"] / PPG_FS
    seg["quality_ok"] = (seg["tc"] >= TC_MIN) & ~seg["saturated"] & (seg["bad_ppi"] == 0)
    return seg


def subject_segments(s: str) -> list[dict]:
    z = np.load(ECG_CACHE / f"{s}.npz")
    b = np.load(BLOCKS / f"{s}.npz")
    return [p for k in range(len(b["seg"])) if (p := block_segments(s, k, z, b)) is not None]


def main() -> None:
    subjects = sorted(p.stem for p in BLOCKS.glob("*.npz"))
    with Pool(8) as pool:
        parts = [p for ps in pool.map(subject_segments, subjects) for p in ps]
    seg = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    save_segments(seg, OUT)

    df = pd.DataFrame({k: seg[k] for k in ("record", "label_50", "quality_ok")})
    counts = df.groupby(["record", "label_50"]).agg(n=("quality_ok", "size"), n_ok=("quality_ok", "sum"))
    counts.reset_index().rename(columns={"record": "subject"}).to_csv(COUNTS, index=False)
    ok = df[df.quality_ok]
    folds = make_folds(ok["record"].to_numpy(), ok["label_50"].to_numpy())
    save_folds(folds, FOLDS)
    ok = ok.assign(fold=ok["record"].map(folds))
    print(ok.groupby("fold").agg(subjects=("record", "nunique"), n=("record", "size"),
                                 af_pct=("label_50", lambda x: round(100 * x.mean(), 1)),
                                 af_subjects=("record", lambda r: r[ok.loc[r.index, "label_50"] == 1].nunique())))
    print(f"{OUT}: {len(df)} segments, {len(ok)} quality_ok "
          f"({ok.label_50.mean():.1%} AF); subjects with AF quality_ok segments: "
          f"{ok[ok.label_50 == 1].record.nunique()}")


if __name__ == "__main__":
    main()
