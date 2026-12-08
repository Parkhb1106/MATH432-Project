"""Read ECG beat labels and PPG segment layout of every Zenodo PPG subject remotely.

Usage:
    python scripts/index_zenodo.py                 # all subjects with a PPG file
    python scripts/index_zenodo.py --subjects 001 006

Nothing is downloaded whole: only ``QRSindex``/``AF_annotation`` and the PPG
segment headers are read over HTTP (see src/data/zenodo.py). Writes:
    data/processed/zenodo_ecg/{id}.npz      start_s, qrs (0-based, 500 Hz), af
    results/zenodo_ppg_segments.csv         one row per PPG segment: start
        offset from the ECG start, hours, sync method, ECG beats inside it
        and their AF share (unannotated beats, af == -1, are excluded)
Subjects already in data/processed/zenodo_ecg/ are skipped (rerun to resume).
The CSV is rebuilt from all cached subjects at the end.
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.download_zenodo import fetch_file_list, parse_subjects  # noqa: E402
from src.data.zenodo import (ECG_FS, PPG_FS, RECORD, load_ecg, open_h5,  # noqa: E402
                             ppg_info, zenodo_url)

CACHE = Path("data/processed/zenodo_ecg")
OUT = Path("results/zenodo_ppg_segments.csv")
RETRIES = 3


def index_subject(s: str) -> tuple[str, str | None]:
    """Returns (subject, error); errors are strings so they cross the Pool."""
    for attempt in range(RETRIES):
        try:
            _index_subject(s)
            return s, None
        except Exception as ex:  # network errors from aiohttp/fsspec
            err = f"{type(ex).__name__}: {ex}"
    return s, err


def _index_subject(s: str) -> None:
    e = load_ecg(zenodo_url(f"{s}_ECG.mat"))
    with open_h5(zenodo_url(f"{s}_PPG.mat")) as f:
        info = ppg_info(f)
    np.savez_compressed(CACHE / f"{s}.npz", start_s=e.start_s, qrs=e.qrs, af=e.af,
                        ppg_start_s=[i.start_s for i in info], ppg_n=[i.n for i in info],
                        ppg_sync=[i.sync for i in info])


def segment_rows(s: str) -> list[dict]:
    z = np.load(CACHE / f"{s}.npz")
    t = z["qrs"][:-1] / ECG_FS  # each RR interval at its first beat, from ECG start
    rows = []
    for k, (st, n, sync) in enumerate(zip(z["ppg_start_s"], z["ppg_n"], z["ppg_sync"])):
        off = st - z["start_s"]
        m = (t >= off) & (t < off + n / PPG_FS)
        rows.append(dict(subject=s, segment=k, offset_h=off / 3600, hours=n / PPG_FS / 3600,
                         sync=str(sync), n_beats=int(m.sum()),
                         n_unknown=int((z["af"][m] == -1).sum()),
                         af_frac=float((z["af"][m] == 1).sum() / max((z["af"][m] >= 0).sum(), 1))))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", help="IDs or ranges; default all with PPG")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    files = fetch_file_list(RECORD)
    with_ppg = sorted(k[:3] for k in files if k.endswith("_PPG.mat"))
    subjects = [s for s in parse_subjects(args.subjects) if s in with_ppg] if args.subjects else with_ppg
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [s for s in subjects if not (CACHE / f"{s}.npz").exists()]
    print(f"{len(subjects)} subjects, {len(todo)} to read", flush=True)
    with Pool(args.workers) as pool:
        for i, (s, err) in enumerate(pool.imap_unordered(index_subject, todo), 1):
            print(f"[{i}/{len(todo)}] {s}" + (f"  FAILED {err}" if err else ""), flush=True)

    done = sorted(p.stem for p in CACHE.glob("*.npz"))
    df = pd.DataFrame([r for s in done for r in segment_rows(s)])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, float_format="%.4f")
    print(f"wrote {OUT}: {len(done)} subjects, {len(df)} PPG segments")


if __name__ == "__main__":
    main()
