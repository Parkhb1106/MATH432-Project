"""Draw the per-patient PPG blocks and read them remotely from Zenodo.

Usage:
    python scripts/sample_zenodo.py                 # all indexed subjects
    python scripts/sample_zenodo.py --subjects 006

Needs data/processed/zenodo_ecg/ from scripts/index_zenodo.py. Block rules:
src/data/sampling.py (10-min blocks, up to 3 h AF + 3 h non-AF per patient,
seeded per subject). Writes:
    data/processed/zenodo_blocks/{id}.npz   raw blocks: green (k, 60000) and
        acc (k, 30000, 3) as float32, plus seg, a, start_s (ECG clock),
        sync, af_frac, block_af per block
    results/zenodo_blocks.csv               the chosen blocks of all subjects
Subjects already in data/processed/zenodo_blocks/ are skipped (rerun to resume).
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.download_zenodo import parse_subjects  # noqa: E402
from src.data.sampling import BLOCK_S, candidate_blocks, select_blocks  # noqa: E402
from src.data.zenodo import (PPG_FS, PPGInfo, open_h5, read_ppg,  # noqa: E402
                             zenodo_url)

ECG_CACHE = Path("data/processed/zenodo_ecg")
OUT_DIR = Path("data/processed/zenodo_blocks")
OUT_CSV = Path("results/zenodo_blocks.csv")
SEED = 432
RETRIES = 3


def choose(s: str) -> list[dict]:
    z = np.load(ECG_CACHE / f"{s}.npz")
    cands = candidate_blocks(float(z["start_s"]), z["qrs"], z["af"], z["ppg_start_s"], z["ppg_n"])
    sel = select_blocks(cands, np.random.default_rng([SEED, int(s)]))
    for b in sel:
        b["start_s"] = float(z["ppg_start_s"][b["seg"]]) + b["a"] / PPG_FS
        b["sync"] = str(z["ppg_sync"][b["seg"]])
    return sel


def read_blocks(s: str) -> tuple[str, str | None]:
    """Returns (subject, error); errors are strings so they cross the Pool."""
    sel = choose(s)
    width = int(BLOCK_S * PPG_FS)
    for _ in range(RETRIES):
        try:
            green, acc = [], []
            with open_h5(zenodo_url(f"{s}_PPG.mat")) as f:
                for b in sel:
                    info = PPGInfo(index=b["seg"], start_s=0.0, sync=b["sync"], n=0)
                    seg = read_ppg(f, info, b["a"], b["a"] + width)
                    green.append(seg.green.astype(np.float32))
                    acc.append(seg.acc.astype(np.float32))
            break
        except Exception as ex:  # network errors from aiohttp/fsspec
            err = f"{type(ex).__name__}: {ex}"
    else:
        return s, err
    cols = {k: np.array([b[k] for b in sel]) for k in ("seg", "a", "start_s", "sync", "af_frac", "block_af")}
    np.savez(OUT_DIR / f"{s}.npz", green=np.stack(green), acc=np.stack(acc), **cols)
    return s, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", help="IDs or ranges; default all indexed")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    indexed = sorted(p.stem for p in ECG_CACHE.glob("*.npz"))
    subjects = [s for s in parse_subjects(args.subjects) if s in indexed] if args.subjects else indexed
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    todo = [s for s in subjects if not (OUT_DIR / f"{s}.npz").exists()]
    print(f"{len(subjects)} subjects, {len(todo)} to read", flush=True)
    with Pool(args.workers) as pool:
        for i, (s, err) in enumerate(pool.imap_unordered(read_blocks, todo), 1):
            print(f"[{i}/{len(todo)}] {s}" + (f"  FAILED {err}" if err else ""), flush=True)

    rows = [dict(subject=s, **b) for s in indexed if (OUT_DIR / f"{s}.npz").exists() for b in choose(s)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, float_format="%.4f")
    print(f"wrote {OUT_CSV}: {df.subject.nunique()} subjects, {len(df)} blocks "
          f"({(df.block_af == 1).sum()} AF, {(df.block_af == 0).sum()} non-AF)")


if __name__ == "__main__":
    main()
