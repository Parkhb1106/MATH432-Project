"""Does PPG waveform PH add to the interval features? (setting C, Zenodo only)

Usage:
    python scripts/run_waveform.py
    (after scripts/build_features.py --dataset zenodo and
     scripts/build_waveform_features.py)

Families: interval features hrv and scaling+entropy+topology (as in
scripts/run_transfer.py), waveform PH alone, and each interval family plus
waveform PH. Setting C: trained on the quality_ok segments of the Zenodo
training folds (results/folds_zenodo.json), LR and RF as before. Waveform PH
cannot be used in settings A/B because AFDB has no PPG.

Writes results/waveform/:
    cv_folds.csv, cv_summary.csv   quality_ok test segments, per fold / mean+SD
    by_level.csv                   every test segment scored and pooled over
        folds, by activity level (scripts/run_motion.py cut points), for the
        quality_ok and all pools, with patient-bootstrap AUROC CI
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_motion import EDGES, LEVELS, boot_auroc  # noqa: E402
from scripts.run_transfer import TAG, families, fit_predict, metrics  # noqa: E402
from src.features import family_columns  # noqa: E402

OUT = Path("results/waveform")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    folds = json.loads(Path("results/folds_zenodo.json").read_text())
    ppg = pd.read_csv(f"data/processed/features_zenodo_{TAG}.csv", dtype={"record": str})
    wav = pd.read_csv("data/processed/features_zenodo_wave.csv", dtype={"record": str})
    assert (ppg.record == wav.record).all()
    wcols = family_columns(wav.columns, "waveform")
    ppg = pd.concat([ppg, wav[wcols]], axis=1)
    z = np.load("data/processed/T_zenodo.npz")
    ppg["quality_ok"] = z["quality_ok"]
    ppg["fold"] = ppg["record"].map(folds)
    ppg["level"] = pd.cut(z["acc_std"], EDGES, labels=LEVELS, include_lowest=True)

    base = families(ppg.columns)
    fams = {"hrv": base["hrv"], "scaling+entropy+topology": base["scaling+entropy+topology"],
            "waveform_ph": wcols, "hrv+waveform_ph": base["hrv"] + wcols,
            "scaling+entropy+topology+waveform_ph": base["scaling+entropy+topology"] + wcols}

    rng = np.random.default_rng(0)
    cv_rows, lvl_rows = [], []
    for fam, cols in fams.items():
        for model in ("LR", "RF"):
            p = np.zeros(len(ppg))
            for k in range(5):
                te = (ppg.fold == k).to_numpy()
                tr = (ppg.fold != k) & ppg.quality_ok
                p[te] = fit_predict(model, ppg.loc[tr, cols], ppg.label_50[tr], ppg.loc[te, cols])
                m = te & ppg.quality_ok.to_numpy()
                cv_rows.append({"family": fam, "model": model, "fold": k,
                                **metrics(ppg.label_50[m], p[m])})
            for pool in ("quality_ok", "all"):
                for lvl in LEVELS:
                    m = ((ppg.level == lvl) & (ppg.quality_ok | (pool == "all"))).to_numpy()
                    y, rec = ppg.label_50[m].to_numpy(), ppg.record[m].to_numpy()
                    lo, hi = boot_auroc(y, p[m], rec, rng)
                    lvl_rows.append({"family": fam, "model": model, "pool": pool, "level": lvl,
                                     "n": int(m.sum()), **metrics(y, p[m]),
                                     "auroc_lo": lo, "auroc_hi": hi})
            print(f"  {fam:38s} {model} done", flush=True)

    cv = pd.DataFrame(cv_rows)
    cv.to_csv(OUT / "cv_folds.csv", index=False, float_format="%.4f")
    s = cv.groupby(["family", "model"])[["auroc", "se", "sp", "f1"]].agg(["mean", "std"])
    s.columns = [f"{m}_{t}" if t == "std" else m for m, t in s.columns]
    s.reset_index().to_csv(OUT / "cv_summary.csv", index=False, float_format="%.4f")
    lv = pd.DataFrame(lvl_rows)
    lv.to_csv(OUT / "by_level.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(s[["auroc", "auroc_std", "se", "sp"]].round(3).to_string())
    print(lv[lv.model == "RF"].pivot_table(index=["family", "pool"], columns="level", values="auroc",
                                           observed=True)[LEVELS].round(3).to_string())


if __name__ == "__main__":
    main()
