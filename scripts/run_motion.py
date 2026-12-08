"""Motion robustness of AF detection on wrist PPG (RQ4).

Usage:
    python scripts/run_motion.py          (after scripts/run_transfer.py inputs exist)

Activity level of a segment from acc_std, the std of the wrist |acc| over the
segment (T_zenodo.npz), with absolute cut points (agreed 2026-12-09):
    rest <= 0.005 g < low <= 0.05 g < high
Models as in scripts/run_transfer.py: A (trained on AFDB) and C (trained on
the quality_ok segments of the Zenodo training folds). Every Zenodo segment of
a test fold is scored, then results are pooled over the 5 test folds and split
by activity level, for two test pools:
    quality_ok  segments that pass the quality rule (what a deployed detector
                with a quality gate would judge)
    all         every segment, no quality gate
AUROC 95% CI: bootstrap over patients (B_BOOT resamples).

Writes results/motion/by_level.csv (setting x family x model x pool x level)
and results/motion/quality_by_level.csv (segments, AF share, quality pass rate
and median template correlation per level).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_transfer import TAG, families, fit_predict, metrics  # noqa: E402

OUT = Path("results/motion")
EDGES = [0.0, 0.005, 0.05, np.inf]
LEVELS = ["rest", "low", "high"]
B_BOOT = 500


def boot_auroc(y, p, rec, rng) -> tuple[float, float]:
    pats = np.unique(rec)
    by = {r: np.where(rec == r)[0] for r in pats}
    vals = []
    for _ in range(B_BOOT):
        idx = np.concatenate([by[r] for r in rng.choice(pats, size=len(pats))])
        if len(np.unique(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], p[idx]))
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    folds = json.loads(Path("results/folds_zenodo.json").read_text())
    afdb = pd.read_csv(f"data/processed/features_afdb_{TAG}.csv", dtype={"record": str})
    ppg = pd.read_csv(f"data/processed/features_zenodo_{TAG}.csv", dtype={"record": str})
    z = np.load("data/processed/T_zenodo.npz")
    ppg["quality_ok"] = z["quality_ok"]
    ppg["acc_std"] = z["acc_std"]
    ppg["tc"] = z["tc"]
    ppg["fold"] = ppg["record"].map(folds)
    ppg["level"] = pd.cut(ppg.acc_std, EDGES, labels=LEVELS, include_lowest=True)

    q = ppg.groupby("level", observed=True).agg(
        n=("tc", "size"), af_share=("label_50", "mean"), pass_rate=("quality_ok", "mean"),
        n_pass=("quality_ok", "sum"), tc_median=("tc", "median"))
    q.to_csv(OUT / "quality_by_level.csv", float_format="%.4f")
    print(q.round(3).to_string())

    rng = np.random.default_rng(0)
    rows = []
    for fam, cols in families(afdb.columns).items():
        for model in ("LR", "RF"):
            preds = {"A": fit_predict(model, afdb[cols], afdb.label_50, ppg[cols]),
                     "C": np.zeros(len(ppg))}
            for k in range(5):
                te = (ppg.fold == k).to_numpy()
                tr = (ppg.fold != k) & ppg.quality_ok
                preds["C"][te] = fit_predict(model, ppg.loc[tr, cols], ppg.label_50[tr], ppg.loc[te, cols])
            for setting, p in preds.items():
                for pool in ("quality_ok", "all"):
                    for lvl in LEVELS:
                        m = (ppg.level == lvl) & (ppg.quality_ok | (pool == "all"))
                        y, rec = ppg.label_50[m].to_numpy(), ppg.record[m].to_numpy()
                        lo, hi = boot_auroc(y, p[m.to_numpy()], rec, rng)
                        rows.append({"setting": setting, "family": fam, "model": model,
                                     "pool": pool, "level": lvl, "n": int(m.sum()),
                                     "n_af": int(y.sum()), "n_patients": len(np.unique(rec)),
                                     **metrics(y, p[m.to_numpy()]), "auroc_lo": lo, "auroc_hi": hi})
            print(f"  {fam:26s} {model} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "by_level.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    show = res[(res.model == "RF") & res.family.isin(["hrv", "scaling+entropy+topology"])]
    print(show.pivot_table(index=["family", "setting", "pool"], columns="level",
                           values="auroc", observed=True)[LEVELS].round(3).to_string())


if __name__ == "__main__":
    main()
