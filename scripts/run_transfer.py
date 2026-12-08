"""Transfer experiments ECG (AFDB) -> wrist PPG (Zenodo): RQ2 and RQ3.

Usage:
    python scripts/run_transfer.py              # main table + learning curve
    python scripts/run_transfer.py --skip-curve

Settings (evaluated on each Zenodo fold of results/folds_zenodo.json):
    A    train AFDB (all segments)                   -> test Zenodo PPG fold
    B    train AFDB + Zenodo PPG training folds      -> test Zenodo PPG fold
    C    train Zenodo PPG training folds only        -> test Zenodo PPG fold
    Ref  train Zenodo ECG training folds             -> test Zenodo ECG fold
         (ECG RR at the same moments as the quality_ok PPG segments;
         scripts/build_zenodo_ecg.py)
Zenodo PPG segments: quality_ok only, for training and testing. Labels:
label_50. Feature families and the LR / RF models are the ones of the AFDB
pilot (scripts/pilot_features.py), embedding tag d3_tau1_none.

Learning curve (RQ3): B and C with 3 or 10 Zenodo training patients drawn at
random from the training folds (N_DRAWS draws, redrawn until the training
patients have both classes), plus "all" from the main run. Families: hrv and
scaling+entropy+topology.

Writes results/transfer/: main_folds.csv (one row per setting x family x
model x fold), main_summary.csv (mean and SD over folds), learning_curve.csv.
Metrics: AUROC, sensitivity, specificity, F1 at threshold 0.5 (F1 depends on
the sampled AF share and is for reference only).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import family_columns  # noqa: E402

TAG = "d3_tau1_none"
OUT = Path("results/transfer")
N_DRAWS = 5
CURVE_N = (3, 10)
CURVE_FAMILIES = ("hrv", "scaling+entropy+topology")


def models():
    return {
        "LR": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(max_iter=3000, class_weight="balanced")),
        "RF": make_pipeline(SimpleImputer(strategy="median"),
                            RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                   class_weight="balanced", n_jobs=-1,
                                                   random_state=0)),
    }


def families(columns) -> dict[str, list[str]]:
    c = {f: family_columns(columns, f) for f in ("hrv", "scaling", "entropy", "topology")}
    return {
        "hrv": c["hrv"],
        "scaling+entropy": c["scaling"] + c["entropy"],
        "topology_summary": c["topology"],
        "scaling+entropy+topology": c["scaling"] + c["entropy"] + c["topology"],
        "hrv+topology": c["hrv"] + c["topology"],
    }


def metrics(y, p) -> dict:
    yhat = (p >= 0.5).astype(int)
    return {"auroc": roc_auc_score(y, p), "se": recall_score(y, yhat),
            "sp": recall_score(y, yhat, pos_label=0), "f1": f1_score(y, yhat)}


def fit_predict(model, X_tr, y_tr, X_te):
    return models()[model].fit(X_tr, y_tr).predict_proba(X_te)[:, 1]


def load():
    folds = json.loads(Path("results/folds_zenodo.json").read_text())
    afdb = pd.read_csv(f"data/processed/features_afdb_{TAG}.csv", dtype={"record": str})
    ppg = pd.read_csv(f"data/processed/features_zenodo_{TAG}.csv", dtype={"record": str})
    ppg = ppg[np.load("data/processed/T_zenodo.npz")["quality_ok"]].reset_index(drop=True)
    ecg = pd.read_csv(f"data/processed/features_zenodo_ecg_{TAG}.csv", dtype={"record": str})
    for d in (ppg, ecg):
        d["fold"] = d["record"].map(folds)
        assert d["fold"].notna().all(), "subject missing from folds"
    return afdb, ppg, ecg


def main_run(afdb, ppg, ecg) -> pd.DataFrame:
    rows = []
    for fam, cols in families(afdb.columns).items():
        for model in ("LR", "RF"):
            # A: one model on AFDB, evaluated per Zenodo fold
            p_a = fit_predict(model, afdb[cols], afdb.label_50, ppg[cols])
            for k in range(5):
                te = ppg.fold == k
                tr = ~te
                ref_te, ref_tr = ecg.fold == k, ecg.fold != k
                base = {"family": fam, "model": model, "fold": k}
                rows.append({**base, "setting": "A", **metrics(ppg.label_50[te], p_a[te])})
                X_b = pd.concat([afdb[cols], ppg.loc[tr, cols]])
                y_b = pd.concat([afdb.label_50, ppg.label_50[tr]])
                rows.append({**base, "setting": "B", **metrics(
                    ppg.label_50[te], fit_predict(model, X_b, y_b, ppg.loc[te, cols]))})
                rows.append({**base, "setting": "C", **metrics(
                    ppg.label_50[te], fit_predict(model, ppg.loc[tr, cols], ppg.label_50[tr],
                                                  ppg.loc[te, cols]))})
                rows.append({**base, "setting": "Ref", **metrics(
                    ecg.label_50[ref_te], fit_predict(model, ecg.loc[ref_tr, cols],
                                                      ecg.label_50[ref_tr], ecg.loc[ref_te, cols]))})
            print(f"  {fam:26s} {model} done", flush=True)
    return pd.DataFrame(rows)


def curve_run(afdb, ppg) -> pd.DataFrame:
    rows = []
    fams = families(afdb.columns)
    for fam in CURVE_FAMILIES:
        cols = fams[fam]
        for model in ("LR", "RF"):
            for k in range(5):
                te = ppg.fold == k
                pool = np.array(sorted(ppg.loc[~te, "record"].unique()))
                rng = np.random.default_rng([k, 432])
                for n in CURVE_N:
                    for draw in range(N_DRAWS):
                        while True:
                            pick = rng.choice(pool, size=min(n, len(pool)), replace=False)
                            tr = ppg.record.isin(pick)
                            if ppg.label_50[tr].nunique() == 2:
                                break
                        base = {"family": fam, "model": model, "fold": k, "n_patients": n, "draw": draw}
                        X_b = pd.concat([afdb[cols], ppg.loc[tr, cols]])
                        y_b = pd.concat([afdb.label_50, ppg.label_50[tr]])
                        rows.append({**base, "setting": "B", **metrics(
                            ppg.label_50[te], fit_predict(model, X_b, y_b, ppg.loc[te, cols]))})
                        rows.append({**base, "setting": "C", **metrics(
                            ppg.label_50[te], fit_predict(model, ppg.loc[tr, cols], ppg.label_50[tr],
                                                          ppg.loc[te, cols]))})
            print(f"  curve {fam:26s} {model} done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-curve", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    afdb, ppg, ecg = load()
    print(f"AFDB {len(afdb)}, Zenodo PPG quality_ok {len(ppg)}, Zenodo ECG {len(ecg)} segments")

    folds = main_run(afdb, ppg, ecg)
    folds.to_csv(OUT / "main_folds.csv", index=False)
    summary = (folds.groupby(["setting", "family", "model"])[["auroc", "se", "sp", "f1"]]
               .agg(["mean", "std"]))
    summary.columns = [f"{m}_{s}" if s == "std" else m for m, s in summary.columns]
    summary.reset_index().to_csv(OUT / "main_summary.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(summary[["auroc", "auroc_std", "se", "sp"]].round(3).to_string())

    if not args.skip_curve:
        curve_run(afdb, ppg).to_csv(OUT / "learning_curve.csv", index=False)
        print(f"wrote {OUT / 'learning_curve.csv'}")


if __name__ == "__main__":
    main()
