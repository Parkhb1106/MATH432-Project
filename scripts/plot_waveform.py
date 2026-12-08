"""English report figure for PPG waveform PH.

Usage:
    python scripts/plot_waveform.py     (after scripts/run_waveform.py)

Writes results/figures/report_waveform_ph.png: AUROC of interval features,
waveform PH and both (setting C, quality_ok test segments, mean +- SD over
folds), and AUROC by activity level without a quality gate (pooled over
folds, patient-bootstrap 95% CI). RF.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/waveform")
FIG = Path("results/figures")
MODEL = "RF"
LEVELS = ["rest", "low", "high"]
FAMS = [("hrv", "HRV", "#4C72B0"), ("hrv+waveform_ph", "HRV\n+ wave PH", "#64B5CD"),
        ("scaling+entropy+topology", "DFA+entropy\n+topology", "#DD8452"),
        ("scaling+entropy+topology+waveform_ph", "DFA+entropy+topology\n+ wave PH", "#E8B27D"),
        ("waveform_ph", "wave PH\nonly", "#55A868")]

cv = pd.read_csv(OUT / "cv_folds.csv")
cv = cv[cv.model == MODEL]
lv = pd.read_csv(OUT / "by_level.csv")
lv = lv[(lv.model == MODEL) & (lv.pool == "all")]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
g = cv.groupby("family").auroc
for i, (f, name, color) in enumerate(FAMS):
    ax.bar(i, g.mean()[f], yerr=g.std()[f], capsize=3, color=color)
ax.set_xticks(range(len(FAMS)))
ax.set_xticklabels([n for _, n, _ in FAMS], fontsize=8)
ax.set_ylim(0.8, 1.0)
ax.set_title(f"AUROC, PPG-only training (C), quality_ok segments, {MODEL}")
ax.grid(axis="y", alpha=0.3)
ax = axes[1]
x = np.arange(len(LEVELS))
for j, (f, name, color) in enumerate(FAMS):
    d = lv[lv.family == f].set_index("level").loc[LEVELS]
    ax.errorbar(x + (j - 2) * 0.04, d.auroc, yerr=[d.auroc - d.auroc_lo, d.auroc_hi - d.auroc],
                marker="o", capsize=3, color=color, label=name.replace("\n", " "))
ax.set_xticks(x)
ax.set_xticklabels(["rest", "low", "high"])
ax.set_xlabel("activity level")
ax.set_ylim(0.45, 1.0)
ax.set_title(f"AUROC by activity, no quality gate, {MODEL} (95% CI)")
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "report_waveform_ph.png", dpi=150)
print("wrote", FIG / "report_waveform_ph.png")
