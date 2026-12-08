"""English report figures for the transfer experiments (RQ2, RQ3).

Usage:
    python scripts/plot_transfer.py      (after scripts/run_transfer.py)

Reads results/transfer/main_folds.csv, learning_curve.csv.
Writes results/figures/report_transfer_bars.png (AUROC, sensitivity and
specificity of A, B, C, Ref per feature family, RF) and
results/figures/report_learning_curve.png (B vs C over the number of Zenodo
training patients). Error bars: SD over the 5 Zenodo folds; for the learning
curve, fold means are averaged over the random draws first.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/transfer")
FIG = Path("results/figures")
DPI = 150
MODEL = "RF"
SETTINGS = [("A", "A: AFDB only", "#4C72B0"), ("B", "B: AFDB + PPG", "#55A868"),
            ("C", "C: PPG only", "#DD8452"), ("Ref", "Ref: same-moment ECG", "#8C8C8C")]
FAMILIES = [("hrv", "HRV"), ("scaling+entropy", "DFA+entropy"),
            ("topology_summary", "topology"), ("scaling+entropy+topology", "DFA+entropy\n+topology"),
            ("hrv+topology", "HRV+topology")]

main = pd.read_csv(OUT / "main_folds.csv")
main = main[main.model == MODEL]

# ------------------------------------------------------------ 1. bars
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=False)
x = np.arange(len(FAMILIES))
w = 0.2
for ax, (metric, title, ylo) in zip(axes, [("auroc", "AUROC", 0.9), ("se", "Sensitivity", 0.8),
                                             ("sp", "Specificity", 0.8)]):
    for j, (s, label, color) in enumerate(SETTINGS):
        g = main[main.setting == s].groupby("family")[metric]
        m = [g.mean()[f] for f, _ in FAMILIES]
        sd = [g.std()[f] for f, _ in FAMILIES]
        ax.bar(x + (j - 1.5) * w, m, w, yerr=sd, capsize=2, color=color, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in FAMILIES], fontsize=8)
    ax.set_ylim(ylo, 1.0)
    ax.set_title(f"{title} ({MODEL}, Zenodo test folds)")
    ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "report_transfer_bars.png", dpi=DPI)

# ------------------------------------------------------------ 2. learning curve
curve = pd.read_csv(OUT / "learning_curve.csv")
curve = curve[curve.model == MODEL].groupby(["family", "setting", "n_patients", "fold"])[
    ["auroc", "se", "sp"]].mean().reset_index()
n_all = 28  # approx. training patients per fold (4 of 5 folds of 35)
full = main[main.setting.isin(["B", "C"]) & main.family.isin(curve.family.unique())].assign(n_patients=n_all)
curve = pd.concat([curve, full[curve.columns]])
fams = curve.family.unique()
fig, axes = plt.subplots(len(fams), 3, figsize=(13, 3.4 * len(fams)))
for r, fam in enumerate(fams):
    for c, (metric, title) in enumerate([("auroc", "AUROC"), ("se", "Sensitivity"), ("sp", "Specificity")]):
        ax = axes[r, c]
        for s, label, color in SETTINGS:
            g = curve[(curve.family == fam) & (curve.setting == s)].groupby("n_patients")[metric]
            if g.ngroups == 0:
                continue
            pos = [[3, 10, n_all].index(n) for n in g.mean().index]
            ax.errorbar(pos, g.mean(), yerr=g.std(), marker="o", capsize=3,
                        color=color, label=label)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["3", "10", f"all (~{n_all})"])
        ax.set_title(f"{dict(FAMILIES)[fam].replace(chr(10), ' ')}: {title}")
        ax.set_xlabel("Zenodo PPG training patients")
        ax.grid(alpha=0.3)
axes[0, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "report_learning_curve.png", dpi=DPI)
print("wrote", FIG / "report_transfer_bars.png", FIG / "report_learning_curve.png")
