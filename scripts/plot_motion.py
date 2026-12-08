"""English report figure for motion robustness (RQ4).

Usage:
    python scripts/plot_motion.py      (after scripts/run_motion.py)

Writes results/figures/report_motion.png: quality pass rate by activity level,
then AUROC (patient-bootstrap 95% CI) and specificity by level for A and C,
with and without the quality gate (RF, DFA+entropy+topology).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/motion")
FIG = Path("results/figures")
LEVELS = ["rest", "low", "high"]
LABELS = ["rest\n(<=0.005 g)", "low\n(0.005-0.05 g)", "high\n(>0.05 g)"]
FAMILY, MODEL = "scaling+entropy+topology", "RF"
STYLE = {("A", "quality_ok"): ("A, quality gate", "#4C72B0", "-"),
         ("A", "all"): ("A, no gate", "#4C72B0", "--"),
         ("C", "quality_ok"): ("C, quality gate", "#DD8452", "-"),
         ("C", "all"): ("C, no gate", "#DD8452", "--")}

q = pd.read_csv(OUT / "quality_by_level.csv").set_index("level").loc[LEVELS]
r = pd.read_csv(OUT / "by_level.csv")
r = r[(r.family == FAMILY) & (r.model == MODEL)]
x = np.arange(len(LEVELS))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
ax = axes[0]
ax.bar(x, q.pass_rate, color="#8C8C8C")
for i, (rate, n, n_pass) in enumerate(zip(q.pass_rate, q.n, q.n_pass)):
    ax.text(i, rate + 0.02, f"{n_pass}/{n}", ha="center", fontsize=9)
ax.set_ylim(0, 1)
ax.set_title("Segments passing the quality rule")
for ax, metric, title in [(axes[1], "auroc", "AUROC (95% CI over patients)"),
                          (axes[2], "sp", "Specificity")]:
    for (s, pool), (label, color, ls) in STYLE.items():
        g = r[(r.setting == s) & (r.pool == pool)].set_index("level").loc[LEVELS]
        yerr = None
        if metric == "auroc":
            yerr = [g.auroc - g.auroc_lo, g.auroc_hi - g.auroc]
        ax.errorbar(x + (0.04 if s == "C" else -0.04), g[metric], yerr=yerr, color=color,
                    ls=ls, marker="o", capsize=3, label=label)
    ax.set_ylim(0, 1.02) if metric == "sp" else ax.set_ylim(0.55, 1.01)
    ax.set_title(f"{title}, {MODEL}, DFA+entropy+topology")
for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS)
    ax.set_xlabel("activity (std of wrist |acc|)")
    ax.grid(axis="y", alpha=0.3)
axes[1].legend(fontsize=8, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "report_motion.png", dpi=150)
print("wrote", FIG / "report_motion.png")
