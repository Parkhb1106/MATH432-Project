"""English figures for the report (AFDB pilot, stage 1).

Usage:
    python scripts/plot_report_figures.py
    (after scripts/build_features.py with the defaults and scripts/pilot_features.py)

Reads:
    data/processed/T_afdb.npz
    data/processed/features_afdb_d3_tau1_none.csv
    results/pilot_afdb/univariate_auroc.csv, family_cv.csv
Writes results/figures/report_*.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features.topology import delay_embed, segment_diagrams  # noqa: E402

TAG = "d3_tau1_none"
FIG = Path("results/figures")
FIG.mkdir(parents=True, exist_ok=True)
DPI = 150

df = pd.read_csv(f"data/processed/features_afdb_{TAG}.csv", dtype={"record": str})
uni = pd.read_csv("results/pilot_afdb/univariate_auroc.csv")
cv = pd.read_csv("results/pilot_afdb/family_cv.csv")
seg = np.load("data/processed/T_afdb.npz")

# ------------------------------------------- 1. example segments (as in pilot)
rec = df.groupby("record")["label_50"].mean()
r_mix = rec[(rec > 0.3) & (rec < 0.7)].index[0]
i_n = df.index[(df.record == r_mix) & (df.af_frac == 0)][0]
i_a = df.index[(df.record == r_mix) & (df.af_frac == 1)][0]
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
for row, (i, name) in enumerate([(i_n, "non-AF"), (i_a, "AF")]):
    rr = seg["rr"][i].astype(float)
    axes[row, 0].plot(rr, "o-", ms=3)
    axes[row, 0].set_ylim(0.3, 1.5)
    axes[row, 0].set_xlabel("beat index")
    axes[row, 0].set_ylabel("RR interval (s)")
    axes[row, 0].set_title(f"{name}: record {r_mix}, 60 RR intervals")
    emb = delay_embed(rr, 2, 1)
    axes[row, 1].scatter(emb[:, 0], emb[:, 1], s=10)
    axes[row, 1].set_xlim(0.3, 1.5)
    axes[row, 1].set_ylim(0.3, 1.5)
    axes[row, 1].set_aspect("equal")
    axes[row, 1].set_xlabel(r"$rr_i$ (s)")
    axes[row, 1].set_ylabel(r"$rr_{i+1}$ (s)")
    axes[row, 1].set_title("Delay embedding, d=2 (Poincaré plot)")
    for dim, dgm in enumerate(segment_diagrams(rr, d=3)):
        axes[row, 2].scatter(dgm[:, 0], dgm[:, 1], s=12, label=f"$H_{dim}$")
    axes[row, 2].plot([0, 0.6], [0, 0.6], "k--", lw=0.8)
    axes[row, 2].set_xlim(-0.02, 0.6)
    axes[row, 2].set_ylim(-0.02, 0.6)
    axes[row, 2].set_xlabel("birth (s)")
    axes[row, 2].set_ylabel("death (s)")
    axes[row, 2].set_title("Persistence diagram, d=3")
    axes[row, 2].legend(loc="upper left")
for ax in axes.ravel():
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "report_example_segments.png", dpi=DPI)
plt.close(fig)

# ------------------------------------------- 2. feature distributions
show = ["dfa_alpha1", "ent_sampen", "ent_cosen", "ent_mpe_s1", "hrv_rmssd",
        "top_h0_total", "top_h1_count", "top_h1_max"]
fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
for ax, c in zip(axes.ravel(), show):
    data = [df.loc[df.label_50 == k, c].dropna() for k in (0, 1)]
    ax.boxplot(data, tick_labels=["non-AF", "AF"], showfliers=False)
    tag = TAG if c.startswith("top_") else "-"
    a = uni.loc[(uni.feature == c) & (uni.tag == tag), "auroc"].iloc[0]
    ax.set_title(f"{c}\nAUROC {a:.3f}")
    ax.grid(alpha=0.3)
fig.suptitle("AFDB feature distributions by class (topology: d=3, τ=1, seconds; outliers hidden)")
fig.tight_layout()
fig.savefig(FIG / "report_feature_boxplots.png", dpi=DPI)
plt.close(fig)

# ------------------------------------------- 3. AUROC by feature family
fams = [("hrv", "-", "HRV (9)"),
        ("entropy", "-", "Entropy (5)"),
        ("topology_summary", TAG, "Topology summary (9)"),
        ("topology_PI(H0+H1)", TAG, "Topology PI (110)"),
        ("scaling+entropy", "-", "DFA+Entropy (6)"),
        ("scaling+entropy+topology", TAG, "DFA+Ent.+Topo. (15)"),
        ("hrv+topology", TAG, "HRV+Topo. (18)")]
x = np.arange(len(fams))
w = 0.38
fig, ax = plt.subplots(figsize=(11, 4.8))
for j, (model, color) in enumerate([("LR", "#4C72B0"), ("RF", "#DD8452")]):
    rows = [cv[(cv.family == f) & (cv.tag == t) & (cv.model == model)].iloc[0] for f, t, _ in fams]
    ax.bar(x + (j - 0.5) * w, [r.auroc for r in rows], w, yerr=[r.auroc_sd for r in rows],
           capsize=3, color=color, label=model)
ax.set_xticks(x)
ax.set_xticklabels([lab for _, _, lab in fams], rotation=20, ha="right")
ax.set_ylim(0.9, 1.0)
ax.set_ylabel("AUROC (mean ± SD over 5 folds)")
ax.set_title("Patient-level 5-fold CV on AFDB (y-axis starts at 0.9; DFA alone, not shown: LR 0.37, RF 0.75)")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "report_family_auroc.png", dpi=DPI)
plt.close(fig)

print("wrote", sorted(p.name for p in FIG.glob("report_*.png")))
