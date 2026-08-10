#!/usr/bin/env python3
"""Figure 1 for the SMR alpha-consolidation paper, from alpha_table.csv (no recompute)."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "out"
df = pd.read_csv(OUT / "alpha_table.csv", dtype={"subject": str})
SESS = [1, 3, 5, 6]
GROUPS = ["C3_SMR", "C4_SMR", "C3_Beta", "Sham"]
COLORS = {"C3_SMR": "#1f77b4", "C4_SMR": "#2ca02c", "C3_Beta": "#d62728", "Sham": "#7f7f7f"}

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

# Panel A: C3 fixed-band EC alpha trajectories (individual + group mean)
ax = axes[0]
for g in GROUPS:
    sub = df[df.group == g]
    for sid, sd in sub.groupby("subject"):
        sd = sd.sort_values("session")
        ax.plot(sd.session, sd["alpha_fixed_C3"], color=COLORS[g], alpha=0.18, lw=0.8)
    means = [sub[sub.session == s]["alpha_fixed_C3"].mean() for s in SESS]
    ax.plot(SESS, means, color=COLORS[g], lw=2.6, marker="o", label=g.replace("_", " "))
ax.axvspan(5.3, 6.0, color="gold", alpha=0.12)
ax.text(5.65, ax.get_ylim()[1]*0.96, "retention\n(median 29 d)", ha="center", va="top", fontsize=8, color="#806000")
ax.set_xlabel("Session"); ax.set_ylabel("EC alpha power 8-13 Hz @ C3 (µV²)")
ax.set_title("A. Resting eyes-closed alpha trajectories"); ax.set_xticks(SESS)
ax.legend(frameon=False, fontsize=9)

# Panel B: S6-S1 change vs Sham (Cohen's d), fixed vs IAF-anchored, @ C3
ax = axes[1]
def dvals(col):
    piv = df.pivot_table(index=["subject", "group"], columns="session", values=col).reset_index()
    piv["chg"] = piv[6] - piv[1]; piv = piv.dropna(subset=["chg"])
    sham = piv.loc[piv.group == "Sham", "chg"].values
    out = {}
    for g in ["C3_SMR", "C4_SMR", "C3_Beta"]:
        v = piv.loc[piv.group == g, "chg"].values
        psd = np.sqrt(((len(v)-1)*v.std(ddof=1)**2 + (len(sham)-1)*sham.std(ddof=1)**2)/(len(v)+len(sham)-2))
        out[g] = (v.mean()-sham.mean())/psd if psd > 0 else np.nan
    return out
fixed, iaf = dvals("alpha_fixed_C3"), dvals("alpha_iaf_C3")
g3 = ["C3_SMR", "C4_SMR", "C3_Beta"]; x = np.arange(3); w = 0.36
ax.bar(x - w/2, [fixed[g] for g in g3], w, label="fixed 8-13 Hz", color="#4477aa")
ax.bar(x + w/2, [iaf[g] for g in g3], w, label="IAF ± 2 Hz", color="#ee8866")
ax.axhline(0, color="k", lw=0.8); ax.axhline(0.8, color="gray", ls=":", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([g.replace("_", " ") for g in g3])
ax.set_ylabel("S6−S1 change vs Sham (Cohen's d)")
ax.set_title("B. Consolidation effect size (vs active-placebo)")
ax.legend(frameon=False, fontsize=9)

fig.tight_layout()
fig.savefig(OUT / "fig1_alpha_consolidation.png", dpi=150)
fig.savefig(OUT / "fig1_alpha_consolidation.pdf")
print("wrote", OUT / "fig1_alpha_consolidation.png")
