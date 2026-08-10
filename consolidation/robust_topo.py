#!/usr/bin/env python3
"""Robust re-do of the topography stats from saved change scores (no reloads).

The raw topography run had >=1 catastrophic single-recording artifact
(max |S6-S1 change| ~ 485,000 uV^2) that survived 200 uV segment rejection and
corrupted the group means / inflated variance (-> false-null cluster test).
Here we QC-drop recordings whose max |change| exceeds a physiological ceiling,
then redo the SMR-vs-Sham spatial cluster-permutation test and topomaps.
Instant: reads out/topo_change.npz only.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import mne
from mne.stats import permutation_cluster_test
mne.set_log_level("ERROR")

OUT = Path(__file__).resolve().parent / "out"
QC_CEIL = 100.0   # uV^2; clean alpha S6-S1 changes are well under this
MONTAGE = "biosemi64"
lines = []
def log(m=""):
    print(m, flush=True); lines.append(m)

z = np.load(OUT / "topo_change.npz", allow_pickle=True)
ch = list(z["ch_names"]); chg = z["changes"]; grp = z["groups"].astype(str)

log("ROBUST TOPOGRAPHY (QC-filtered, from saved change scores)")
log(f"QC ceiling: drop recordings with max|Δ| > {QC_CEIL} uV^2")
keep = np.abs(chg).max(axis=1) < QC_CEIL
log(f"Kept {keep.sum()}/{len(chg)} recordings "
    f"(dropped {(~keep).sum()} as artifact outliers)")
chg, grp = chg[keep], grp[keep]
smr = chg[(grp == "C3_SMR") | (grp == "C4_SMR")]
sham = chg[grp == "Sham"]; beta = chg[grp == "C3_Beta"]
log(f"After QC: SMR n={len(smr)}, Beta n={len(beta)}, Sham n={len(sham)}")

info = mne.create_info(ch, 1.0, "eeg"); info.set_montage(MONTAGE, on_missing="ignore")
adj, _ = mne.channels.find_ch_adjacency(info, "eeg")
T_obs, clusters, cl_p, _ = permutation_cluster_test(
    [smr, sham], adjacency=adj, n_permutations=2000, threshold=None,
    tail=0, seed=42, verbose=False, n_jobs=1)
n_sig = int(np.sum(cl_p < 0.05))
log(f"\nSMR-vs-Sham spatial cluster test: {len(clusters)} clusters, "
    f"{n_sig} significant (p<0.05); min p = {min(cl_p) if len(cl_p) else float('nan'):.4f}")
sig_ch = set()
for cl, p in zip(clusters, cl_p):
    if p < 0.10:
        idx = np.where(cl)[0] if getattr(cl, "dtype", None) == bool else np.atleast_1d(cl[0])
        log(f"   cluster p={p:.4f}: {[ch[int(i)] for i in np.atleast_1d(idx)]}")

diff = smr.mean(0) - sham.mean(0)
log("\nTop SMR-minus-Sham alpha-change channels (uV^2), QC-clean:")
for ci in np.argsort(diff)[::-1][:10]:
    log(f"   {ch[ci]:<5} {diff[ci]:+.2f}")
log(f"\nC3 SMR-Sham Δ: {diff[ch.index('C3')]:+.2f} | "
    f"C4: {diff[ch.index('C4')]:+.2f} | Pz: {diff[ch.index('Pz')]:+.2f}")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
vlim = float(np.percentile(np.abs(np.concatenate(
    [smr.mean(0), beta.mean(0), sham.mean(0), diff])), 98))
for ax, vals, ttl in [(axes[0], smr.mean(0), f"SMR (n={len(smr)})"),
                      (axes[1], beta.mean(0), f"Beta (n={len(beta)})"),
                      (axes[2], sham.mean(0), f"Sham (n={len(sham)})"),
                      (axes[3], diff, "SMR − Sham")]:
    mne.viz.plot_topomap(vals, info, axes=ax, show=False, vlim=(-vlim, vlim),
                         cmap="RdBu_r", contours=4)
    ax.set_title(f"{ttl}\nS6−S1 alpha Δ")
fig.suptitle("Resting EC alpha change (S6−S1), QC-filtered full scalp", y=1.02)
fig.tight_layout()
fig.savefig(OUT / "fig2_topography_qc.png", dpi=150, bbox_inches="tight")
fig.savefig(OUT / "fig2_topography_qc.pdf", bbox_inches="tight")
log(f"\nWrote {OUT/'fig2_topography_qc.png'}")
(OUT / "topography_results_qc.txt").write_text("\n".join(lines))
log(f"Wrote {OUT/'topography_results_qc.txt'}")
