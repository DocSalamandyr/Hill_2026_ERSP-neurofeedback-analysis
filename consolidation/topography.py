#!/usr/bin/env python3
"""Full-scalp topography of the SMR resting-alpha consolidation effect.

The archived resting PSDs kept only C3/C4. This recomputes 64-channel resting
PSDs from the raw eyes-closed (ECPRE) recordings, replaying the minimal pipeline
(biosemi64 montage, 0.16 Hz highpass + 60 Hz notch, known-bad interpolation for
montage completeness, average reference), then maps the S6-S1 alpha change per
group and tests SMR (pooled) vs Sham with a spatial cluster-permutation test.

Memory-light: one recording loaded at a time, reduced to a 64-vector, discarded.
Run with the project venv:
  /Volumes/DevDisk/ERSP/.venv/bin/python topography.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ERSP_ROOT = Path("/Users/andrew/development/research/ACTIVE/ERSP")
sys.path.insert(0, str(ERSP_ROOT))

import mne
from mne.stats import permutation_cluster_test, spatio_temporal_cluster_test  # noqa
from tools.io import find_recording, load_raw
from tools.resting import compute_psd_with_rejection
from tools.config import RESTING as RESTING_CFG

mne.set_log_level("ERROR")

STUDY_JSON = ERSP_ROOT / "data" / "study.json"
COND = "ECPRE"
SESSIONS = (1, 3, 5, 6)
ALPHA = (8.0, 13.0)
HP, NOTCH = 0.16, 60.0
MONTAGE = "biosemi64"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

GROUP_MAP = {"c3_smr": "C3_SMR", "c4_smr": "C4_SMR",
             "c3_beta": "C3_Beta", "sham": "Sham"}

lines = []
def log(m=""):
    print(m, flush=True); lines.append(m)


def alpha_vector(path, bads):
    """Return (alpha_power[64], ch_names, n_clean) for one resting recording.

    Replays the minimal pipeline AND the project's 200 µV segment rejection
    (compute_psd_with_rejection) so values match the cleaned C3/C4 analysis.
    """
    raw = load_raw(path, preload=True)
    montage_chs = mne.channels.make_standard_montage(MONTAGE).ch_names
    keep = [c for c in raw.ch_names if c in montage_chs]
    raw.pick(keep)
    raw.set_montage(MONTAGE, on_missing="ignore")
    # interpolate known bads first so all 64 channels are present & comparable
    use_bads = [b for b in (bads or []) if b in raw.ch_names]
    if use_bads:
        raw.info["bads"] = use_bads
        try:
            raw.interpolate_bads(reset_bads=True, verbose=False)
        except Exception:
            raw.info["bads"] = []
    raw.filter(HP, None, verbose=False)
    raw.notch_filter(NOTCH, verbose=False)
    raw.set_eeg_reference("average", verbose=False)
    # clean PSD with 200 µV peak-to-peak segment rejection (the missing step)
    freqs, psd, ch_names, n_clean, n_total = compute_psd_with_rejection(
        raw, RESTING_CFG, list(raw.ch_names),
        segment_sec=2.0, reject_uv=200.0)
    if psd.size == 0:
        return None, None, 0
    res = freqs[1] - freqs[0]
    mask = (freqs >= ALPHA[0]) & (freqs < ALPHA[1])
    ap = psd[:, mask].sum(axis=1) * res * 1e12      # uV^2 per channel
    return ap, ch_names, n_clean


def main():
    recs = json.load(open(STUDY_JSON))
    meta = {r["subject_id"]: r for r in recs if not r["excluded"]}
    log("=" * 66)
    log("SMR resting-alpha consolidation — FULL-SCALP TOPOGRAPHY")
    log(f"Cond={COND} alpha={ALPHA} minimal-pipeline (hp{HP}/notch{NOTCH}/avg-ref)")
    log("=" * 66)

    # subject -> session -> alpha vector
    data = {}
    ref_chs = None
    for sid, m in meta.items():
        for sess in SESSIONS:
            path = find_recording(sid, COND, sess)
            if path is None:
                continue
            try:
                ap, chs, n_clean = alpha_vector(path, m.get("known_bad_channels"))
            except Exception as e:
                log(f"  skip {sid} s{sess}: {e}")
                continue
            if ap is None or n_clean < 10:
                log(f"  skip {sid} s{sess}: only {n_clean} clean segments")
                continue
            if ref_chs is None:
                ref_chs = chs
            if chs != ref_chs:
                # align to reference channel order
                idx = [chs.index(c) for c in ref_chs if c in chs]
                if len(idx) != len(ref_chs):
                    log(f"  skip {sid} s{sess}: channel mismatch")
                    continue
                ap = ap[idx]
            data.setdefault(sid, {})[sess] = ap
    log(f"Loaded {sum(len(v) for v in data.values())} recordings, "
        f"{len(data)} subjects, {len(ref_chs)} channels")

    # S6 - S1 change per subject
    changes, groups = [], []
    for sid, sess_map in data.items():
        if 1 in sess_map and 6 in sess_map:
            changes.append(sess_map[6] - sess_map[1])
            groups.append(GROUP_MAP[meta[sid]["group"]])
    changes = np.array(changes); groups = np.array(groups)
    smr = changes[(groups == "C3_SMR") | (groups == "C4_SMR")]
    sham = changes[groups == "Sham"]
    beta = changes[groups == "C3_Beta"]
    log(f"S6-S1 change scores: SMR n={len(smr)}, Beta n={len(beta)}, Sham n={len(sham)}")

    # build an info for topomaps
    info = mne.create_info(ref_chs, sfreq=1.0, ch_types="eeg")
    info.set_montage(MONTAGE, on_missing="ignore")

    # cluster-permutation: SMR vs Sham on per-channel S6-S1 change
    adjacency, _ = mne.channels.find_ch_adjacency(info, ch_type="eeg")
    T_obs, clusters, cl_p, _ = permutation_cluster_test(
        [smr, sham], adjacency=adjacency, n_permutations=1000,
        threshold=None, tail=0, seed=42, verbose=False, n_jobs=1)
    n_sig = int(np.sum(cl_p < 0.05))
    log(f"\nSMR-vs-Sham spatial cluster test: {len(clusters)} clusters, "
        f"{n_sig} significant (p<0.05)")
    for i, p in enumerate(sorted(cl_p)[:5]):
        log(f"   cluster p = {p:.4f}")
    # which channels are in significant clusters
    sig_ch = set()
    for cl, p in zip(clusters, cl_p):
        if p < 0.05:
            ch_idx = np.where(cl)[0] if cl.dtype == bool else cl[0]
            for ci in np.atleast_1d(ch_idx):
                sig_ch.add(ref_chs[int(ci)])
    if sig_ch:
        log(f"   channels in significant cluster(s): {sorted(sig_ch)}")

    # peak channels of the SMR-minus-Sham difference
    diff = smr.mean(0) - sham.mean(0)
    order = np.argsort(diff)[::-1]
    log("\nTop SMR-minus-Sham alpha-change channels (uV^2):")
    for ci in order[:8]:
        log(f"   {ref_chs[ci]:<5} {diff[ci]:+.2f}")

    # figures: per-group S6-S1 change topomaps + SMR-minus-Sham
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    vlim = np.percentile(np.abs(np.concatenate([smr.mean(0), beta.mean(0),
                                                sham.mean(0), diff])), 98)
    for ax, vals, title in [
        (axes[0], smr.mean(0), f"SMR (n={len(smr)})"),
        (axes[1], beta.mean(0), f"Beta (n={len(beta)})"),
        (axes[2], sham.mean(0), f"Sham (n={len(sham)})"),
        (axes[3], diff, "SMR − Sham")]:
        mne.viz.plot_topomap(vals, info, axes=ax, show=False,
                             vlim=(-vlim, vlim), cmap="RdBu_r", contours=4)
        ax.set_title(f"{title}\nS6−S1 alpha Δ")
    fig.suptitle("Resting eyes-closed alpha change (S6−S1), full scalp", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_topography.png", dpi=150, bbox_inches="tight")
    fig.savefig(OUT / "fig2_topography.pdf", bbox_inches="tight")
    log(f"\nWrote {OUT/'fig2_topography.png'}")

    np.savez(OUT / "topo_change.npz", changes=changes, groups=groups,
             ch_names=np.array(ref_chs))
    (OUT / "topography_results.txt").write_text("\n".join(lines))
    log(f"Wrote {OUT/'topography_results.txt'}")


if __name__ == "__main__":
    main()
