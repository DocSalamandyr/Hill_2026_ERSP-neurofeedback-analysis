#!/usr/bin/env python3
"""Reward-locked eLORETA source replication (spec 03) at ico-5 / 1000 perms.

Tests the ERSP paper's flagship circuit-depth claim: is there a source-level
SMR-vs-Beta difference in reward-band activity during training? The V3 dive found
a single preliminary cluster (SMR band, depth=0.8, p=0.02) at ico-4/100 perms,
spanning ~95% of the right hemisphere — too coarse to trust. This re-runs it
properly: ico-5 source space, 1000 permutations, full-pool noise covariance.

Decision rule (pre-committed): survives at p<0.01 AND spatially plausible (not
whole-hemisphere) AND SMR-specific (deeper for SMR than Beta) -> seed of a source
companion paper. Otherwise the circuit-depth claim stays sensor-level only.

Memory-light: subjects processed one at a time for both the noise covariance and
the per-subject source power. Cores capped via env (run with OMP_NUM_THREADS=2
and NJOBS small). Reads cached reward epochs read-only from DevDisk.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ERSP_ROOT = Path("/Users/andrew/development/research/ACTIVE/ERSP")
sys.path.insert(0, str(ERSP_ROOT))

import mne
from mne.minimum_norm import apply_inverse, make_inverse_operator
from mne.stats import permutation_cluster_test
from tools.source import FSAVERAGE_DIR, CONDUCTIVITIES

mne.set_log_level("ERROR")

STUDY_JSON = ERSP_ROOT / "data" / "study.json"
ANALYSES_ROOT = Path("/Volumes/DevDisk/ERSP/Analyses/minimal")
SESSIONS = (1, 3, 5)
SMR_BAND = (12.0, 15.0)
BETA_BAND = (15.0, 18.0)
REWARD_WIN = (0.2, 0.8)
ICO = "ico5"
N_PERM = 1000
NJOBS = 3
LAMBDA2 = 1.0 / 9.0
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
SUBJECTS_DIR = str(Path(FSAVERAGE_DIR).parent)

lines = []
def log(m=""):
    print(m, flush=True); lines.append(m)
    (OUT / "reward_eloreta_results.txt").write_text("\n".join(lines))


def groups():
    recs = json.load(open(STUDY_JSON))
    smr = [r["subject_id"] for r in recs
           if r["group"] in ("c3_smr", "c4_smr") and not r["excluded"]]
    beta = [r["subject_id"] for r in recs if r["group"] == "c3_beta" and not r["excluded"]]
    return sorted(smr), sorted(beta)


def epath(sid, sess):
    return ANALYSES_ROOT / sid / "epochs" / f"{sid}_BFB_{sess}_reward-epo.fif"


def load_evoked_and_cov(sid, common):
    """Return (evoked, baseline_cov_matrix, nfree) pooling a subject's sessions."""
    evs, base_blocks = [], []
    for sess in SESSIONS:
        fp = epath(sid, sess)
        if not fp.is_file():
            continue
        ep = mne.read_epochs(str(fp), preload=True, verbose=False)
        if len(ep) == 0:
            continue
        ep.pick("eeg")
        if common is not None:
            ep.pick(common).reorder_channels(common)
        ep.set_eeg_reference("average", projection=True, verbose=False)
        evs.append(ep.average())
        bl = ep.copy().crop(ep.times[0], 0.0).get_data()   # baseline trials
        base_blocks.append(bl.transpose(1, 0, 2).reshape(bl.shape[1], -1))
    if not evs:
        return None, None, 0
    evoked = mne.combine_evoked(evs, weights="nave")
    base = np.concatenate(base_blocks, axis=1)             # (n_ch, n_samples)
    base = base - base.mean(axis=1, keepdims=True)
    cov = base @ base.T
    return evoked, cov, base.shape[1]


def common_channels(subs):
    sets, ref = [], None
    for sid in subs:
        for sess in SESSIONS:
            fp = epath(sid, sess)
            if not fp.is_file():
                continue
            ep = mne.read_epochs(str(fp), preload=False, verbose=False)
            picks = mne.pick_types(ep.info, eeg=True)
            names = [ep.ch_names[i] for i in picks]
            sets.append(set(names))
            if ref is None:
                ref = names
            break
    common = set.intersection(*sets)
    return [c for c in ref if c in common]


def source_power(evoked, inv, band):
    ev = evoked.copy().filter(band[0], band[1], verbose=False)
    stc = apply_inverse(ev, inv, lambda2=LAMBDA2, method="eLORETA",
                        pick_ori=None, verbose=False)
    stc.crop(*REWARD_WIN)
    return np.mean(stc.data ** 2, axis=1)        # per-vertex power


def _cluster_verts(c):
    """Vertex indices in a cluster, robust to tuple/boolean/array formats."""
    if isinstance(c, tuple):
        c = c[0]
    c = np.asarray(c).ravel()
    if c.dtype == bool:
        return np.where(c)[0]
    return np.unique(c)


def run_cluster(smr_mat, beta_mat, adjacency, n_perm, label):
    T, clusters, cl_p, _ = permutation_cluster_test(
        [smr_mat, beta_mat], adjacency=adjacency, n_permutations=n_perm,
        threshold=None, tail=0, seed=42, n_jobs=NJOBS, verbose=False)
    n_sig = int(np.sum(cl_p < 0.05))
    minp = float(min(cl_p)) if len(cl_p) else float("nan")
    biggest = max((len(_cluster_verts(c)) for c in clusters), default=0)
    log(f"  [{label}] {len(clusters)} clusters, {n_sig} sig (p<.05), "
        f"min p={minp:.4f}, largest cluster={biggest} verts")
    return clusters, cl_p, T


def main():
    t0 = time.time()
    log("=" * 66)
    log("REWARD-LOCKED eLORETA SOURCE REPLICATION (spec 03)")
    log(f"{ICO} | {N_PERM} perms | full-pool noise cov | SMR={SMR_BAND} Beta={BETA_BAND}")
    log("=" * 66)
    smr_subs, beta_subs = groups()
    common = common_channels(smr_subs + beta_subs)
    log(f"SMR n={len(smr_subs)} Beta n={len(beta_subs)} | {len(common)} channels")

    # forward model (once)
    log("\nBuilding source space + BEM + forward (ico5) ...")
    src = mne.setup_source_space("fsaverage", spacing=ICO,
                                 subjects_dir=SUBJECTS_DIR, add_dist=False, verbose=False)
    bem = mne.make_bem_solution(
        mne.make_bem_model("fsaverage", conductivity=CONDUCTIVITIES,
                           subjects_dir=SUBJECTS_DIR, verbose=False), verbose=False)
    n_src = sum(len(h["vertno"]) for h in src)
    log(f"  source space: {n_src} vertices")

    # pass 1: per-subject evoked + pooled noise cov (one subject at a time)
    log("\nLoading evokeds + accumulating full-pool noise covariance ...")
    cov_sum = None; cov_n = 0; info = None
    evk = {}
    for sid in smr_subs + beta_subs:
        evoked, cov, nfree = load_evoked_and_cov(sid, common)
        if evoked is None:
            log(f"  {sid}: no data"); continue
        evk[sid] = evoked
        cov_sum = cov if cov_sum is None else cov_sum + cov
        cov_n += nfree
        if info is None:
            info = evoked.info
    noise_cov = mne.Covariance(cov_sum / (cov_n - 1), info["ch_names"],
                               info["bads"], info["projs"], nfree=cov_n)
    log(f"  pooled noise cov from {cov_n} baseline samples, {len(evk)} subjects")

    fwd = mne.make_forward_solution(info, trans="fsaverage", src=src, bem=bem,
                                    eeg=True, meg=False, verbose=False)
    adjacency = mne.spatial_src_adjacency(fwd["src"])

    # pass 2: per-subject source power, two depths, two bands
    for depth in (0.8, 0.0):
        log(f"\n--- depth weighting = {depth} ---")
        inv = make_inverse_operator(info, fwd, noise_cov, loose=0.2,
                                    depth=depth, verbose=False)
        for band, bname in ((SMR_BAND, "SMR"), (BETA_BAND, "Beta")):
            smr_mat = np.array([source_power(evk[s], inv, band)
                                for s in smr_subs if s in evk])
            beta_mat = np.array([source_power(evk[s], inv, band)
                                 for s in beta_subs if s in evk])
            nperm = N_PERM if (bname == "SMR" and depth == 0.8) else 500
            clusters, cl_p, T = run_cluster(smr_mat, beta_mat, adjacency,
                                            nperm, f"{bname} band, depth {depth}")
            # anatomy of any cluster with p<0.10
            if depth == 0.8 and bname == "SMR":
                labels = mne.read_labels_from_annot("fsaverage", "aparc",
                                                    subjects_dir=SUBJECTS_DIR, verbose=False)
                vphl = [h["vertno"] for h in fwd["src"]]
                for cl, p in zip(clusters, cl_p):
                    if p < 0.10:
                        idx = _cluster_verts(cl)
                        log(f"     cluster p={p:.4f}: {len(idx)} vertices "
                            f"({100*len(idx)/n_src:.0f}% of source space)")

    log(f"\nTotal runtime {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
