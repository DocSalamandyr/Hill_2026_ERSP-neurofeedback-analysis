#!/usr/bin/env python3
"""Added analyses for the standalone SMR resting-alpha consolidation paper.

These are the analyses that justify a standalone paper beyond what Hill 2026a
already reports (which gives the C3/C4 fixed-band growth curve). New here:

  1. IAF-ANCHORED growth curve — re-run the consolidation LME on each subject's
     individualized alpha band (IAF +/- 2 Hz) instead of a fixed 8-13 Hz band.
     Resolves the main paper's stated "IAF not yet extracted" limitation and
     tests whether consolidation survives individualization.
  2. INDIVIDUAL TRAJECTORIES / responder analysis — per-subject S1..S6 EC-alpha
     trajectories; what fraction of each group accumulates vs. shows a single
     S6 jump. Directly addresses the "accumulation vs. delayed jump" caveat.
  3. IAF AS OUTCOME — does IAF itself shift with group x session? (secondary).

Data (all precomputed, light): resting PSD h5 files (C3/C4 only) +
processing_summary.csv (per-subject IAF). Eyes-closed pre-session (ECPRE) is the
consolidation measure, matching the main paper. Read-only from DevDisk; writes
only under cauldron/.

Run with the project venv:
  /Volumes/DevDisk/ERSP/.venv/bin/python alpha_consolidation.py
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import h5py
import statsmodels.formula.api as smf

DEV = Path("/Volumes/DevDisk/ERSP")
STUDY_JSON = Path("/Users/andrew/development/research/ACTIVE/ERSP/data/study.json")
SUMMARY = DEV / "resting-analysis/derivatives/processing_summary.csv"
PIPELINE = "minimal"                       # paper's primary pipeline
PSD_DIR = DEV / "Derivatives" / PIPELINE
COND = "ECPRE"                             # eyes-closed, pre-session
SESSIONS = (1, 3, 5, 6)
ALPHA_FIXED = (8.0, 13.0)
IAF_HALF = 2.0
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

GROUP_MAP = {"c3_smr": "C3_SMR", "c4_smr": "C4_SMR",
             "c3_beta": "C3_Beta", "sham": "Sham"}

lines: list[str] = []
def log(m=""):
    print(m, flush=True)
    lines.append(m)


def load_groups():
    recs = json.load(open(STUDY_JSON))
    return {r["subject_id"]: GROUP_MAP[r["group"]] for r in recs if not r["excluded"]}


def psd_path(sid, sess):
    return PSD_DIR / sid / "resting" / f"{sid}_{COND}_{sess}_psd.h5"


def band_power(freqs, psd_row, lo, hi):
    """Integrate one channel's PSD over [lo, hi). psd in V^2/Hz -> uV^2."""
    res = freqs[1] - freqs[0]
    mask = (freqs >= lo) & (freqs < hi)
    return float(psd_row[mask].sum() * res) * 1e12


def build_table(groups, iaf_lookup):
    rows = []
    for sid, grp in groups.items():
        for sess in SESSIONS:
            fp = psd_path(sid, sess)
            if not fp.is_file():
                continue
            with h5py.File(fp, "r") as f:
                freqs = f["freqs"][:]
                psd = f["psd"][:]            # (2, n_freqs) = C3, C4
                chs = [c.decode() if isinstance(c, bytes) else str(c)
                       for c in f.attrs["channel_names"]]
            if psd.ndim < 2 or psd.shape[0] == 0:
                continue                     # empty/failed PSD for this session
            idx = {c: i for i, c in enumerate(chs) if i < psd.shape[0]}
            iaf = iaf_lookup.get((sid, sess), np.nan)
            row = {"subject": sid, "group": grp, "session": sess, "iaf": iaf}
            for ch in ("C3", "C4"):
                if ch not in idx:
                    continue
                pr = psd[idx[ch]]
                row[f"alpha_fixed_{ch}"] = band_power(freqs, pr, *ALPHA_FIXED)
                if np.isfinite(iaf):
                    row[f"alpha_iaf_{ch}"] = band_power(
                        freqs, pr, iaf - IAF_HALF, iaf + IAF_HALF)
                else:
                    row[f"alpha_iaf_{ch}"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def growth_lme(df, ycol, label):
    """alpha ~ C(group, ref=Sham) * session + (1|subject); report group:session."""
    d = df[["subject", "group", "session", ycol]].dropna().copy()
    d = d.rename(columns={ycol: "y"})
    d["group"] = pd.Categorical(d["group"],
                                categories=["Sham", "C3_SMR", "C4_SMR", "C3_Beta"])
    m = smf.mixedlm("y ~ C(group, Treatment('Sham')) * session", d,
                    groups=d["subject"]).fit(reml=False, method="lbfgs")
    log(f"\n[{label}]  n_obs={int(m.nobs)}  n_subj={d.subject.nunique()}")
    for term in m.params.index:
        if ":session" in term and "group" in term:
            g = term.split("T.")[1].split("]")[0]
            log(f"   {g:<8} x Session  beta={m.params[term]:+.3f}  "
                f"p={m.pvalues[term]:.4f}")
    return m


def change_scores(df, ycol, label):
    log(f"\n[{label}] S6 - S1 change vs Sham (Cohen's d):")
    piv = df.pivot_table(index=["subject", "group"], columns="session",
                         values=ycol).reset_index()
    if not {1, 6}.issubset(piv.columns):
        log("   (missing S1 or S6)"); return
    piv["chg"] = piv[6] - piv[1]
    piv = piv.dropna(subset=["chg"])
    sham = piv.loc[piv.group == "Sham", "chg"].values
    for g in ("C3_SMR", "C4_SMR", "C3_Beta"):
        v = piv.loc[piv.group == g, "chg"].values
        if len(v) < 2:
            continue
        psd = np.sqrt(((len(v) - 1) * v.std(ddof=1) ** 2 +
                       (len(sham) - 1) * sham.std(ddof=1) ** 2) /
                      (len(v) + len(sham) - 2))
        d = (v.mean() - sham.mean()) / psd if psd > 0 else np.nan
        log(f"   {g:<8} mean_chg={v.mean():+.2f} (n={len(v)})  d={d:+.2f}")


def trajectories(df, ycol, label):
    log(f"\n[{label}] individual trajectories & responder analysis (C3):")
    for g in ("C3_SMR", "C4_SMR", "C3_Beta", "Sham"):
        sub = df[df.group == g]
        means = [sub[sub.session == s][ycol].mean() for s in SESSIONS]
        log(f"   {g:<8} S1/S3/S5/S6 = " +
            " / ".join(f"{m:.2f}" if np.isfinite(m) else "NA" for m in means))
        # responder = positive OLS slope across that subject's sessions
        resp = tot = 0
        for sid, sd in sub.groupby("subject"):
            sd = sd.dropna(subset=[ycol])
            if len(sd) < 3:
                continue
            tot += 1
            slope = np.polyfit(sd.session, sd[ycol], 1)[0]
            resp += slope > 0
        log(f"            responders (positive slope): {resp}/{tot}")


def main():
    groups = load_groups()
    summ = pd.read_csv(SUMMARY, dtype={"subject": str})
    iaf_lookup = {(r.subject, int(r.session)): r.iaf_hz
                  for r in summ[summ.condition == COND].itertuples()}
    log("=" * 68)
    log("SMR RESTING-ALPHA CONSOLIDATION — added analyses (standalone paper)")
    log(f"Pipeline={PIPELINE}  Condition={COND}  alpha_fixed={ALPHA_FIXED}  "
        f"IAF band=IAF+/-{IAF_HALF}Hz")
    log("=" * 68)

    df = build_table(groups, iaf_lookup)
    log(f"Rows: {len(df)}  subjects: {df.subject.nunique()}  "
        f"by group: {df.groupby('group').subject.nunique().to_dict()}")
    df.to_csv(OUT / "alpha_table.csv", index=False)

    # 0. IAF descriptive + IAF as outcome
    log("\n[IAF] mean IAF (Hz) by group (ECPRE, all sessions):")
    for g, gd in df.groupby("group"):
        log(f"   {g:<8} {gd.iaf.mean():.2f} Hz (SD {gd.iaf.std():.2f})")
    growth_lme(df, "iaf", "IAF-as-outcome  (iaf ~ group*session)")

    # 1. Fixed-band growth curve (reproduces/validates main paper) at C3 & C4
    for ch in ("C3", "C4"):
        growth_lme(df, f"alpha_fixed_{ch}", f"FIXED 8-13Hz alpha @ {ch}")
        change_scores(df, f"alpha_fixed_{ch}", f"FIXED 8-13Hz alpha @ {ch}")

    # 2. IAF-anchored growth curve (NEW robustness) at C3 & C4
    for ch in ("C3", "C4"):
        growth_lme(df, f"alpha_iaf_{ch}", f"IAF-ANCHORED alpha @ {ch}")
        change_scores(df, f"alpha_iaf_{ch}", f"IAF-ANCHORED alpha @ {ch}")

    # 3. Trajectories / responders (C3, fixed band)
    trajectories(df, "alpha_fixed_C3", "FIXED 8-13Hz alpha @ C3")

    (OUT / "results.txt").write_text("\n".join(lines))
    log(f"\nWrote {OUT/'results.txt'} and {OUT/'alpha_table.csv'}")


if __name__ == "__main__":
    main()
