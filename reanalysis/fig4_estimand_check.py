#!/usr/bin/env python3
"""Figure 4 estimand check (audit blocker ERSP-A001).

The shipped Figure 4 pipeline (scripts/pipeline.py, figure stage) correlates
C3 ERD for all arms against SMR-band (12-15 Hz) resting change averaged over
C3 and C4, while the manuscript narrates trained-site ERD predicting
eyes-closed resting alpha change. This script computes the correlation under
every candidate definition so the author can decide: fix the figure to match
the words, or relabel the words to match the figure.

Variants (active subjects only; ERD = mean of scalar/primary_erd_{ch} across
sessions 1, 3, 5, 6; resting delta = ECPRE session 6 minus session 1):
  A  original code:   ERD at C3 for all arms; SMR-band delta, mean of C3+C4
  B  as stated:       ERD at trained site; alpha delta at trained channel
  C  as stated (C3):  ERD at trained site; alpha delta at C3
  D  minimal fix:     ERD at C3 for all arms; alpha delta at C3

For each: pooled Pearson r / R^2 / p / n, Spearman rho, per-group r, and a
group-mean-centered pooled r (both variables centered within group) to show
how much of the pooled correlation is between-group structure.

Sign note: ERD is negative dB (more negative = stronger desynchronization).
On signed values, "stronger ERD goes with larger resting increase" is a
NEGATIVE r. A positive pooled r means the opposite direction.

Run: /Volumes/DevDisk/ERSP/.venv/bin/python fig4_estimand_check.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import stats as spstats

HERE = Path(__file__).resolve().parent
ERSP_ROOT = Path("/Users/andrew/development/research/.claude/worktrees/"
                 "upbeat-napier-fbaa84/ACTIVE/ERSP")
sys.path.insert(0, str(ERSP_ROOT))
from tools.resting import load_psd  # noqa: E402

DERIV = Path("/Volumes/DevDisk/ERSP/Derivatives/minimal")
STUDY_JSON = ERSP_ROOT / "data" / "study.json"
SESSIONS = (1, 3, 5, 6)
TRAINED = {"c3_smr": "C3", "c3_beta": "C3", "c4_smr": "C4"}
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

lines: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    lines.append(msg)


def erd_mean(sid: str, ch: str) -> float | None:
    vals = []
    for sess in SESSIONS:
        p = DERIV / sid / "ersp" / f"{sid}_BFB_{sess}_ersp.h5"
        if not p.is_file():
            continue
        with h5py.File(p, "r") as hf:
            key = f"scalar/primary_erd_{ch}"
            if key in hf.attrs:
                vals.append(float(hf.attrs[key]))
    return float(np.mean(vals)) if vals else None


def resting_delta(sid: str, band: str, chans: tuple[str, ...]) -> float | None:
    deltas = []
    for ch in chans:
        vals = {}
        for sess in (1, 6):
            p = DERIV / sid / "resting" / f"{sid}_ECPRE_{sess}_psd.h5"
            if not p.is_file():
                return None
            bp = load_psd(p).band_power
            v = bp.get(band, {}).get(ch)
            if v is None:
                return None
            vals[sess] = v
        deltas.append(vals[6] - vals[1])
    return float(np.mean(deltas)) if deltas else None


def report(name: str, df: pd.DataFrame) -> None:
    log(f"\n[{name}]  n={len(df)}")
    if len(df) < 5:
        log("  too few subjects")
        return
    r, p = spstats.pearsonr(df["erd"], df["delta"])
    rho, sp = spstats.spearmanr(df["erd"], df["delta"])
    log(f"  pooled Pearson r={r:+.3f}  R^2={r**2:.3f}  p={p:.4f}")
    log(f"  pooled Spearman rho={rho:+.3f}  p={sp:.4f}")
    cent = df.copy()
    for col in ("erd", "delta"):
        cent[col] = cent[col] - cent.groupby("group")[col].transform("mean")
    rc, pc = spstats.pearsonr(cent["erd"], cent["delta"])
    log(f"  group-mean-centered r={rc:+.3f}  p={pc:.4f}")
    for grp, sub in df.groupby("group"):
        if len(sub) >= 4:
            rg, pg = spstats.pearsonr(sub["erd"], sub["delta"])
            log(f"    {grp:8s} n={len(sub)}  r={rg:+.3f}  p={pg:.4f}")


def main() -> None:
    subjects = [s for s in json.load(open(STUDY_JSON))
                if not s.get("excluded", False) and s["group"] in TRAINED]
    log("FIGURE 4 ESTIMAND CHECK  (ECPRE S6 minus S1; ERD mean of "
        "sessions 1,3,5,6)")
    log(f"active subjects considered: {len(subjects)}")
    log("sign note: ERD is negative dB; stronger-ERD-goes-with-larger-"
        "increase is r < 0 on signed values")

    rows = []
    for s in subjects:
        sid, grp = s["subject_id"], s["group"]
        t = TRAINED[grp]
        rows.append({
            "subject": sid, "group": grp,
            "erd_C3": erd_mean(sid, "C3"),
            "erd_trained": erd_mean(sid, t),
            "smr_c3c4": resting_delta(sid, "smr", ("C3", "C4")),
            "alpha_trained": resting_delta(sid, "alpha", (t,)),
            "alpha_C3": resting_delta(sid, "alpha", ("C3",)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_subject_values.csv", index=False)
    log(f"per-subject table: {OUT / 'per_subject_values.csv'}")

    variants = [
        ("A original code: C3 ERD vs SMR-band delta mean(C3,C4)",
         "erd_C3", "smr_c3c4"),
        ("B as stated: trained-site ERD vs alpha delta at trained channel",
         "erd_trained", "alpha_trained"),
        ("C as stated, C3 outcome: trained-site ERD vs alpha delta at C3",
         "erd_trained", "alpha_C3"),
        ("D minimal fix: C3 ERD vs alpha delta at C3",
         "erd_C3", "alpha_C3"),
    ]
    for name, xcol, ycol in variants:
        sub = df[["subject", "group", xcol, ycol]].dropna()
        sub = sub.rename(columns={xcol: "erd", ycol: "delta"})
        report(name, sub)

    (OUT / "results.txt").write_text("\n".join(lines) + "\n")
    log(f"\nwrote {OUT / 'results.txt'}")


if __name__ == "__main__":
    main()
