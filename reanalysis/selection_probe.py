#!/usr/bin/env python3
"""Threshold-selection probe for the reward-locked ERD (audit final-gate item 1).

Question: how much of the reward-band ERD could be regression to the mean
from conditioning on 500 ms of above-threshold band power before reward?

Approach, using only the existing reward-locked epochs (-500 to +1500 ms):
the late tail (1200-1500 ms) is the one in-epoch window not inside the
selection period, so it estimates the ongoing band-power level.
  sel_elev_db = 10*log10(baseline / tail): how elevated the -100..0 ms
      reference is relative to ongoing level. Selection predicts active >>
      sham here.
  erd_tail_db = 10*log10(erd_window / tail): the ERD re-referenced to the
      ongoing level. Pure regression to the mean predicts about 0 in active
      groups; genuine post-reward suppression below the ongoing level stays
      negative.
  erd_base_db = 10*log10(erd_window / baseline): sanity replication of the
      pipeline-style baseline-referenced ERD.

Caveats (printed with results): the tail can contain the next reward's
criterion period (median inter-reward interval about 2.0 s), which would
bias the tail upward in active groups and push erd_tail_db negative; this
probe informs but does not replace a matched pseudo-event control.

Run: /Volumes/DevDisk/ERSP/.venv/bin/python selection_probe.py
Output: out/results.txt, out/per_subject.csv
"""
from __future__ import annotations
import json
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pingouin as pg

mne.set_log_level("ERROR")

ANALYSES = Path("/Volumes/DevDisk/ERSP/Analyses/minimal")
ERSP_ROOT = Path("/Users/andrew/development/research/.claude/worktrees/"
                 "upbeat-napier-fbaa84/ACTIVE/ERSP")
STUDY_JSON = ERSP_ROOT / "data" / "study.json"
SESSIONS = (1, 3, 5, 6)
BANDS = {"c3_smr": (12.0, 15.0), "c4_smr": (12.0, 15.0),
         "c3_beta": (15.0, 18.0), "sham": (12.0, 15.0)}
TRAINED = {"c3_smr": "C3", "c4_smr": "C4", "c3_beta": "C3", "sham": "C3"}
WIN = {"base": (-0.1, 0.0), "erd": (0.2, 0.8), "tail": (1.2, 1.5)}
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

lines: list[str] = []


def log(m: str = "") -> None:
    print(m, flush=True)
    lines.append(m)


def win_power(env2: np.ndarray, times: np.ndarray, w: tuple) -> np.ndarray:
    m = (times >= w[0]) & (times <= w[1])
    return env2[..., m].mean(axis=-1)


def subject_windows(sid: str, band: tuple) -> dict | None:
    per_sess = {"sel": {}, "erd_tail": {}, "erd_base": {}}
    n_sess = 0
    for sess in SESSIONS:
        fp = ANALYSES / sid / "epochs" / f"{sid}_BFB_{sess}_reward-epo.fif"
        if not fp.is_file():
            continue
        ep = mne.read_epochs(str(fp), preload=False, verbose=False)
        if len(ep) == 0:
            continue
        keep = [c for c in ("C3", "C4") if c in ep.ch_names]
        if not keep:
            continue
        ep.load_data()
        ep = ep.pick(keep)
        ep.filter(band[0], band[1], verbose=False)
        ep.apply_hilbert(envelope=True)
        env2 = ep.get_data() ** 2          # (trials, ch, time)
        times = ep.times
        # per-trial window powers, then per-trial dB ratios, then the mean
        # of per-trial dB values: this mirrors the pipeline's
        # single-trial-normalized estimator (mean of logs, not log of
        # means), which is the probe's positive-control requirement
        bt = win_power(env2, times, WIN["base"])   # (trials, ch)
        et = win_power(env2, times, WIN["erd"])
        tt = win_power(env2, times, WIN["tail"])
        ratios = {
            "sel": 10 * np.log10(bt / tt),
            "erd_tail": 10 * np.log10(et / tt),
            "erd_base": 10 * np.log10(et / bt),
        }
        for wname, arr in ratios.items():
            vals = arr.mean(axis=0)                # per channel
            for ci, ch in enumerate(ep.ch_names):
                per_sess[wname].setdefault(ch, []).append(vals[ci])
        n_sess += 1
    if n_sess == 0:
        return None
    return {w: {ch: float(np.mean(v)) for ch, v in d.items()}
            for w, d in per_sess.items()}


def contrast(name: str, act: list[float], sham: list[float]) -> None:
    tt = pg.ttest(act, sham, correction=False)
    pcol = next(c for c in ("p-val", "p_val", "p") if c in tt.columns)
    g = pg.compute_effsize(act, sham, eftype="hedges")
    log(f"  {name}: active {np.mean(act):+.2f} dB (n={len(act)}) vs sham "
        f"{np.mean(sham):+.2f} dB (n={len(sham)}); g={g:+.2f}, "
        f"p={float(tt[pcol].iloc[0]):.4f}")


def main() -> None:
    subjects = [s for s in json.load(open(STUDY_JSON))
                if not s.get("excluded", False)]
    ALLBANDS = {"smr": (12.0, 15.0), "beta": (15.0, 18.0)}
    rows = []
    for s in subjects:
        sid, grp = s["subject_id"], s["group"]
        # sham is computed in BOTH bands so every active-vs-sham contrast
        # can be band-matched (audit correction: comparing the Beta group
        # in 15-18 Hz against sham in 12-15 Hz conflates band dynamics
        # with group effects)
        bands = ("smr", "beta") if grp == "sham" else (
            ("beta",) if grp == "c3_beta" else ("smr",))
        for bname in bands:
            res = subject_windows(sid, ALLBANDS[bname])
            if res is None:
                continue
            for ch in ("C3", "C4"):
                if ch not in res["sel"]:
                    continue
                rows.append({
                    "subject": sid, "group": grp, "band": bname,
                    "channel": ch,
                    "sel_elev_db": res["sel"][ch],
                    "erd_tail_db": res["erd_tail"][ch],
                    "erd_base_db": res["erd_base"][ch],
                })
        print(f"  done {sid} ({grp})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_subject.csv", index=False)

    log("THRESHOLD-SELECTION PROBE v3, BAND-MATCHED (windows: base -100..0, "
        "erd 200..800, tail 1200..1500 ms)")
    log("Every contrast compares active and sham in the SAME band at the "
        "SAME channel.")
    log(f"rows: {len(df)}")
    log()
    log("Group x band x channel means (dB):")
    for (grp, bn, ch), sub in df.groupby(["group", "band", "channel"]):
        log(f"  {grp:8s} {bn:4s} {ch}: sel_elev={sub.sel_elev_db.mean():+.2f}"
            f"  erd_tail={sub.erd_tail_db.mean():+.2f}"
            f"  erd_base={sub.erd_base_db.mean():+.2f}  (n={len(sub)})")
    log()

    def sel(grp, bn, ch, col):
        m = (df.group == grp) & (df.band == bn) & (df.channel == ch)
        return df[m][col].tolist()

    matched = [("c3_smr", "smr", "C3"), ("c3_beta", "beta", "C3"),
               ("c4_smr", "smr", "C4")]
    for col, label in (("erd_base_db", "baseline-referenced ERD (sanity)"),
                       ("sel_elev_db", "selection elevation"),
                       ("erd_tail_db", "tail-referenced ERD")):
        log(f"Band-matched contrasts, {label}:")
        for grp, bn, ch in matched:
            contrast(f"{grp} vs sham ({bn} band, {ch})",
                     sel(grp, bn, ch, col), sel("sham", bn, ch, col))
        log()
    log()
    log("Reading guide: a positive active-vs-sham selection elevation")
    log("confirms and quantifies the biased reference. If the")
    log("tail-referenced ERD contrast stays negative and reliable, the")
    log("post-reward suppression goes below the ongoing level and is not")
    log("explained by regression to the mean alone. Caveat: the tail can")
    log("contain the next reward's criterion period (median IRI about 2 s),")
    log("biasing it upward in active groups; a matched pseudo-event control")
    log("on the raw recordings remains the definitive test.")
    (OUT / "results.txt").write_text("\n".join(lines) + "\n")
    log(f"\nwrote {OUT / 'results.txt'}")


if __name__ == "__main__":
    main()
