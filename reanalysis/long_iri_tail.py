#!/usr/bin/env python3
"""Long-IRI variant of the band-matched selection probe.

The tail window (1200-1500 ms) is only a valid ongoing-level reference when
the NEXT reward is far enough away that its 500 ms criterion period cannot
overlap the tail. This variant keeps only trials whose next reward arrives
at least MIN_IRI seconds later and reruns the band-matched contrasts.

Interpretation caution (printed with results): in active groups, long-IRI
trials are periods where the participant did not quickly re-meet criterion,
which selects lower post-reward band states and biases the tail DOWNWARD in
active groups. That bias pushes the tail-referenced ERD upward (positive),
which works AGAINST detecting genuine suppression. A negative, reliable
active-vs-sham tail-referenced difference here is therefore conservative
evidence of suppression; a null remains ambiguous.

Run: /Volumes/DevDisk/ERSP/.venv/bin/python long_iri_tail.py
Output: out/long_iri_results.txt, out/long_iri_per_subject.csv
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
ALLBANDS = {"smr": (12.0, 15.0), "beta": (15.0, 18.0)}
WIN = {"base": (-0.1, 0.0), "erd": (0.2, 0.8), "tail": (1.2, 1.5)}
MIN_IRI = 2.1   # seconds: tail ends 1.5 s, next criterion starts IRI-0.5
MIN_TRIALS = 30
OUT = Path(__file__).resolve().parent / "out"

lines: list[str] = []


def log(m: str = "") -> None:
    print(m, flush=True)
    lines.append(m)


def win_power(env2: np.ndarray, times: np.ndarray, w: tuple) -> np.ndarray:
    m = (times >= w[0]) & (times <= w[1])
    return env2[..., m].mean(axis=-1)


def subject_metrics(sid: str, band: tuple) -> tuple[dict | None, int, int]:
    per_sess: dict = {"sel": {}, "erd_tail": {}, "erd_base": {}}
    n_sess = kept_total = all_total = 0
    for sess in SESSIONS:
        fp = ANALYSES / sid / "epochs" / f"{sid}_BFB_{sess}_reward-epo.fif"
        if not fp.is_file():
            continue
        ep = mne.read_epochs(str(fp), preload=False, verbose=False)
        if len(ep) < 2:
            continue
        sf = ep.info["sfreq"]
        samples = ep.events[:, 0].astype(float)
        iri_next = np.diff(samples) / sf
        keep_mask = np.append(iri_next >= MIN_IRI, False)  # drop last trial
        all_total += len(ep)
        if keep_mask.sum() < MIN_TRIALS:
            continue
        ep.load_data()
        ep = ep.pick([c for c in ("C3", "C4") if c in ep.ch_names])
        ep = ep[keep_mask]
        kept_total += len(ep)
        ep.filter(band[0], band[1], verbose=False)
        ep.apply_hilbert(envelope=True)
        env2 = ep.get_data() ** 2
        times = ep.times
        bt = win_power(env2, times, WIN["base"])
        et = win_power(env2, times, WIN["erd"])
        tt = win_power(env2, times, WIN["tail"])
        ratios = {"sel": 10 * np.log10(bt / tt),
                  "erd_tail": 10 * np.log10(et / tt),
                  "erd_base": 10 * np.log10(et / bt)}
        for k, arr in ratios.items():
            vals = arr.mean(axis=0)
            for ci, ch in enumerate(ep.ch_names):
                per_sess[k].setdefault(ch, []).append(vals[ci])
        n_sess += 1
    if n_sess == 0:
        return None, kept_total, all_total
    res = {k: {ch: float(np.mean(v)) for ch, v in d.items()}
           for k, d in per_sess.items()}
    return res, kept_total, all_total


def contrast(name: str, act: list[float], sham: list[float]) -> None:
    if len(act) < 4 or len(sham) < 4:
        log(f"  {name}: insufficient n ({len(act)} vs {len(sham)})")
        return
    tt = pg.ttest(act, sham, correction=False)
    pcol = next(c for c in ("p-val", "p_val", "p") if c in tt.columns)
    g = pg.compute_effsize(act, sham, eftype="hedges")
    log(f"  {name}: active {np.mean(act):+.2f} dB (n={len(act)}) vs sham "
        f"{np.mean(sham):+.2f} dB (n={len(sham)}); g={g:+.2f}, "
        f"p={float(tt[pcol].iloc[0]):.4f}")


def main() -> None:
    subjects = [s for s in json.load(open(STUDY_JSON))
                if not s.get("excluded", False)]
    rows, kept_frac = [], []
    for s in subjects:
        sid, grp = s["subject_id"], s["group"]
        bands = ("smr", "beta") if grp == "sham" else (
            ("beta",) if grp == "c3_beta" else ("smr",))
        for bname in bands:
            res, kept, total = subject_metrics(sid, ALLBANDS[bname])
            if res is None:
                continue
            if bname == bands[0]:
                kept_frac.append(kept / total if total else 0)
            for ch in ("C3", "C4"):
                if ch not in res["sel"]:
                    continue
                rows.append({"subject": sid, "group": grp, "band": bname,
                             "channel": ch,
                             "sel_elev_db": res["sel"][ch],
                             "erd_tail_db": res["erd_tail"][ch],
                             "erd_base_db": res["erd_base"][ch]})
        print(f"  done {sid} ({grp})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "long_iri_per_subject.csv", index=False)
    log(f"LONG-IRI BAND-MATCHED PROBE (next reward >= {MIN_IRI} s away; "
        f"sessions kept only with >= {MIN_TRIALS} qualifying trials)")
    log(f"mean fraction of trials retained: {np.mean(kept_frac):.2f}")
    log()

    def sel(grp, bn, ch, col):
        m = (df.group == grp) & (df.band == bn) & (df.channel == ch)
        return df[m][col].tolist()

    matched = [("c3_smr", "smr", "C3"), ("c3_beta", "beta", "C3"),
               ("c4_smr", "smr", "C4")]
    for col, label in (("sel_elev_db", "selection elevation"),
                       ("erd_tail_db", "tail-referenced ERD (clean tail)"),
                       ("erd_base_db", "baseline-referenced ERD (sanity)")):
        log(f"Band-matched contrasts, {label}:")
        for grp, bn, ch in matched:
            contrast(f"{grp} vs sham ({bn} band, {ch})",
                     sel(grp, bn, ch, col), sel("sham", bn, ch, col))
        log()
    log("Caution: long-IRI conditioning selects lower post-reward band")
    log("states in active groups, biasing the tail downward and the")
    log("tail-referenced ERD upward. Negative reliable differences here are")
    log("conservative evidence of suppression; nulls remain ambiguous. The")
    log("matched pseudo-event control on continuous data stays definitive.")
    (OUT / "long_iri_results.txt").write_text("\n".join(lines) + "\n")
    log(f"\nwrote {OUT / 'long_iri_results.txt'}")


if __name__ == "__main__":
    main()
