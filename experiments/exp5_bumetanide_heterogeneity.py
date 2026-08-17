"""Experiment 5 -- Why the bumetanide trials were mixed: a timing/heterogeneity account.

The NKCC1 antagonist bumetanide (which restores the KCC2/GABA switch) has given
famously *mixed* results in autism trials. This experiment offers a computational
explanation using the exp-4 rescue machinery, over a heterogeneous cohort.

We model a course of treatment as transiently **restoring the typical
developmental switch** (mature E_GABA + the functional inhibition that gates the
critical period) for a limited span of ages, and read out the adult map. Two
things then matter:

* **Timing beats everything.** Rescue only works while the *age-locked
  structural brake* is still open (an early-developmental window). Dosing at the
  chronological ages most bumetanide trials actually used (toddlers ->
  adolescents) lands **past** that window and is predicted to do essentially
  nothing -- for every patient.
* **Severity sets the ceiling.** More severe KCC2 delays start lower and, even
  with optimally-timed treatment, recover less -- a residual deficit.

A trial that enrols a mix of severities and doses at a single (late) chronological
age therefore averages a small, noisy effect -- the mixed-trial signature. Panels:

* **A** -- adult map recovery over (delay severity x rescue onset): efficacy is
  concentrated in an early band and collapses at the late "trial dosing" ages
  (dashed line) for the whole cohort.
* **B** -- optimally-timed early intervention vs trial-age dosing, across
  severity: early works (declining with severity); late fails for everyone.
* **C** -- **duration is not the fix**: a long but late course does nothing; a
  short, correctly-timed one rescues.

Run:  python experiments/exp5_bumetanide_heterogeneity.py
"""

from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch.developmental import DevelopmentalSchedule
from gabaswitch import plotting as P
from _common import FIGDIR, grounding, run_phenotype

WIDTH = 25.0                                    # standard rescue-course length (weeks)
DELAYS = [20.0, 35.0, 50.0, 65.0]               # patient heterogeneity (mild -> severe)
ONSETS = np.unique(np.round(np.geomspace(20, 300, 8)))
T_EARLY = 30.0                                  # a fixed *early* dosing protocol
TRIAL_ONSET = 150.0                             # ~2 yr postnatal: a typical trial dosing age


def rescue_dev_fn(patient_delay, onset, width=WIDTH):
    """Treatment restores the typical switch inside [onset, onset+width]."""
    g = grounding()
    delayed = DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=patient_delay)
    rescued = DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=0.0)

    def f(pcw):
        return rescued.state_at(pcw) if onset <= pcw < onset + width \
            else delayed.state_at(pcw)
    return f


def adult_sel(patient_delay, onset=None, width=WIDTH):
    if onset is None:
        h = run_phenotype("asd_kcc2_delay", kcc2_delay_weeks=patient_delay)
    else:
        h = run_phenotype("asd_kcc2_delay", kcc2_delay_weeks=patient_delay,
                          dev_fn=rescue_dev_fn(patient_delay, onset, width),
                          dev_fn_tag=f"b5_d{patient_delay:.0f}_o{onset:.0f}_w{width:.0f}")
    return float(np.nanmean(h["mean_selectivity"][-3:]))


def main():
    P.setup_style()
    ceil = float(np.nanmean(run_phenotype("typical")["mean_selectivity"][-3:]))
    baseline = {d: adult_sel(d, None) for d in DELAYS}

    def recovered(d, sel):
        denom = ceil - baseline[d]
        return float(np.clip((sel - baseline[d]) / denom, 0.0, 1.0)) if denom > 1e-6 else 0.0

    # (A) severity x onset heatmap of adult map sharpness (absolute -> avoids the
    # noise the %-recovered normalisation injects for small-deficit mild cases)
    R = np.zeros((len(DELAYS), len(ONSETS)))
    for i, d in enumerate(DELAYS):
        for j, o in enumerate(ONSETS):
            R[i, j] = adult_sel(d, float(o))
    opt_onset = {d: float(ONSETS[int(np.argmax(R[i]))]) for i, d in enumerate(DELAYS)}

    # (B) fixed early-dose vs fixed trial-age dose, absolute map sharpness (the
    # %-recovered metric is noise-amplified for mild cases with a tiny deficit)
    early_sel = {d: adult_sel(d, T_EARLY) for d in DELAYS}
    trial_sel = {d: adult_sel(d, TRIAL_ONSET) for d in DELAYS}
    trial_rec = [recovered(d, trial_sel[d]) for d in DELAYS]

    # (C) duration: representative severe patient; correct-early vs late onset
    d_rep = DELAYS[-2]
    o_good = opt_onset[d_rep]
    durations = [8.0, 16.0, 25.0, 40.0, 60.0]
    dur_good = [recovered(d_rep, adult_sel(d_rep, o_good, w)) for w in durations]
    dur_late = [recovered(d_rep, adult_sel(d_rep, TRIAL_ONSET, w)) for w in durations]

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(14, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1])

    axA = fig.add_subplot(gs[0, 0])
    xedges = np.concatenate([[ONSETS[0] * 0.8],
                             np.sqrt(ONSETS[:-1] * ONSETS[1:]), [ONSETS[-1] * 1.2]])
    yedges = np.arange(len(DELAYS) + 1) - 0.5
    pcm = axA.pcolormesh(xedges, yedges, R, cmap="viridis",
                         vmin=float(min(baseline.values())) - 0.02, vmax=ceil,
                         shading="flat")
    axA.set_xscale("log")
    P.loglabels(axA, [20, 50, 100, 300])
    axA.set_yticks(range(len(DELAYS)))
    axA.set_yticklabels([f"{int(d)}w" for d in DELAYS])
    for i, d in enumerate(DELAYS):
        axA.scatter([opt_onset[d]], [i], marker="*", s=170, color="white",
                    edgecolors="black", linewidths=0.6, zorder=5)
    axA.axvline(TRIAL_ONSET, color="#ff5555", ls="--", lw=2)
    axA.text(TRIAL_ONSET, -0.35, "  typical\n  trial age", color="#ff5555",
             fontsize=8, va="bottom", ha="left")
    axA.set_xlabel("treatment onset (post-conception weeks, log)")
    axA.set_ylabel("KCC2-delay severity")
    axA.set_title("c  Efficacy lives in an early window")
    cb = fig.colorbar(pcm, ax=axA, fraction=0.046, pad=0.02)
    cb.set_label("sharpness")

    axB = fig.add_subplot(gs[0, 1])
    sev = [int(d) for d in DELAYS]
    axB.axhline(ceil, color="0.4", ls="--", lw=1.3, label="typical ceiling")
    axB.plot(sev, [early_sel[d] for d in DELAYS], "o-", color="#009E73", lw=2,
             label=f"early dose ({int(T_EARLY)}w)")
    axB.plot(sev, [trial_sel[d] for d in DELAYS], "s--", color="#D55E00", lw=2,
             label=f"trial-age dose ({int(TRIAL_ONSET)}w)")
    axB.plot(sev, [baseline[d] for d in DELAYS], "^:", color="0.5", lw=1.6,
             label="untreated")
    axB.set_xlabel("KCC2-delay severity (weeks)")
    axB.set_ylabel("adult map sharpness")
    axB.set_title("d  Early dosing lifts the map; trial-age does not")
    axB.legend(fontsize=7.5)

    axC = fig.add_subplot(gs[0, 2])
    axC.plot(durations, np.array(dur_good) * 100, "o-", color="#009E73", lw=2,
             label=f"early onset (optimal, {o_good:.0f}w)")
    axC.plot(durations, np.array(dur_late) * 100, "s--", color="#D55E00", lw=2,
             label=f"trial-age onset ({int(TRIAL_ONSET)}w)")
    axC.set_xlabel("treatment duration (weeks)")
    axC.set_ylabel("% of deficit recovered")
    axC.set_ylim(-3, 103)
    axC.set_title(f"e  Duration ≠ cure ({int(d_rep)}w-delay patient)")
    axC.legend(fontsize=8)

    fig.suptitle("Why one-size-fits-all bumetanide dosing gives mixed results: "
                 "an early window and a severity ceiling",
                 fontsize=12.5, fontweight="bold")
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp5_bumetanide_heterogeneity.png")
    fig.savefig(out, bbox_inches="tight")

    print(f"[exp5] ceiling(typ)={ceil:.3f}  baselines=" +
          ", ".join(f"{int(d)}w:{baseline[d]:.2f}" for d in DELAYS))
    print(f"[exp5] early-dose({int(T_EARLY)}w) map sharpness: " +
          ", ".join(f"{int(d)}w:{early_sel[d]:.2f}" for d in DELAYS))
    print(f"[exp5] trial-age({int(TRIAL_ONSET)}w) recovery: " +
          ", ".join(f"{int(d)}w:{r*100:.0f}%" for d, r in zip(DELAYS, trial_rec)))
    print(f"[exp5] duration @early={[round(x*100) for x in dur_good]}  "
          f"@trial-age={[round(x*100) for x in dur_late]} (%recovered, {int(d_rep)}w)")
    print(f"[exp5] saved {out}")


if __name__ == "__main__":
    main()
