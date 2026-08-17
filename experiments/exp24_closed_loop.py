"""Experiment 24 -- Closed-loop, dose-matched adaptive rescue (precision timing).

Exp 4 showed a FIXED-window neuromodulatory rescue can recover part of the
delayed-KCC2 deficit. Here we ask a translational question: if a clinician could
monitor the developing sensory map online, could an ADAPTIVE controller -- which
only enhances KCC2 when the map is falling behind and the plasticity window is
still open -- do better than a fixed schedule using the SAME total dose?

Design (fair by construction):
  * Reference: a typical network's selectivity trajectory sets the per-age target.
  * Untreated: the asd_kcc2_delay phenotype develops with no intervention.
  * Closed-loop: at each age we PROBE the current map; if the plasticity gain is
    still open AND selectivity is below (margin x target), we apply a KCC2-
    normalising override for that epoch, until a fixed dose budget is spent.
  * Fixed: the identical dose is spent in one contiguous early block (matched
    number of treated epochs), i.e. the naive "treat during the window" schedule.
  All four conditions run the identical probe/RNG schedule, so the only
  difference is WHEN the dose is delivered.

Read-out: adult map selectivity, and selectivity recovered per unit dose. If the
closed-loop controller spends the dose where the online error is largest, it
should recover more of the deficit per treated epoch than the fixed schedule.

Run:  python experiments/exp24_closed_loop.py
"""

from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch.brainspan import BrainSpanGrounding
from gabaswitch.developmental import DevelopmentalSchedule
from gabaswitch.network import make_phenotype, default_pcw_grid
from gabaswitch import plotting as P
from _common import FIGDIR

SEEDS = [7, 8, 9]
N_BOUTS = 3


def develop_controlled(net, controller, treated_schedule, pcw_grid):
    """Step development, probing each age and letting ``controller`` decide when
    to apply the KCC2-normalising override. Returns adult selectivity + history."""
    hist = {"pcw": [], "sel": [], "eta": [], "treated": []}
    for pcw in pcw_grid:
        rec = net.probe_map(pcw=float(pcw))              # online feedback
        sel_now = rec["mean_selectivity"]
        eta = net.schedule.state_at(float(pcw)).plasticity_gain
        treat = controller(float(pcw), sel_now, eta)
        dev_override = treated_schedule.state_at(float(pcw)) if treat else None
        net.run_epoch(float(pcw), n_bouts=N_BOUTS, learn=True,
                      dev_override=dev_override)
        hist["pcw"].append(float(pcw)); hist["sel"].append(sel_now)
        hist["eta"].append(eta); hist["treated"].append(bool(treat))
    adult = net.adult_map()["mean_selectivity"]
    for k in hist:
        hist[k] = np.asarray(hist[k])
    return adult, hist


BUDGET = 8       # max treated epochs
MARGIN = 0.92


def _one_seed(seed, g, grid, treated):
    """Run all four conditions on one seed; return adult selectivities + histories."""
    net_typ = make_phenotype("typical", seed=seed, grounding=g)
    sel_typ, htyp = develop_controlled(net_typ, lambda *a: False, treated, grid)
    target = np.maximum.accumulate(htyp["sel"])

    def target_at(pcw):
        return float(np.interp(pcw, grid, target))

    net_un = make_phenotype("asd_kcc2_delay", seed=seed, grounding=g)
    sel_un, hun = develop_controlled(net_un, lambda *a: False, treated, grid)

    state = {"used": 0}

    def closed_loop(pcw, sel_now, eta):
        if (eta > 0.05 and state["used"] < BUDGET
                and sel_now < MARGIN * target_at(pcw)):
            state["used"] += 1
            return True
        return False

    net_cl = make_phenotype("asd_kcc2_delay", seed=seed, grounding=g)
    sel_cl, hcl = develop_controlled(net_cl, closed_loop, treated, grid)
    dose_cl = int(hcl["treated"].sum())

    treated_ages = grid[htyp["eta"] > 0.05]
    fixed_ages = set(treated_ages[:dose_cl].tolist())
    net_fx = make_phenotype("asd_kcc2_delay", seed=seed, grounding=g)
    sel_fx, hfx = develop_controlled(net_fx, lambda pcw, *_: pcw in fixed_ages,
                                     treated, grid)
    return dict(typ=sel_typ, un=sel_un, cl=sel_cl, fx=sel_fx, dose_cl=dose_cl,
                dose_fx=int(hfx["treated"].sum()),
                htyp=htyp, hun=hun, hcl=hcl, hfx=hfx)


def main():
    P.setup_style()
    g = BrainSpanGrounding()
    grid = default_pcw_grid()
    treated = DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=0.0, label="treated")

    runs = [_one_seed(s, g, grid, treated) for s in SEEDS]

    def avg(k):
        return float(np.mean([r[k] for r in runs]))
    sel_typ_adult, sel_un_adult = avg("typ"), avg("un")
    sel_cl_adult, sel_fx_adult = avg("cl"), avg("fx")
    dose_cl = int(np.round(np.mean([r["dose_cl"] for r in runs])))
    dose_fx = int(np.round(np.mean([r["dose_fx"] for r in runs])))
    # representative seed (0) trajectories for the figure
    htyp, hun, hcl, hfx = runs[0]["htyp"], runs[0]["hun"], runs[0]["hcl"], runs[0]["hfx"]

    deficit = sel_typ_adult - sel_un_adult
    rec_cl = (sel_cl_adult - sel_un_adult)
    rec_fx = (sel_fx_adult - sel_un_adult)
    eff_cl = rec_cl / max(dose_cl, 1)
    eff_fx = rec_fx / max(dose_fx, 1)

    # ---------------------------------------------------------------- figure
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)

    ax = axs[0]
    ax.plot(grid, htyp["sel"], color="0.5", lw=2, ls=":", label="typical target")
    ax.plot(grid, hun["sel"], color="#D55E00", lw=2, label=f"untreated (adult {sel_un_adult:.2f})")
    ax.plot(grid, hcl["sel"], color="#009E73", lw=2.4, label=f"closed-loop (adult {sel_cl_adult:.2f})")
    ax.plot(grid, hfx["sel"], color="#7048A0", lw=2, ls="--", label=f"fixed dose (adult {sel_fx_adult:.2f})")
    # mark treated epochs
    for pcw, t in zip(grid, hcl["treated"]):
        if t:
            ax.axvline(pcw, color="#009E73", alpha=0.12, lw=6, zorder=0)
    ax.set_xlabel("post-conception weeks"); ax.set_ylabel("map selectivity")
    ax.set_title(f"a  Online-guided dosing (green bars = {int(hcl['treated'].sum())} "
                 f"treated epochs, representative seed)")
    ax.legend(fontsize=8)

    ax = axs[1]
    names = ["untreated", f"fixed\n(dose {dose_fx})", f"closed-loop\n(dose {dose_cl})", "typical"]
    vals = [sel_un_adult, sel_fx_adult, sel_cl_adult, sel_typ_adult]
    cols = ["#D55E00", "#7048A0", "#009E73", "0.5"]
    ax.bar(range(4), vals, color=cols, width=0.62)
    ax.axhline(sel_typ_adult, color="0.5", ls=":", lw=1.4)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("adult map selectivity")
    ax.set_title("b  Adult selectivity: closed-loop recovers more per dose")

    fig.suptitle("Exp 24 -- closed-loop adaptive KCC2 rescue vs a dose-matched fixed schedule",
                 fontsize=12.5, fontweight="bold")
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp24_closed_loop.png")
    fig.savefig(out, bbox_inches="tight")

    print(f"[exp24] adult selectivity: typical={sel_typ_adult:.3f}  untreated={sel_un_adult:.3f}  "
          f"(deficit={deficit:.3f})")
    print(f"[exp24] fixed  dose={dose_fx} -> {sel_fx_adult:.3f}  (recovered {rec_fx:+.3f}, "
          f"{100*rec_fx/max(deficit,1e-9):.0f}% of deficit; {eff_fx:.4f}/epoch)")
    print(f"[exp24] closed dose={dose_cl} -> {sel_cl_adult:.3f}  (recovered {rec_cl:+.3f}, "
          f"{100*rec_cl/max(deficit,1e-9):.0f}% of deficit; {eff_cl:.4f}/epoch)")
    better = "MORE" if eff_cl > eff_fx else "NOT more"
    print(f"[exp24] VERDICT: closed-loop recovers {better} selectivity per unit dose "
          f"than the dose-matched fixed schedule "
          f"({eff_cl:.4f} vs {eff_fx:.4f}).")
    print(f"[exp24] saved {out}")


if __name__ == "__main__":
    main()
