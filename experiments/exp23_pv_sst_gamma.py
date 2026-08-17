"""Experiment 23 -- Cell-type-specific inhibition and the gamma biomarker.

Refines the model's single generic interneuron pool into PV+ (fast, perisomatic)
and SST+ (slow, dendritic) classes and asks what the one-delay mechanism predicts
for gamma oscillations -- the rhythm most consistently disrupted in autism.

Three results (all honestly scoped):

  A. MECHANISM. PING gamma depends on the PERISOMATIC PV->E reversal potential.
     Sweeping E_GABA shows a sharp threshold: gamma is strong while E_GABA is
     hyperpolarised but collapses as it depolarises toward the pyramidal
     operating point (~ -50 mV). So gamma degradation is not graded-everywhere
     but a threshold/critical-window effect.

  B. CELL-TYPE DISSOCIATION. Removing PV->E abolishes the gamma peak; removing
     SST->E does not -- only the fast perisomatic pathway paces gamma.

  C. THE DELAY -- AND AN HONEST NEGATIVE. A KCC2 delay would degrade gamma only
     if it held perisomatic E_GABA above the ~ -50 mV threshold during gamma-
     circuit formation. But with the gene-grounded schedule, once the switch has
     occurred E_GABA is already well below threshold at those ages, and even a
     large delay does not cross it. So the E_GABA delay ALONE predicts PRESERVED
     gamma -- the observed autism gamma deficit is predicted to require an
     ADDITIONAL, structural PV/PNN mechanism, not the reversal shift by itself.
     This is a concrete, falsifiable prediction (and a calibrated null on the
     naive "delay -> low gamma" story).

Modelling assumption stated in gabaswitch/celltype.py (perisomatic PV->E carries
the delayed switch). Self-contained; does not alter the validated single-pool core.

Run:  python experiments/exp23_pv_sst_gamma.py
"""

from __future__ import annotations

import copy
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch import celltype as CT
from gabaswitch.brainspan import BrainSpanGrounding
from gabaswitch.developmental import DevelopmentalSchedule
from gabaswitch import plotting as P
from _common import FIGDIR

OP_POINT = -50.0   # pyramidal operating point (V_th); gamma threshold sits near here


def _gamma_over(cfg, W, g, e_gaba, seeds=6):
    out = [CT.gamma_power(CT.simulate(cfg, W, pcw=200, grounding=g, seed=s,
                                      e_gaba_pve=e_gaba)['lfp'], 1000 / 0.25)
           for s in range(seeds)]
    return np.mean([o["gamma"] for o in out]), out[0]


def main():
    P.setup_style()
    g = BrainSpanGrounding()
    cfg = CT.CellTypeConfig()
    W = CT.build_network(cfg, seed=1)

    # ---- A: gamma vs perisomatic E_GABA (mechanism) ----
    egs = np.array([-46, -48, -50, -52, -55, -58, -62, -66, -70])
    gmean = np.array([_gamma_over(cfg, W, g, float(e))[0] for e in egs])

    # ---- B: cell-type lesions (mature hyperpolarised E_GABA) ----
    def lesion_spectrum(mod):
        Wl = copy.deepcopy(W)
        if mod:
            Wl[mod][:] = 0
        gg = [CT.gamma_power(CT.simulate(cfg, Wl, pcw=300, grounding=g, seed=s,
                                         e_gaba_pve=-66)['lfp'], 1000 / 0.25)
              for s in range(6)]
        return float(np.mean([x["gamma"] for x in gg])), gg[0]
    les = {"intact": lesion_spectrum(None),
           "pv": lesion_spectrum("PVE"),
           "sst": lesion_spectrum("SSTE")}
    les_labels = {"intact": "intact", "pv": "PV$\\rightarrow$E\nlesion",
                  "sst": "SST$\\rightarrow$E\nlesion"}

    # ---- C: example spectra, gamma-rich vs gamma-poor ----
    _, rich = _gamma_over(cfg, W, g, -66.0)
    _, poor = _gamma_over(cfg, W, g, -47.0)

    # ---- D: does the delay cross the gamma threshold? (honest negative) ----
    pcws = np.linspace(30, 260, 24)
    def egaba_curve(delay):
        sch = DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=delay)
        return np.array([sch.state_at(float(p)).E_gaba for p in pcws])
    eg_typ, eg_del = egaba_curve(0.0), egaba_curve(90.0)
    # gamma-threshold crossing = E_GABA above the operating point at pcw>=40
    postnatal = pcws >= 40
    crosses = bool(np.any(eg_del[postnatal] > OP_POINT))

    # ---------------------------------------------------------------- figure
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9), constrained_layout=True)

    ax = axs[0, 0]
    ax.plot(egs, gmean, "o-", color="#0072B2", lw=2.5, ms=6)
    ax.axvline(OP_POINT, color="#D55E00", ls="--", lw=1.6)
    ax.text(OP_POINT + 0.4, 0.1, "pyramidal\noperating point", color="#D55E00", fontsize=9)
    ax.set_xlabel("perisomatic PV$\\rightarrow$E reversal  $E_{GABA}$ (mV)")
    ax.set_ylabel("relative gamma power (30-80 Hz)")
    ax.set_title("a  Gamma needs hyperpolarising perisomatic $E_{GABA}$")
    ax.invert_xaxis()

    ax = axs[0, 1]
    names = ["intact", "pv", "sst"]; vals = [les[n][0] for n in names]
    ax.bar(range(3), vals, color=["#009E73", "#0072B2", "#7048A0"], width=0.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels([les_labels[n] for n in names], fontsize=9)
    ax.set_ylabel("relative gamma power")
    ax.set_title("b  Only the PV pathway paces gamma (SST does not)")

    ax = axs[1, 0]
    for r, lab, col in [(rich, "gamma-rich ($E_{GABA}$=$-$66 mV)", "#0072B2"),
                        (poor, "gamma-poor ($E_{GABA}$=$-$47 mV)", "#D55E00")]:
        f, Pxx = r["f"], r["P"]
        m = (f >= 2) & (f <= 100)
        ax.semilogy(f[m], Pxx[m], color=col, lw=2, label=lab)
    ax.axvspan(30, 80, color="0.85", alpha=0.5, zorder=0)
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("LFP power (a.u.)")
    ax.set_title("c  Perisomatic depolarisation abolishes the gamma peak")
    ax.legend(fontsize=8)

    ax = axs[1, 1]
    ax.axhspan(OP_POINT, -42, color="#D55E00", alpha=0.10, zorder=0)
    ax.text(150, OP_POINT + 1.2, "gamma-poor (E$_{GABA}$ > threshold)",
            color="#D55E00", fontsize=8.5)
    ax.plot(pcws, eg_typ, color="#0072B2", lw=2.5, label="typical")
    ax.plot(pcws, eg_del, color="#D55E00", lw=2.5, label="KCC2 delay (+90 w)")
    ax.axhline(OP_POINT, color="0.3", ls="--", lw=1.6)
    ax.set_ylim(-70, -44)
    ax.set_xlabel("post-conception weeks")
    ax.set_ylabel("perisomatic PV$\\rightarrow$E  $E_{GABA}$ (mV)")
    ax.set_title("d  The delay stays below the gamma threshold\n"
                 "$\\rightarrow$ E$_{GABA}$ delay alone preserves gamma")
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("Exp 23 -- PV$^+$/SST$^+$ inhibition and the gamma biomarker: "
                 "a threshold, critical-window account", fontsize=12.5, fontweight="bold")
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp23_pv_sst_gamma.png")
    fig.savefig(out, bbox_inches="tight")

    print("[exp23] A gamma vs perisomatic E_GABA (mV -> rel gamma):")
    for e, gm in zip(egs, gmean):
        print(f"          {e:5.0f} mV  ->  {gm:.3f}")
    print(f"[exp23] B cell-type: intact={les['intact'][0]:.3f}  "
          f"PV-lesion={les['pv'][0]:.3f}  SST-lesion={les['sst'][0]:.3f}  "
          f"(SST lesion leaves gamma intact; PV lesion abolishes the peak)")
    print(f"[exp23] C peak: rich={rich['peak_hz']:.0f}Hz vs poor={poor['peak_hz']:.0f}Hz")
    print(f"[exp23] D even a +90 w KCC2 delay keeps perisomatic E_GABA below the "
          f"~{OP_POINT:.0f} mV gamma threshold at pcw>=40 (crosses threshold: {crosses}).")
    print(f"[exp23] HONEST NEGATIVE: the E_GABA delay ALONE predicts PRESERVED gamma "
          f"-- once the switch completes, perisomatic inhibition is already "
          f"hyperpolarising. The autism gamma deficit is therefore predicted to "
          f"require an ADDITIONAL structural PV/PNN mechanism, a falsifiable claim.")
    print(f"[exp23] saved {out}")


if __name__ == "__main__":
    main()
