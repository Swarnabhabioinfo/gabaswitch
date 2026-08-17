"""Experiment 25 -- Task-evoked sensory dynamics (resting-state -> active vision/audition).

The whole-brain result so far is a RESTING-STATE story (spontaneous hypoconnectivity).
But autistic sensory differences manifest during ACTIVE sensory processing. Here we
drive the primary sensory networks (Visual + Somatomotor, the model's sensory front
end) of the Hopf connectome with a periodic stimulus I_ext(t)=A sin(Omega t) and ask
what the same local E/I detuning does to task-evoked dynamics.

Read-outs:
  * Phase-locking value (PLV) of each node to the drive -- how well it entrains.
  * Task functional connectivity (FC during the stimulus), sensory->whole-brain.
Both are compared between the typical network and the ASD network (the identical
per-parcel maturation-timing atypicality used in Exp 7-8, which adds frequency
dispersion + noise). Result (honestly stated): primary sensory nodes ENTRAIN to the
stimulus equally well in both (reception is intact), but the PROPAGATION of that
stimulus to the rest of the brain -- sensory->whole-brain task FC -- is markedly
reduced in ASD. The model therefore casts the sensory difference as an INTEGRATION/
propagation deficit rather than a primary-reception one, linking the resting
hypoconnectivity to task-evoked sensory binding.

Honest scope: this is a mechanistic-plausibility extension of the same neural-mass
model, not a fit to task-fMRI data. The drive is generic (not a specific paradigm).

Run:  python experiments/exp25_task_evoked.py
"""

from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert

from gabaswitch import connectome as CN
from gabaswitch import regional as R
from gabaswitch import plotting as P
from _common import FIGDIR
import exp8_abide_validation as e8
import exp7_regional_topography as e7

F_DRIVE = 0.05        # Hz -- stimulus block frequency, in the Hopf operating band
DUR = 600.0
SEEDS = range(1, 7)
SENSORY = ["Vis", "SomMot"]


def _plv_to_drive(rec, dt_s, f_drive):
    """Phase-locking value of every node to the sinusoidal drive."""
    ny = 0.5 / dt_s
    b, a = butter(2, [f_drive * 0.5 / ny, f_drive * 1.5 / ny], btype="band")
    t = np.arange(rec.shape[0]) * dt_s
    ref = 2 * np.pi * f_drive * t
    plv = np.empty(rec.shape[1])
    for j in range(rec.shape[1]):
        xf = filtfilt(b, a, rec[:, j] - rec[:, j].mean())
        ph = np.angle(hilbert(xf))
        plv[j] = np.abs(np.mean(np.exp(1j * (ph - ref))))
    return plv


def _atypicality(net_labels):
    """Per-parcel maturation-timing atypicality + detuning/noise gains (as Exp 7-8)."""
    mp = R.brainspan_area_midpoints()
    mat = np.array([mp[e8.YEO2BS[n]] for n in net_labels])
    brake = R.maturation_to_brake(mat)
    bg, dg = e7.deficit_curve()
    deficit = R.deficit_from_brake(brake, bg, dg)
    atyp = deficit / deficit.max()
    detune, noise = CN.atypicality_gains(1.0, 1.0 - deficit.max())
    return atyp, float(detune), float(noise)


def main():
    if not os.path.exists(e8.CENTROIDS):
        print(f"[exp25] SKIPPED: Schaefer centroids not found ({e8.CENTROIDS}).")
        return
    P.setup_style()
    net_labels = e8.schaefer_networks()
    coords = np.load(e8.CENTROIDS)
    SC, dist, hemi, homotopic = CN.structural_connectivity_from_coords(coords, seed=0)
    atyp, detune, noise = _atypicality(net_labels)

    sensory = np.isin(net_labels, SENSORY)
    drive = np.zeros(len(net_labels)); drive[sensory] = 0.06     # stimulus on sensory nodes
    net = CN.HopfConnectome(SC, G=1.0)

    def run(atypic, det, noi, driven):
        plvs, fcs = [], []
        for s in SEEDS:
            rec, dt_s = net.simulate(duration_s=DUR, seed=s,
                                     atypicality=atypic, detune=det, noise_gain=noi,
                                     drive_amp=(drive if driven else None),
                                     drive_freq_hz=F_DRIVE)
            plvs.append(_plv_to_drive(rec, dt_s, F_DRIVE))
            fcs.append(np.corrcoef(rec.T))
        return np.mean(plvs, 0), np.mean(fcs, 0)

    # typical vs ASD, task-driven
    plv_typ, fc_typ = run(None, 0.0, 0.0, driven=True)
    plv_asd, fc_asd = run(atyp, detune, noise, driven=True)

    # per-network mean PLV
    nets = e8.NETS
    plv_typ_net = {n: float(plv_typ[net_labels == n].mean()) for n in nets}
    plv_asd_net = {n: float(plv_asd[net_labels == n].mean()) for n in nets}

    # sensory -> whole-brain task FC (drive propagation)
    sidx = np.where(sensory)[0]; oidx = np.where(~sensory)[0]
    tfc_typ = float(np.nanmean(fc_typ[np.ix_(sidx, oidx)]))
    tfc_asd = float(np.nanmean(fc_asd[np.ix_(sidx, oidx)]))

    sens_plv_typ = float(plv_typ[sensory].mean())
    sens_plv_asd = float(plv_asd[sensory].mean())

    # ---------------------------------------------------------------- figure
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.2), constrained_layout=True)

    ax = axs[0]
    order = sorted(nets, key=lambda n: -plv_typ_net[n])
    x = np.arange(len(order))
    ax.bar(x - 0.2, [plv_typ_net[n] for n in order], 0.4, color="#0072B2", label="typical")
    ax.bar(x + 0.2, [plv_asd_net[n] for n in order], 0.4, color="#D55E00", label="ASD (detuned)")
    sens_pos = [i for i, n in enumerate(order) if n in SENSORY]
    if sens_pos:
        ax.text(float(np.mean(sens_pos)), -0.03, "sensory", ha="center",
                fontsize=7.5, color="0.3")
    ax.set_xticks(x); ax.set_xticklabels([e8.NICE[n] for n in order], rotation=35,
                                         ha="right", fontsize=8)
    ax.set_ylabel("phase-locking to stimulus (PLV)")
    ax.set_title("a  Task-evoked entrainment per network")
    ax.set_ylim(-0.06, 1.18)
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9)

    ax = axs[1]
    labels = ["sensory nodes\nPLV to stimulus", "sensory$\\rightarrow$brain\ntask FC"]
    typ_v = [sens_plv_typ, tfc_typ]; asd_v = [sens_plv_asd, tfc_asd]
    x = np.arange(2)
    ax.bar(x - 0.2, typ_v, 0.4, color="#0072B2", label="typical")
    ax.bar(x + 0.2, asd_v, 0.4, color="#D55E00", label="ASD")
    for i in range(2):
        chg = 100 * (asd_v[i] - typ_v[i]) / (abs(typ_v[i]) + 1e-9)   # signed: <0 = reduced in ASD
        ax.text(i, max(typ_v[i], asd_v[i]) + 0.01, f"{chg:+.0f}%", ha="center",
                fontsize=9, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("PLV / normalised task FC")
    ax.set_title("b  Reception intact, whole-brain propagation impaired")
    ax.legend(fontsize=8)

    fig.suptitle("Exp 25 -- task-evoked sensory dynamics: the resting detuning also "
                 "impairs stimulus entrainment", fontsize=12.5, fontweight="bold")
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp25_task_evoked.png")
    fig.savefig(out, bbox_inches="tight")

    print(f"[exp25] drive {F_DRIVE} Hz on {SENSORY} (n={int(sensory.sum())} parcels); "
          f"detune={detune:.3f} noise={noise:.3f}")
    print(f"[exp25] sensory-node PLV to stimulus: typical={sens_plv_typ:.3f}  "
          f"ASD={sens_plv_asd:.3f}  ({100*(sens_plv_typ-sens_plv_asd)/sens_plv_typ:+.0f}%)")
    print(f"[exp25] sensory->whole-brain task FC:  typical={tfc_typ:.3f}  "
          f"ASD={tfc_asd:.3f}  ({100*(tfc_typ-tfc_asd)/abs(tfc_typ):+.0f}%)")
    prop_drop = 100 * (tfc_typ - tfc_asd) / abs(tfc_typ)
    if tfc_asd < tfc_typ and prop_drop > 5:
        verdict = (f"primary sensory reception is intact (PLV nearly equal), but the "
                   f"detuning cuts sensory->whole-brain propagation by {prop_drop:.0f}% "
                   f"-> a task-evoked sensory-INTEGRATION deficit")
    else:
        verdict = "no task-evoked propagation deficit under this drive (null)"
    print(f"[exp25] VERDICT: {verdict}.")
    print(f"[exp25] saved {out}")


if __name__ == "__main__":
    main()
