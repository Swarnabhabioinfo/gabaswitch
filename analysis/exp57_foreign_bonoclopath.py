#!/usr/bin/env python3
"""Experiment 57 -- does the observability result hold in Bono & Clopath (2019)?

ModelDB 249706.  A 1000-input x 100-excitatory x 20-inhibitory L4->L2/3 network with Hebbian
feedforward plasticity, inhibitory plasticity onto and from the inhibitory population, and a
critical period the authors implement by switching the inhibitory homeostatic rule off: their
`run_fig6_fase1_adult.py` is `run_fig6_fase1_preCP.py` with `f_e_to_i_plasticity` commented out.

Design (every threshold pre-declared in results/exp57_declaration.json before any arm was run)
----------------------------------------------------------------------------------------------
typical  development 20,000 steps, binocular, published inhibitory homeostat ON
         + adult phase 20,000 steps, binocular, published ADULT configuration (homeostat off)
frozen   development 20,000 steps with the published contralateral monocular deprivation
         (CL_mod = depr_value = 0), homeostat ON -- the insult happens inside the window
arms     from the identical frozen state, the SAME adult phase as the typical phenotype got,
         binocular vision restored, plus one added term that differs only in what it observes

Read-outs.  Map identity is this paper's own `metrics.map_similarity` applied to the foreign
model's joint orientation-by-eye response map, so the cross-model comparison uses one metric.
The scalar map statistic is the foreign model's own orientation selectivity, because that is the
quantity its authors report; `metrics.selectivity_index` is deliberately NOT used on it, since its
spike-count bias correction is undefined for continuous rates.

Run:  MPLBACKEND=Agg python3 analysis/exp57_foreign_bonoclopath.py
      MPLBACKEND=Agg python3 analysis/exp57_foreign_bonoclopath.py --quick   (2 seeds, smoke test)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import sys
import time
import zlib
from multiprocessing import Pool

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import scipy
from scipy.stats import ttest_rel, wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from foreign import bc2019 as B
from foreign import diagnostics as DX
from foreign import figstyle as FS
from gabaswitch import metrics as M  # noqa: E402

OUT_JSON = os.path.join(HERE, "results", "exp57_foreign_bonoclopath.json")
OUT_FIG = os.path.join(HERE, "figures", "exp57_foreign_bonoclopath.png")
DECL_JSON = os.path.join(HERE, "results", "exp57_declaration.json")

# ---- configuration, all of it pre-declared ----
SEEDS = list(range(1, 11))
CALIB_SEED = 101                  # excluded from every analysis; used only to set xi
SEL_JSON = os.path.join(HERE, "results", "exp57_devlength_selection.json")


def _selected_n_dev(default=20000):
    """Development length chosen by exp57_devlength_selection.py, on typical/frozen properties
    only.  Falls back to the published deprivation-phase scale if that file is absent."""
    try:
        with io.open(SEL_JSON, encoding="utf-8") as fh:
            n = json.load(fh).get("chosen_n_dev")
        return int(n) if n else default
    except Exception:
        return default


N_DEV = _selected_n_dev()         # development steps; see exp57_devlength_selection.py
N_ADULT = N_DEV                   # adult / repair steps, matched to development
PROBE_EVERY = 1000                # how often an informed arm re-reads its own tuning curve
THRESH = 0.30
K_LADDER = [0, 1, 2, 3, 4, 6, 8, 10]      # full rank of the (100 x 10) target map is 10
BASELINE_ARM = "A1_published"
XI_TARGET_PATH = (0.35, 0.45)     # the uninformed arm's relative orthogonal path must land here
XI_TARGET = 0.40
PRIMARY_ACTUATOR = "inh"          # w_ei_L3, the published model's own ocular-dominance actuator
ARMS = (["A1_published", "A1c_published_homeostat_on", "A2_uninformed_direction",
         "A3_one_scalar_structure_error"] + [f"LK{k}" for k in K_LADDER])
# The feedforward excitatory actuator is kept as a measured negative control, not as the primary:
# in Bono and Clopath's account an L2/3 cell's eye preference is not stored there.
FFW_CONTROL_ARMS = ["A2_uninformed_direction", f"LK{K_LADDER[-1]}"]
ORACLE_GAIN_SWEEP = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]


# --------------------------------------------------------------------------------------------
# read-outs
# --------------------------------------------------------------------------------------------

def flat(R):
    """(cells x ori x eye) -> (cells x 10), and normalise each cell to unit sum.

    Row normalisation makes the map a set of SHAPES.  `metrics.map_similarity` normalises rows
    internally too, so the read-out and the target the controllers are handed live in the same
    space, and no controller can win by being told the overall drive level.
    """
    A = R.reshape(R.shape[0], -1).astype(float)
    s = A.sum(1, keepdims=True)
    s[s <= 0] = 1.0
    return A / s


def map_identity(R, R_typ):
    return float(M.map_similarity(flat(R), flat(R_typ)))


def map_scalar(R):
    """The foreign model's own scalar map statistic: mean orientation selectivity."""
    return float(np.mean(B.osi_resultant(R)))


def published_fOSI(R):
    return float(np.mean(B.f_OSI(R.sum(axis=2))))


# --------------------------------------------------------------------------------------------
# the input matrix each cell can compute from its own afferent activity
# --------------------------------------------------------------------------------------------

def cell_input_matrix(st, P):
    """X[cell, condition, afferent]: the drive each afferent delivers in each probe condition.

    This is the linearisation of the cell's own response to its own afferents and uses only
    quantities local to the cell: which afferents it has (`L3_connections`), how strongly each
    drives it (`corr_act`), each afferent's eye mix (`L4_connections`) and which orientation
    block it belongs to.  No target information enters here.
    """
    nO, nE4 = P.nr_Ori, P.NrE_L4
    ori_of = np.repeat(np.arange(nO), nE4)          # reshape order "F" over (nr_Ori, NrE_L4)
    base = (P.beta_v * P.layerfactor * P.vis_amp
            * st["L3_connections"] * st["corr_act"])            # (cells, afferents)
    X = np.zeros((P.NrE_L3, nO * 2, nO * nE4))
    c = 0
    for eye in range(2):
        for ori in range(nO):
            X[:, c, :] = base * st["L4_connections"][:, eye][None, :] * (ori_of == ori)[None, :]
            c += 1
    return X


def resharpen_to_osi(r, target_osi, nO=5):
    """r -> r**gamma, renormalised, with gamma chosen so the curve's OSI hits one scalar target.

    This is the ONE-SCALAR arm's entire access to the target map: a single population number.
    Shape is taken from the cell's own current tuning curve; nothing cell-specific is supplied.
    """
    ang = 2.0 * np.deg2rad(np.linspace(0.0, 180.0, nO, endpoint=False))

    def osi_of(v):
        m = v.reshape(2, nO).sum(0)
        t = m.sum()
        return 0.0 if t <= 0 else float(np.abs(m @ np.exp(1j * ang)) / t)

    lo, hi = 0.05, 30.0
    if osi_of(r) >= target_osi:
        return r
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if osi_of(np.power(np.maximum(r, 0.0), mid)) < target_osi:
            lo = mid
        else:
            hi = mid
    out = np.power(np.maximum(r, 0.0), 0.5 * (lo + hi))
    s = out.sum()
    return out / s if s > 0 else r


# --------------------------------------------------------------------------------------------
# the repair-arm controller
# --------------------------------------------------------------------------------------------

class Arm:
    """One repair controller.  Every arm shares the step SIZE; only the direction differs.

    WHICH WEIGHTS THE ARM MOVES, and why it matters.  Bono and Clopath's claim is that ocular
    dominance plasticity is mediated by plasticity onto and from INHIBITORY neurons: the critical
    period opens when inhibition is strong enough and closes when excitatory-to-inhibitory
    plasticity saturates, and the published adult intervention that reopens plasticity is a scalar
    reduction of feedforward inhibition.  The actuator a repair arm should be given is therefore
    the inhibitory one, `w_ei_L3`, which is also what the published per-cell scalar rate error
    already drives through `f_i_to_e_plasticity`.  A first version of this experiment gave the
    arms the feedforward excitatory weights instead, and the oracle arm DESTROYED map identity at
    every gain that moved those weights appreciably -- which is what the published model predicts,
    since in it the eye preference of an L2/3 cell is not stored there.  That is measured rather
    than assumed: `oracle_gain_sweep` in the results file runs the oracle at five gains spanning
    four decades on BOTH actuators and archives what each does.  Both actuators are therefore run
    and both are reported: `actuator="inh"` is the model's own, and `actuator="ffw"` is kept as
    the measured negative control.
    """

    def __init__(self, name, st0, P, xi, Q_typ=None, target_osi=None, actuator="inh"):
        self.name = name
        self.P = P
        self.xi = float(xi)
        self.actuator = actuator
        self.key = "w_ei_L3" if actuator == "inh" else "w_ee_4to3"
        self.mask = (np.ones_like(st0["w_ei_L3"], dtype=bool) if actuator == "inh"
                     else st0["L3_connections"] > 0)
        self.lower = P.wmin_ei if actuator == "inh" else P.wmin_taro
        self.upper = np.inf if actuator == "inh" else P.wmax_taro
        self.target_rate = P.theta_ei_H * st0["activity_shift"]
        self.rbar = np.zeros(P.NrE_L3)
        self.w0 = np.where(self.mask, st0[self.key], 0.0).copy()
        self.n0 = np.linalg.norm(self.w0, axis=1)
        self.n0[self.n0 == 0] = 1.0
        self.perp_path = np.zeros(P.NrE_L3)
        self.moves_direction = name not in ("A1_published", "A1c_published_homeostat_on")
        self.informed = name.startswith("A3") or name.startswith("LK")
        # Python's built-in hash() of a str is salted per process (PYTHONHASHSEED), so seeding
        # from it makes the uninformed arm's random direction differ between runs -- which a
        # double-run check caught here: it changed the calibrated gain and therefore every arm by
        # a few parts in a million.  A stable checksum of the name fixes it.
        self.rng = np.random.default_rng(zlib.crc32(name.encode("utf-8")))
        self.Q_target = None          # (cells x conditions) unit-sum target shapes
        if self.informed:
            if name.startswith("A3"):
                self.target_osi = float(target_osi)
            else:
                K = int(name[2:])
                self.Q_target = rank_k_target(Q_typ, K)
            self.X = None if actuator == "inh" else cell_input_matrix(st0, P)
            self.r_now = None
            self.d_raw = None

    def __call__(self, tt, st, P, Ev_L3, Iv_L3):
        self.rbar += (P.timeStep / P.tau_avg) * (Ev_L3 - self.rbar)
        if not self.moves_direction:
            return
        e = (self.target_rate - self.rbar) / self.target_rate
        W = np.where(self.mask, st[self.key], 0.0)
        nrm = np.linalg.norm(W, axis=1)
        nrm[nrm == 0] = 1.0

        if self.informed:
            # The raw step direction depends only on the cell's own tuning curve and on its
            # target, and both are refreshed on the probe schedule, so it is cached between
            # probes.  Only the projection orthogonal to w is recomputed every step, because w
            # moves every step.  This is an optimisation and changes no result: with
            # PROBE_EVERY = 1 it reduces to recomputing the direction at every step.
            if self.r_now is None or (tt % PROBE_EVERY) == 0:
                R, RI = B.probe_joint(st, P)
                self.r_now = flat(R)
                if self.Q_target is None:
                    tgt = np.array([resharpen_to_osi(self.r_now[i], self.target_osi, P.nr_Ori)
                                    for i in range(P.NrE_L3)])
                else:
                    tgt = self.Q_target
                err = tgt - self.r_now
                if self.actuator == "inh":
                    # d r[i,c] / d w_ei[i,m] = -beta_e * I_m(c): raising an inhibitory weight
                    # lowers the response in proportion to that interneuron's own response in
                    # that condition.  The interneuron responses come from the same probe, so the
                    # cell reads only its own presynaptic activity -- no target information here.
                    Inh = RI.reshape(RI.shape[0], -1)              # (NrI_L3 x conditions)
                    self.d_raw = -(err @ Inh.T)                    # (cells x NrI_L3)
                else:
                    self.d_raw = np.einsum("icj,ic->ij", self.X, err)
            d = self.d_raw.copy()
        else:
            d = self.rng.standard_normal(W.shape) * self.mask

        # project the step orthogonal to the cell's current weight vector, so that no arm can
        # achieve anything a purely radial (multiplicative) homeostat could already achieve
        proj = (d * W).sum(1) / (nrm ** 2)
        d = d - proj[:, None] * W
        d = d * self.mask
        dn = np.linalg.norm(d, axis=1)
        ok = dn > 1e-300
        d[ok] /= dn[ok][:, None]

        step = (self.xi * np.abs(e) * nrm)[:, None] * d
        new = st[self.key] + step
        new = np.clip(new, self.lower, self.upper)
        actual = np.where(self.mask, new - st[self.key], 0.0)
        self.perp_path += np.linalg.norm(actual, axis=1) / self.n0
        st[self.key] = np.where(self.mask, new, st[self.key])

    def summary(self, st):
        W = np.where(self.mask, st[self.key], 0.0)
        a = self.w0 / self.n0[:, None]
        bn = np.linalg.norm(W, axis=1)
        bn[bn == 0] = 1.0
        b = W / bn[:, None]
        cos = np.clip((a * b).sum(1), -1.0, 1.0)
        return {"actuator": self.actuator,
                "perp_path_rel_mean": float(np.mean(self.perp_path)),
                "direction_turn_deg_median": float(np.median(np.rad2deg(np.arccos(cos)))),
                "direction_turn_deg_mean": float(np.mean(np.rad2deg(np.arccos(cos))))}


def rank_k_target(Q, K):
    """qbar + the first K principal components of the centred target map."""
    qbar = Q.mean(0, keepdims=True)
    C = Q - qbar
    U, S, Vt = np.linalg.svd(C, full_matrices=False)
    if K <= 0:
        return np.repeat(qbar, Q.shape[0], axis=0)
    return qbar + (U[:, :K] * S[:K]) @ Vt[:K]


def variance_explained(Q, K):
    C = Q - Q.mean(0, keepdims=True)
    s = np.linalg.svd(C, compute_uv=False)
    tot = float((s ** 2).sum())
    if tot <= 0:
        return None
    return float((s[:max(K, 0)] ** 2).sum() / tot)


# --------------------------------------------------------------------------------------------
# one seed
# --------------------------------------------------------------------------------------------

def calibrate_xi_on_state(stF, P, n_adult, rng_factory, target=XI_TARGET, n_try=4,
                          actuator=PRIMARY_ACTUATOR):
    """Set the gain so THIS state's uninformed arm travels `target` of its own weight norm.

    Deviation from the letter of the pre-declaration, recorded because it matters.  The
    declaration fixed ONE gain per model, calibrated on a held-out seed.  That was run first and
    it failed its own stated purpose: a single gain produced an orthogonal path of 0.44 on the
    calibration seed and 2.03 on analysis seed 1, a factor of five, because the per-cell rate
    error that sets the step size differs between frozen networks.  The declaration's PURPOSE was
    that the uninformed arm travel the same orthogonal path as exp50's own uninformed arm did
    (0.409), so the gain is calibrated per seed instead, still on the arm that carries no target
    information, so no informed arm can be advantaged by the choice.  Both the single-gain and
    the per-seed-gain results are reported.

    The path is very nearly linear in the gain while clipping is rare, so one probe run fixes the
    gain by proportion and the remaining runs only verify it.
    """
    xi = 1e-6
    trace = []
    for _ in range(n_try):
        arm = Arm("A2_uninformed_direction", stF, P, xi, actuator=actuator)
        stA, _ = B.simulate(stF, P, n_adult, ei_homeostat="off", hook=arm, rng=rng_factory())
        path = arm.summary(stA)["perp_path_rel_mean"]
        trace.append({"xi": float(xi), "perp_path_rel_mean": float(path)})
        if XI_TARGET_PATH[0] <= path <= XI_TARGET_PATH[1]:
            break
        if path <= 0:
            xi *= 10.0
            continue
        xi = xi * target / path
    best = min(trace, key=lambda r: abs(r["perp_path_rel_mean"] - target))
    return best["xi"], {"trace": trace, "chosen_xi": best["xi"],
                        "achieved_perp_path": best["perp_path_rel_mean"],
                        "target_window": list(XI_TARGET_PATH),
                        "in_window": bool(XI_TARGET_PATH[0] <= best["perp_path_rel_mean"]
                                          <= XI_TARGET_PATH[1])}


def wiring_only_profile(st0, P):
    """The response profile each cell would have if every afferent weight were equal.

    It uses nothing but the fixed wiring: which L4 cells the L2/3 cell receives
    (`L3_connections`), each of those cells' eye mix (`L4_connections`) and which orientation
    block it sits in.  Comparing it with the developed map measures how much of the map's
    cell-to-cell identity is wired rather than learned -- that is, how much of it any synaptic
    controller could ever reach.
    """
    nO, nE4 = P.nr_Ori, P.NrE_L4
    ori_of = np.repeat(np.arange(nO), nE4)
    out = np.zeros((P.NrE_L3, nO * 2))
    c = 0
    for eye in range(2):
        for ori in range(nO):
            w = st0["L4_connections"][:, eye] * (ori_of == ori)
            out[:, c] = (st0["L3_connections"] * w[None, :]).sum(1)
            c += 1
    return out / np.maximum(out.sum(1, keepdims=True), 1e-12)


def run_seed(args):
    seed, xi, arms, n_dev, n_adult = args
    t0 = time.time()
    P = B.BCParams()
    st0 = B.build_state(seed, P)

    # Every phase gets its own freshly seeded stimulus stream, so the typical and the frozen
    # phenotype see the SAME sequence of oriented stimuli and differ only in the deprivation,
    # and so every repair arm sees the same sequence as every other.  Without this the arms would
    # share one mutable global generator and each would be driven by a different stimulus order.
    def stim(tag):
        return np.random.RandomState(seed * 7919 + tag)

    stT, _ = B.simulate(st0, P, n_dev, ei_homeostat="on", rng=stim(1))
    stT, infoT = B.simulate(stT, P, n_adult, ei_homeostat="off", rng=stim(2))
    R_typ, _ = B.probe_joint(stT, P)
    Q_typ = flat(R_typ)

    stF, _ = B.simulate(st0, P, n_dev, ei_homeostat="on", CL_mod=0.0, rng=stim(1))
    R_frz, _ = B.probe_joint(stF, P)

    Q_frz = flat(R_frz)
    # POST HOC structural diagnostics (see analysis/foreign/diagnostics.py)
    Xin = cell_input_matrix(stF, P)
    W_frz = np.where(stF["L3_connections"] > 0, stF["w_ee_4to3"], 0.0)
    tgt_scalar = np.array([resharpen_to_osi(Q_frz[i], map_scalar(R_typ), P.nr_Ori)
                           for i in range(P.NrE_L3)])
    d_scalar = np.einsum("icj,ic->ij", Xin, tgt_scalar - Q_frz)
    d_oracle = np.einsum("icj,ic->ij", Xin, Q_typ - Q_frz)
    diag = DX.bundle(Q_typ, Q_frz,
                     scalar_dir=DX.project_out(d_scalar, W_frz),
                     oracle_dir=DX.project_out(d_oracle, W_frz))

    ref = {"typ_identity": 1.0, "typ_scalar": map_scalar(R_typ),
           "typ_fOSI": published_fOSI(R_typ),
           "frz_identity": map_identity(R_frz, R_typ), "frz_scalar": map_scalar(R_frz),
           "frz_fOSI": published_fOSI(R_frz),
           "typ_odi_mean": float(np.mean(B.odi(R_typ))),
           "frz_odi_mean": float(np.mean(B.odi(R_frz))),
           "variance_explained": {str(k): variance_explained(Q_typ, k) for k in K_LADDER},
           "broke_typical": bool(infoT["broke"]), "post_hoc_diagnostics": diag}
    target_osi = ref["typ_scalar"]

    # How much of the map's cell-to-cell identity is in the wiring rather than in any weight?
    Pw = wiring_only_profile(st0, P)
    A = DX.row_centred(Q_typ)
    A = A - A.mean(0, keepdims=True)
    Aw = DX.row_centred(Pw)
    Aw = Aw - Aw.mean(0, keepdims=True)
    num = 0.0
    for i in range(A.shape[0]):
        n2 = float(Aw[i] @ Aw[i])
        if n2 > 1e-12:
            num += float(A[i] @ Aw[i]) ** 2 / n2
    ref["wiring_decomposition"] = {
        "identity_of_wiring_only_vs_typical": float(M.map_similarity(Pw, Q_typ)),
        "identity_of_wiring_only_vs_frozen": float(M.map_similarity(Pw, Q_frz)),
        "cell_specific_variance_explained_by_wiring": float(num / float((A ** 2).sum())),
        "note": "a uniform-weight profile built only from L3_connections, L4_connections and "
                "the orientation blocks; no plastic weight enters it"}

    den_id = ref["typ_identity"] - ref["frz_identity"]
    den_sc = ref["typ_scalar"] - ref["frz_scalar"]

    xi_seed, calib = calibrate_xi_on_state(stF, P, n_adult, lambda: stim(2))
    ref["xi_seed"] = xi_seed
    ref["xi_calibration_this_seed"] = calib
    ref["xi_single_gain_declared"] = xi

    out = {}
    for name in arms:
        homeo = "on" if name == "A1c_published_homeostat_on" else "off"
        arm = Arm(name, stF, P, xi_seed, Q_typ=Q_typ, target_osi=target_osi,
                  actuator=PRIMARY_ACTUATOR)
        stA, infoA = B.simulate(stF, P, n_adult, ei_homeostat=homeo, hook=arm, rng=stim(2))
        R, _ = B.probe_joint(stA, P)
        rec = {"arm": name,
               "identity": map_identity(R, R_typ), "scalar": map_scalar(R),
               "fOSI": published_fOSI(R), "odi_mean": float(np.mean(B.odi(R))),
               "recovery_identity": (map_identity(R, R_typ) - ref["frz_identity"]) / den_id,
               "recovery_scalar": (map_scalar(R) - ref["frz_scalar"]) / den_sc,
               "broke": bool(infoA["broke"]), "final_rateE": infoA["final_rateE"]}
        rec.update(arm.summary(stA))
        out[name] = rec

    # Negative control: the same arms on the FEEDFORWARD excitatory weights.
    ffw = {}
    xi_ffw, calib_ffw = calibrate_xi_on_state(stF, P, n_adult, lambda: stim(2), actuator="ffw")
    for name in FFW_CONTROL_ARMS:
        arm = Arm(name, stF, P, xi_ffw, Q_typ=Q_typ, target_osi=target_osi, actuator="ffw")
        stA, infoA = B.simulate(stF, P, n_adult, ei_homeostat="off", hook=arm, rng=stim(2))
        R, _ = B.probe_joint(stA, P)
        rec = {"arm": name, "actuator": "ffw",
               "recovery_identity": (map_identity(R, R_typ) - ref["frz_identity"]) / den_id,
               "recovery_scalar": (map_scalar(R) - ref["frz_scalar"]) / den_sc}
        rec.update(arm.summary(stA))
        ffw[name] = rec
    ref["xi_ffw"] = xi_ffw
    ref["xi_calibration_ffw"] = calib_ffw

    # Does the oracle repair at ANY gain, on either actuator?  Swept on seed 1 only.
    sweep = None
    if seed == SEEDS[0]:
        sweep = {}
        for act in ("inh", "ffw"):
            rows = []
            for g in ORACLE_GAIN_SWEEP:
                arm = Arm(f"LK{K_LADDER[-1]}", stF, P, g, Q_typ=Q_typ, target_osi=target_osi,
                          actuator=act)
                stA, _ = B.simulate(stF, P, n_adult, ei_homeostat="off", hook=arm, rng=stim(2))
                R, _ = B.probe_joint(stA, P)
                srec = arm.summary(stA)
                rows.append({"xi": g,
                             "recovery_identity": (map_identity(R, R_typ)
                                                   - ref["frz_identity"]) / den_id,
                             "recovery_scalar": (map_scalar(R) - ref["frz_scalar"]) / den_sc,
                             "perp_path_rel_mean": srec["perp_path_rel_mean"],
                             "direction_turn_deg_median": srec["direction_turn_deg_median"]})
            sweep[act] = rows

    return {"seed": seed, "reference": ref, "arms": out, "ffw_control": ffw,
            "oracle_gain_sweep": sweep, "wall_s": time.time() - t0}


# --------------------------------------------------------------------------------------------
# gain calibration on a held-out seed
# --------------------------------------------------------------------------------------------

def calibrate_xi(n_dev, n_adult, lo=1e-4, hi=2.0, n_iter=11):
    """Bisect xi so the UNINFORMED arm's relative orthogonal path lands in XI_TARGET_PATH.

    Calibrating on the arm that carries no target information means no informed arm can have been
    advantaged by the choice; and the target window brackets the 0.409 exp50 reports for its own
    uninformed arm, so the two models' actuators move weight direction by the same amount.
    """
    P = B.BCParams()
    st0 = B.build_state(CALIB_SEED, P)
    stF, _ = B.simulate(st0, P, n_dev, ei_homeostat="on", CL_mod=0.0,
                        rng=np.random.RandomState(CALIB_SEED * 7919 + 1))
    trace = []
    for _ in range(n_iter):
        mid = np.sqrt(lo * hi)
        arm = Arm("A2_uninformed_direction", stF, P, mid)
        stA, _ = B.simulate(stF, P, n_adult, ei_homeostat="off", hook=arm,
                            rng=np.random.RandomState(CALIB_SEED * 7919 + 2))
        path = arm.summary(stA)["perp_path_rel_mean"]
        trace.append({"xi": float(mid), "perp_path_rel_mean": float(path)})
        if path < XI_TARGET_PATH[0]:
            lo = mid
        elif path > XI_TARGET_PATH[1]:
            hi = mid
        else:
            break
    best = min(trace, key=lambda r: abs(r["perp_path_rel_mean"] - np.mean(XI_TARGET_PATH)))
    return best["xi"], {"calibration_seed": CALIB_SEED, "target_window": list(XI_TARGET_PATH),
                        "trace": trace, "chosen_xi": best["xi"],
                        "achieved_perp_path": best["perp_path_rel_mean"],
                        "in_window": bool(XI_TARGET_PATH[0] <= best["perp_path_rel_mean"]
                                          <= XI_TARGET_PATH[1])}


# --------------------------------------------------------------------------------------------
# statistics and verdict
# --------------------------------------------------------------------------------------------

def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    t, p = ttest_rel(a, b)
    try:
        W, pw = wilcoxon(a, b, zero_method="wilcox", mode="exact")
        null = "exact"
    except Exception:
        W, pw = wilcoxon(a, b)
        null = "approx"
    sd = float(np.std(d, ddof=1))
    return {"delta": float(np.mean(d)), "sem_diff": float(sd / np.sqrt(len(d))),
            "sd_diff": sd, "t": float(t), "df": len(d) - 1, "p_t": float(p),
            "W": float(W), "p_wilcoxon": float(pw), "wilcoxon_null": null,
            "cohen_dz": float(np.mean(d) / sd) if sd > 0 else None, "n": len(d)}


def holm(pvals):
    idx = np.argsort(pvals)
    m = len(pvals)
    out = np.empty(m)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (m - r) * pvals[i])
        out[i] = min(1.0, run)
    return out


def summarise(per_seed, arms, decl):
    base = np.array([s["arms"][BASELINE_ARM]["recovery_identity"] for s in per_seed])
    summary = {}
    ladder_names = [f"LK{k}" for k in K_LADDER]
    raw_p = {}
    for name in arms:
        ri = np.array([s["arms"][name]["recovery_identity"] for s in per_seed])
        rs = np.array([s["arms"][name]["recovery_scalar"] for s in per_seed])
        rec = {"arm": name,
               "identity_recovery_mean": float(ri.mean()),
               "identity_recovery_sem": float(ri.std(ddof=1) / np.sqrt(len(ri))),
               "identity_seeds_clearing_threshold": int((ri > THRESH).sum()),
               "scalar_recovery_mean": float(rs.mean()),
               "scalar_recovery_sem": float(rs.std(ddof=1) / np.sqrt(len(rs))),
               "scalar_seeds_clearing_threshold": int((rs > THRESH).sum()),
               "perp_path_rel_mean": float(np.mean([s["arms"][name]["perp_path_rel_mean"]
                                                    for s in per_seed])),
               "direction_turn_deg_median": float(np.median(
                   [s["arms"][name]["direction_turn_deg_median"] for s in per_seed])),
               "n_broke": int(sum(s["arms"][name]["broke"] for s in per_seed))}
        if name.startswith("LK"):
            K = int(name[2:])
            ves = [s["reference"]["variance_explained"][str(K)] for s in per_seed]
            rec["K"] = K
            rec["target_variance_explained"] = float(np.mean(ves))
        if name != BASELINE_ARM:
            rec["vs_baseline_identity"] = paired(ri, base)
            rec["vs_baseline_scalar"] = paired(
                rs, np.array([s["arms"][BASELINE_ARM]["recovery_scalar"] for s in per_seed]))
            if name in ladder_names:
                raw_p[name] = rec["vs_baseline_identity"]["p_t"]
        summary[name] = rec

    if raw_p:
        names = list(raw_p)
        adj = holm([raw_p[n] for n in names])
        for n, p in zip(names, adj):
            summary[n]["vs_baseline_identity"]["p_t_holm"] = float(p)

    # ---- the pre-declared readings ----
    full = f"LK{K_LADDER[-1]}"
    pc = summary[full]["identity_recovery_mean"]
    positive_control = {"statistic": "identity recovery of the full-rank rung " + full,
                        "value": pc, "requirement": "> 0.10", "passed": bool(pc > 0.10)}

    a3 = summary["A3_one_scalar_structure_error"]
    a3_sig = a3["vs_baseline_identity"]["p_t"] < 0.05 and a3["vs_baseline_identity"]["delta"] > 0
    if a3["scalar_recovery_mean"] < THRESH:
        r1 = "AMBIGUOUS"
    elif a3["identity_recovery_mean"] >= THRESH and a3_sig:
        r1 = "REFUTES"
    elif a3["identity_recovery_mean"] < THRESH and not a3_sig:
        r1 = "SUPPORTS"
    else:
        r1 = "AMBIGUOUS"

    a2 = summary["A2_uninformed_direction"]
    a2_sig = a2["vs_baseline_identity"]["p_t"] < 0.05 and a2["vs_baseline_identity"]["delta"] > 0
    if a2["direction_turn_deg_median"] < 1.0:
        r2 = "VACUOUS"
    elif a2["identity_recovery_mean"] >= THRESH and a2_sig:
        r2 = "REFUTES"
    elif not a2_sig:
        r2 = "SUPPORTS"
    else:
        r2 = "AMBIGUOUS"

    v_star, k_star = None, None
    for K in K_LADDER:
        n = f"LK{K}"
        s = summary[n]
        if (s["identity_recovery_mean"] > THRESH
                and s["vs_baseline_identity"]["p_t_holm"] < 0.05
                and s["vs_baseline_identity"]["delta"] > 0):
            v_star, k_star = s["target_variance_explained"], K
            break
    if not positive_control["passed"]:
        r3 = "LADDER_INOPERATIVE"
    elif v_star is None:
        r3 = "REFUTES_NOT_REPRODUCED"
    elif v_star <= 0.35:
        r3 = "REFUTES_CHEAP"
    elif 0.50 <= v_star <= 0.95:
        r3 = "SUPPORTS"
    else:
        r3 = "AMBIGUOUS"

    k0 = summary[f"LK{K_LADDER[0]}"]["identity_recovery_mean"]
    r4 = "SUPPORTS" if k0 < 0 else "DOES_NOT_SUPPORT"
    dkeys = ["f_cellspecific_of_target", "deficit_participation_ratio",
             "target_participation_ratio", "scalar_arm_alignment_with_deficit"]
    post_hoc = {k: float(np.mean([s["reference"]["post_hoc_diagnostics"][k]
                                  for s in per_seed])) for k in dkeys}
    post_hoc["post_hoc"] = True

    moving = [a for a in arms if summary[a]["perp_path_rel_mean"] > 0]
    mpaths = [summary[a]["perp_path_rel_mean"] for a in moving]
    matching = {"arms": moving, "realised_perp_path_rel_mean": mpaths,
                "min": float(min(mpaths)), "max": float(max(mpaths)),
                "max_over_min": float(max(mpaths) / min(mpaths)) if min(mpaths) > 0 else None,
                "requirement": "every direction-moving arm must travel a comparable orthogonal "
                               "path, else an informed arm could win on step size rather than "
                               "on information",
                "exp50_own_arms_for_reference": [0.4088, 0.41302, 0.08601, 0.26643]}

    verdict = {"positive_control": positive_control,
               "magnitude_matching_check": matching,
               "post_hoc_structural_diagnostics": post_hoc,
               "R1_sharpens_without_placing": {
                   "reading": r1, "scalar_recovery": a3["scalar_recovery_mean"],
                   "identity_recovery": a3["identity_recovery_mean"],
                   "identity_vs_baseline_p_t": a3["vs_baseline_identity"]["p_t"]},
               "R2_uninformed_actuation_is_useless": {
                   "reading": r2,
                   "direction_turn_deg_median": a2["direction_turn_deg_median"],
                   "perp_path_rel_mean": a2["perp_path_rel_mean"],
                   "identity_recovery": a2["identity_recovery_mean"],
                   "identity_vs_baseline_p_t": a2["vs_baseline_identity"]["p_t"]},
               "R3_information_threshold": {
                   "reading": r3, "K_star": k_star, "V_star": v_star,
                   "full_rank_K": K_LADDER[-1],
                   "ladder_variance_explained": {f"LK{k}": summary[f"LK{k}"]
                                                 ["target_variance_explained"]
                                                 for k in K_LADDER}},
               "R4_partial_information_is_destructive": {
                   "reading": r4, "lowest_rung_identity_recovery": k0}}
    readings = [r1, r2, r3]
    verdict["generalisation"] = (
        "SUPPORTED" if all(r == "SUPPORTS" for r in readings)
        else ("NOT_ESTABLISHED" if r3 == "LADDER_INOPERATIVE"
              else ("REFUTED" if any(r.startswith("REFUTES") for r in readings)
                    else "PARTIAL")))
    return summary, verdict


# --------------------------------------------------------------------------------------------

def make_figure(per_seed, summary, verdict, path):
    """Two panels at the journal page width, so authored point sizes are printed point sizes.

    The pre-declared readings are NOT drawn into the figure: they belong in the caption, and text
    boxes inside a panel are the thing that forces a figure to be authored wide and its type
    small.  See analysis/foreign/figstyle.py.
    """
    FS.use()
    ves = np.array([summary[f"LK{k}"]["target_variance_explained"] for k in K_LADDER]) * 100
    ident = [summary[f"LK{k}"]["identity_recovery_mean"] for k in K_LADDER]
    isem = [summary[f"LK{k}"]["identity_recovery_sem"] for k in K_LADDER]
    scal = [summary[f"LK{k}"]["scalar_recovery_mean"] for k in K_LADDER]
    ssem = [summary[f"LK{k}"]["scalar_recovery_sem"] for k in K_LADDER]

    fig, ax = plt.subplots(1, 2, figsize=(FS.PAGE_W_IN, 2.9))
    a = ax[0]
    a.axhline(0, color="0.72", lw=.6)
    a.axhline(THRESH, color="#c0392b", lw=.9, ls="--")
    a.errorbar(ves, ident, yerr=isem, marker="o", ms=3.4, color="#1f6fb4",
               label="map identity")
    a.errorbar(ves, scal, yerr=ssem, marker="s", ms=3.4, color="#d98c00",
               label="orientation selectivity")
    a.set_xlabel("target variance observed (%)")
    a.set_ylabel("recovery of the frozen deficit")
    a.set_title("a  information ladder", loc="left")
    a.legend(loc="best")

    a = ax[1]
    names = [BASELINE_ARM, "A1c_published_homeostat_on", "A2_uninformed_direction",
             "A3_one_scalar_structure_error", f"LK{K_LADDER[-1]}"]
    short = ["published\nadult", "homeostat\non", "random\ndirection", "one\nscalar",
             "full\ntarget"]
    xs = np.arange(len(names))
    a.axhline(0, color="0.72", lw=.6)
    a.axhline(THRESH, color="#c0392b", lw=.9, ls="--")
    a.bar(xs - .19, [summary[n]["identity_recovery_mean"] for n in names], width=.36,
          yerr=[summary[n]["identity_recovery_sem"] for n in names], color="#1f6fb4",
          label="identity", error_kw=dict(lw=.7))
    a.bar(xs + .19, [summary[n]["scalar_recovery_mean"] for n in names], width=.36,
          yerr=[summary[n]["scalar_recovery_sem"] for n in names], color="#d98c00",
          label="selectivity", error_kw=dict(lw=.7))
    a.set_xticks(xs)
    a.set_xticklabels(short)
    a.set_ylabel("recovery")
    a.set_title("b  arms, by what each observes", loc="left")
    a.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=FS.RENDER_DPI)
    plt.close(fig)
    return FS.typography_record(FS.PAGE_W_IN)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    seeds = SEEDS[:2] if args.quick else SEEDS
    n_dev = 4000 if args.quick else N_DEV
    n_adult = 4000 if args.quick else N_ADULT

    t0 = time.time()
    with io.open(DECL_JSON, encoding="utf-8") as fh:
        decl = json.load(fh)

    verif = [B.verify_against_published(s) for s in (1, 2)]
    xi, calib = calibrate_xi(n_dev, n_adult)
    print(f"declared single gain xi = {xi:.5g} (orthogonal path "
          f"{calib['achieved_perp_path']:.3f} on the calibration seed, "
          f"in window {calib['in_window']})", flush=True)

    jobs = [(s, xi, ARMS, n_dev, n_adult) for s in seeds]
    if args.workers > 1 and len(jobs) > 1:
        with Pool(min(args.workers, len(jobs))) as pool:
            per_seed = pool.map(run_seed, jobs)
    else:
        per_seed = [run_seed(j) for j in jobs]
    per_seed.sort(key=lambda r: r["seed"])

    summary, verdict = summarise(per_seed, ARMS, decl)

    out = {
        "experiment": "exp57_foreign_bonoclopath",
        "question": "Does the information requirement for repairing a frozen developmental map "
                    "hold in a published critical-period network the author did not write?",
        "model": {"accession": B.ACCESSION,
                  "citation": "Bono J, Clopath C (2019) Synaptic plasticity onto inhibitory "
                              "neurons as a mechanism for ocular dominance plasticity. PLoS "
                              "Comput Biol 15(3):e1006834",
                  "modeldb_citation": "McDougal RA et al. (2017) J Comput Neurosci 42:1-10",
                  "reference_status": "UNVERIFIED -- the article was not opened; author list, "
                                      "journal, volume and DOI were read from ModelDB's own "
                                      "paper record, not from a web search",
                  "ran_unmodified": True,
                  "published_definition_of_adult": "f_e_to_i_plasticity commented out, i.e. the "
                                                   "inhibitory homeostatic rule is switched off; "
                                                   "run_fig6_fase1_adult.py vs _preCP.py",
                  "objective_that_still_runs_in_adulthood": "one scalar firing-rate error per "
                                                            "excitatory cell, driving inhibitory "
                                                            "weights (f_i_to_e_plasticity)"},
        "transcription_verification": verif,
        "prereg": {"declaration_file": "results/exp57_declaration.json",
                   "declared_utc": decl["written_utc"],
                   "threshold": THRESH, "K_ladder": K_LADDER, "baseline_arm": BASELINE_ARM},
        "settings": {"seeds": seeds, "calibration_seed": CALIB_SEED, "n_dev": n_dev,
                     "n_adult": n_adult, "probe_every": PROBE_EVERY, "arms": ARMS,
                     "quick": bool(args.quick),
                     "insult": "published contralateral monocular deprivation (CL_mod = "
                               "depr_value = 0) throughout development, with the published "
                               "inhibitory homeostat ON, so the insult is the deprivation and "
                               "not a disabled controller",
                     "development_length_selection": "results/exp57_devlength_selection.json",
                     "why_this_development_length":
                         "chosen by exp57_devlength_selection.py from the published range "
                         "(the deposit itself simulates 2,000 steps in development and 50,001 in "
                         "deprivation), by a rule that uses only properties of the typical and "
                         "frozen phenotypes and no arm outcome: the frozen deficit must reach a "
                         "quarter of the distance to an unrelated seed's map, and the typical "
                         "phenotype's own map must drift less during the adult phase than the "
                         "deficit is large."},
        "xi_calibration_declared_single_gain": calib,
        "xi_calibration_per_seed": {
            "why": "the single declared gain failed its own stated purpose; see "
                   "calibrate_xi_on_state",
            "per_seed": {str(r["seed"]): {"xi": r["reference"]["xi_seed"],
                                          "achieved_perp_path":
                                              r["reference"]["xi_calibration_this_seed"]
                                              ["achieved_perp_path"],
                                          "in_window":
                                              r["reference"]["xi_calibration_this_seed"]
                                              ["in_window"]}
                         for r in per_seed},
            "all_in_window": all(r["reference"]["xi_calibration_this_seed"]["in_window"]
                                 for r in per_seed)},
        "primary_actuator": PRIMARY_ACTUATOR,
        "ffw_negative_control": {
            "why": "Bono and Clopath's claim is that ocular dominance plasticity is mediated by "
                   "plasticity onto inhibitory neurons, so the feedforward excitatory weights "
                   "are not where an L2/3 cell's eye preference is stored; this control measures "
                   "that rather than assuming it",
            "arms": {a: {"recovery_identity_mean":
                         float(np.mean([r["ffw_control"][a]["recovery_identity"]
                                        for r in per_seed])),
                         "recovery_scalar_mean":
                         float(np.mean([r["ffw_control"][a]["recovery_scalar"]
                                        for r in per_seed])),
                         "perp_path_rel_mean":
                         float(np.mean([r["ffw_control"][a]["perp_path_rel_mean"]
                                        for r in per_seed]))}
                     for a in FFW_CONTROL_ARMS}},
        "oracle_gain_sweep": {
            "why": "a positive control that fails must be bounded by measurement, not assumed: "
                   "this asks whether an oracle handed the ENTIRE target map repairs identity at "
                   "ANY gain, on either actuator",
            "seed": per_seed[0]["seed"], "gains": ORACLE_GAIN_SWEEP,
            "rows": per_seed[0]["oracle_gain_sweep"],
            "best_identity_recovery_any_gain_any_actuator":
                (max(r["recovery_identity"]
                     for act in per_seed[0]["oracle_gain_sweep"]
                     for r in per_seed[0]["oracle_gain_sweep"][act])
                 if per_seed[0]["oracle_gain_sweep"] else None)},
        "wiring_decomposition": {
            k: float(np.mean([r["reference"]["wiring_decomposition"][k] for r in per_seed]))
            for k in ("identity_of_wiring_only_vs_typical",
                      "identity_of_wiring_only_vs_frozen",
                      "cell_specific_variance_explained_by_wiring")},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "per_seed": per_seed,
        "summary": summary,
        "verdict": verdict,
        "wall_clock_s": time.time() - t0,
    }
    out["figure_typography"] = make_figure(per_seed, summary, verdict, OUT_FIG)
    with io.open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, allow_nan=False)
    print(json.dumps(verdict, indent=1))
    print(f"wrote {OUT_JSON}\nwrote {OUT_FIG}\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
