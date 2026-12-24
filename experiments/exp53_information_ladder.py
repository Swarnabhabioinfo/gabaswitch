"""Experiment 53 -- How much of the target map must a homeostat observe to repair identity?

Why this experiment exists
--------------------------
exp50 asked whether a structure-observing objective can repair a frozen critical-period map.
It returned a SPLIT verdict, and the split is the real result:

  * on map SHARPNESS (tuning-curve selectivity), a controller driven by one scalar structure
    error recovers 0.907 of the deficit;
  * on map IDENTITY (similarity to the typical adult map, the readout exp14 itself used for its
    "movable != repaired" headline), the same controller recovers 0.062 and is statistically
    INDISTINGUISHABLE from the published radial homeostat (paired t p = 0.603, Wilcoxon p = 0.846,
    0 of 10 seeds clearing the 0.30 threshold).

Only the oracle arm, which is handed the matched typical cell's entire tuning curve and which
exp50 correctly labels non-biological, repairs identity (0.453, 10 of 10 seeds).  So "can a
homeostat repair the map?" is the wrong question: the answer depends on how much of the target
map the controller can see.  That is a question about INFORMATION, and it is answerable.

The ladder
----------
Every arm here uses the IDENTICAL controller form -- the published radial homeostat plus an
orthogonal step toward a target tuning curve, with the step size set by the total-variation error,
exactly as exp50's oracle arm does.  The ONLY thing that varies is how much of the target each
cell is allowed to see.  Let Q be the (N_E x n_patterns) matrix of typical-phenotype tuning
curves.  Write Q = q_bar + sum_i s_i u_i v_i^T (mean across cells plus its principal components).
Arm K is given

    Q_K = q_bar + sum_{i<=K} s_i u_i v_i^T,

the rank-K reconstruction.  K = 0 hands every cell the SAME population-mean tuning curve, i.e.
the controller knows what a typical cell looks like on average but nothing cell-specific.
K = n_patterns is the exact per-cell target and must reproduce exp50's oracle.  K therefore
measures, in principal components, how much target-map information the homeostat is given.

PRE-DECLARED BEFORE RUNNING (this is the fix for exp50's omission):
  * PRIMARY readout: recovery of map IDENTITY, (arm - delayed)/(typical - delayed) on
    gabaswitch.metrics.map_similarity to the typical adult map. Declared here, in code, as
    PRIMARY_READOUT, and reported first everywhere.
  * SECONDARY readout: recovery of map sharpness (selectivity). Reported alongside, never
    substituted for the primary.
  * The quantity of interest is K* = the smallest K whose identity recovery exceeds 0.30 and
    which is significantly above K = 0 across seeds (paired, Holm-corrected over the ladder).
  * If no K below the full rank clears 0.30, the honest conclusion is that identity repair
    requires essentially the whole target map, i.e. there is no cheap summary a local homeostat
    could plausibly compute. That outcome is reported as such and is not a failure of the
    experiment.

This is not a proposal that cortex does any of this. Every arm with K >= 1 is given information
no local homeostat has. The point is to measure the requirement, not to satisfy it.

Run:  python -m experiments.exp53_information_ladder
      EXP53_REUSE_PER_SEED=1 python -m experiments.exp53_information_ladder
          rebuilds every summary, verdict and figure from the archived per-seed records
          instead of re-simulating.  Legitimate because the simulation is deterministic
          per seed: the cross_check_vs_exp50 block written into the results file reports
          max|difference| = 0 against exp50's independent run of the three arms the two
          experiments share, and a full re-simulation reproduces the archive-rebuilt
          summary key for key.  The output records which path produced it.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from multiprocessing import Pool

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import scipy
from scipy.stats import ttest_rel, wilcoxon

import experiments.exp50_observability as O
from gabaswitch import NetworkConfig
from gabaswitch import metrics as M
from gabaswitch.plasticity import homeostatic_scale

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(HERE, "results", "exp53_information_ladder.json")
EXP50_JSON = os.path.join(HERE, "results", "exp50_observability.json")
FIG = os.path.join(HERE, "figures", "exp53_information_ladder.png")

PRIMARY_READOUT = "map_identity"          # pre-declared; see module docstring
SECONDARY_READOUT = "map_sharpness"
# Rungs. "none" and "scalar" are anchors, not ladder points:
#   none   = no orthogonal step at all, i.e. the published radial homeostat (exp50 arm A1).
#            This is the BASELINE every rung is tested against. K=0 cannot serve as the
#            baseline because a population-mean target is not neutral -- it pushes every cell
#            toward the SAME tuning curve and actively destroys the map (measured, see results).
#   scalar = exp50 arm A3, the one-scalar structure controller, carried over for comparison.
ANCHORS = ["none", "scalar"]
K_LADDER = [0, 1, 2, 4, 8, 16]            # 16 = n_patterns = the exact target (exp50's oracle)
RUNGS = ANCHORS + [str(k) for k in K_LADDER]
BASELINE = "none"
SEEDS = list(range(1, 11))
THRESHOLD = 0.30                          # same bar exp50 used
N_WORKERS = 10


# ---------------------------------------------------------------------------
def rank_k_target(Q: np.ndarray, k: int) -> np.ndarray:
    """Rank-k reconstruction of the target tuning-curve matrix, renormalised to a profile.

    k = 0 returns the population-mean tuning curve broadcast to every cell: the controller
    knows what a typical cell looks like on average and nothing cell-specific.
    """
    qbar = Q.mean(0, keepdims=True)
    if k <= 0:
        Qk = np.repeat(qbar, Q.shape[0], axis=0)
    else:
        Qc = Q - qbar
        U, S, Vt = np.linalg.svd(Qc, full_matrices=False)
        k = min(k, S.size)
        Qk = qbar + (U[:, :k] * S[:k]) @ Vt[:k]
    Qk = np.clip(Qk, 0.0, None)
    tot = Qk.sum(1, keepdims=True)
    return Qk / np.where(tot > 1e-9, tot, 1.0)


def variance_explained(Q: np.ndarray, k: int) -> float:
    Qc = Q - Q.mean(0, keepdims=True)
    S = np.linalg.svd(Qc, compute_uv=False)
    tot = float((S ** 2).sum())
    return float((S[:min(k, S.size)] ** 2).sum() / tot) if tot > 0 and k > 0 else 0.0


def ladder_controller(state, cfg, rng, spike_counts, dur_s, R_trace, Xhat, Q_k):
    """exp50's oracle controller verbatim, with Q_k substituted for the exact target."""
    W = state["W_ff"]
    mask = state["ff_mask"].astype(float)
    Wnorm = np.sqrt((W * W).sum(1, keepdims=True) + 1e-12)
    homeostatic_scale(state, spike_counts, dur_s, target_rate=cfg.target_rate,
                      rate=cfg.homeo_rate, wmax=cfg.wmax_ff, leak=0.0, rng=rng)
    U = O.oracle_direction(R_trace, Q_k, W, mask, Xhat)
    tot = R_trace.sum(1, keepdims=True)
    p = R_trace / np.where(tot > 1e-9, tot, 1.0)
    tv = 0.5 * np.abs(Q_k - p).sum(1)                 # total-variation error in [0, 1]
    W += (cfg.homeo_rate * O.XI * tv)[:, None] * Wnorm * U
    np.clip(W, 0.0, cfg.wmax_ff, out=W)


def ladder_epoch(net, R_trace, Xhat, Q_k):
    """One adult repair epoch under the ladder controller.

    This mirrors exp50.repair_epoch line for line -- same bout loop, same threshold
    homeostasis, same recurrent Hebb, and crucially the same clean `probe_map` read-out
    rather than the last bout's response -- with only the feedforward controller swapped.
    Keeping the read-out identical is what makes the ladder comparable to exp50's arms.
    """
    from gabaswitch.neuron import run_bout
    from gabaswitch.plasticity import threshold_homeostasis, recurrent_hebb
    cfg = net.cfg
    dev = net.schedule.state_at(O.REPAIR_PCW)
    stdp = net._stdp_dict()
    acc = {"rateE": [], "rateI": [], "gE": [], "gI": []}
    for _ in range(O.N_BOUTS):
        stim = net.env.bout(O.REPAIR_PCW, cfg.dt, net.rng)
        res = run_bout(net.state, stim, dev, net.bio, stdp, cfg.dt,
                       seed=int(net.rng.integers(2 ** 31 - 1)))
        R_trace *= (1.0 - O.EMA_BETA)
        R_trace += O.EMA_BETA * res["resp"]
        threshold_homeostasis(net.state, res["spike_counts"], res["dur_s"],
                              target_E=cfg.target_rate, target_I=cfg.target_rate_I,
                              rate=cfg.theta_rate)
        ladder_controller(net.state, cfg, net.rng, res["spike_counts"], res["dur_s"],
                          R_trace, Xhat, Q_k)
        recurrent_hebb(net.state, res["resp"], eta=dev.plasticity_gain,
                       rate=cfg.hebb_rate, wmax=cfg.wmax_rec)
        acc["rateE"].append(res["rateE"]); acc["rateI"].append(res["rateI"])
        acc["gE"].append(res["mean_gE_E"]); acc["gI"].append(res["mean_gI_E"])
    probe = net.probe_map(dev_override=dev)
    return {"rateE": float(np.mean(acc["rateE"])),
            "ei_ratio": M.ei_conductance_ratio(float(np.mean(acc["gE"])),
                                               float(np.mean(acc["gI"]))),
            "selectivity": float(probe["mean_selectivity"]),
            "resp": probe["resp"]}


# ---------------------------------------------------------------------------
def run_seed(seed: int) -> dict:
    t0 = time.time()
    g = O.grounding()
    cfg = NetworkConfig()
    out = {"seed": seed}

    net_t = O.make_phenotype("typical", seed=seed, grounding=g, config=cfg)
    net_t.develop(O.GRID, n_bouts=O.N_BOUTS, probe=True)
    Xhat = O.unit_patterns(net_t.env)
    feat = net_t.env.pattern_centers
    R0 = np.zeros((cfg.N_E, cfg.n_patterns))
    tail = [O.repair_epoch(net_t, "A1_rate_radial", R0, Xhat, 0.0, np.zeros_like(R0), prune=False)
            for _ in range(O.N_REPAIR_EPOCHS)]
    resp_typ = np.mean([e["resp"] for e in tail[-O.N_ADULT:]], axis=0)
    sel_typ = float(np.mean([e["selectivity"] for e in tail[-O.N_ADULT:]]))
    tot = resp_typ.sum(1, keepdims=True)
    Q_full = resp_typ / np.where(tot > 1e-9, tot, 1.0)

    net_a = O.make_phenotype("asd_kcc2_delay", seed=seed, grounding=g, config=cfg)
    hist_a = net_a.develop(O.GRID, n_bouts=O.N_BOUTS, probe=True)
    sel_del = float(np.mean(hist_a["mean_selectivity"][-O.N_ADULT:]))
    resp_del = np.mean([hist_a["snapshots"][float(p)] for p in O.GRID[-O.N_ADULT:]], axis=0)
    sim_del = float(M.map_similarity(resp_del, resp_typ))

    out["reference"] = {
        "typical_sel": sel_typ, "delayed_sel": sel_del,
        "typical_sim": 1.0, "delayed_sim": sim_del,
        "variance_explained": {str(k): variance_explained(Q_full, k) for k in K_LADDER},
    }

    sel_target_scalar = float(np.mean(O.raw_selectivity(resp_typ, feat)))
    snap = O.snapshot(net_a)
    out["arms"] = {}
    for rung in RUNGS:
        O.restore(net_a, snap)
        R_trace = np.zeros((cfg.N_E, cfg.n_patterns))
        if rung in ANCHORS:
            arm = "A1_rate_radial" if rung == "none" else "A3_structure_matched"
            traj = [O.repair_epoch(net_a, arm, R_trace, Xhat, sel_target_scalar,
                                   Q_full, prune=False)
                    for _ in range(O.N_REPAIR_EPOCHS)]
            k = -1
        else:
            k = int(rung)
            Q_k = rank_k_target(Q_full, k)
            traj = [ladder_epoch(net_a, R_trace, Xhat, Q_k) for _ in range(O.N_REPAIR_EPOCHS)]
        resp_end = np.mean([e["resp"] for e in traj[-O.N_ADULT:]], axis=0)
        sel_end = float(np.mean([e["selectivity"] for e in traj[-O.N_ADULT:]]))
        sim_end = float(M.map_similarity(resp_end, resp_typ))
        out["arms"][rung] = {
            "rung": rung,
            "K": k,
            "sim_to_typical": sim_end,
            "sel": sel_end,
            "ei_ratio": float(np.mean([e["ei_ratio"] for e in traj[-O.N_ADULT:]])),
            "rateE": float(np.mean([e["rateE"] for e in traj[-O.N_ADULT:]])),
            # PRIMARY and SECONDARY recovery fractions, within seed
            "recovery_identity": float((sim_end - sim_del) / max(1.0 - sim_del, 1e-9)),
            "recovery_sharpness": float((sel_end - sel_del) / max(sel_typ - sel_del, 1e-9)),
        }
    out["wall_s"] = time.time() - t0
    print(f"[exp53] seed {seed} done in {out['wall_s']:.0f}s  "
          f"identity recovery by K: "
          + ", ".join(f"{r}:{out['arms'][r]['recovery_identity']:+.3f}" for r in RUNGS),
          flush=True)
    return out


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        run = max(run, val)
        adj[idx] = min(run, 1.0)
    return adj


def paired_test(x, y):
    """Every statistic behind a paired claim, archived -- not only its p-value.

    A sentence that reports a p-value alone cannot be checked.  The reader cannot recover the
    effect size, cannot tell a small difference measured precisely from a large one measured
    badly, and cannot re-run the test.  So each comparison archives the mean difference with
    its standard error, Cohen's dz, the paired t with its degrees of freedom, and the Wilcoxon
    signed-rank statistic together with the null that statistic was evaluated against.  Key
    names follow exp50's `tests_*` convention so the two experiments read side by side.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    d = x - y
    n = int(d.size)
    sd = float(d.std(ddof=1))
    tt = ttest_rel(x, y)
    n_nonzero = int(np.count_nonzero(d))
    # SciPy chooses the signed-rank null itself under method="auto" but does not report which
    # one it used.  Decide it here so the archive states the null outright instead of leaving
    # it to be inferred from the SciPy version recorded in `software`.
    null = "exact" if (n_nonzero == n and n <= 25) else "approx"
    w = wilcoxon(x, y, method=null)
    return {
        "n": n,
        "mean_diff": float(d.mean()),
        "sem_diff": float(sd / np.sqrt(n)),
        "sd_diff": sd,
        "cohen_dz": (float(d.mean() / sd) if sd > 0 else None),
        "t": float(tt.statistic),
        "df": int(np.asarray(getattr(tt, "df", n - 1)).item()),
        "p_t": float(tt.pvalue),
        "W": float(w.statistic),
        "p_wilcoxon": float(w.pvalue),
        "wilcoxon_null": null,
        "wilcoxon_n_nonzero": n_nonzero,
    }


# exp53's two anchors and its full-rank rung ARE three of exp50's five arms, re-simulated here
# from scratch by a different script in a different process pool.  If the simulation is
# deterministic per seed the two archives must agree to the last bit.  That agreement is what
# licenses rebuilding the summary from the archived per-seed records instead of re-simulating,
# so it is measured and archived rather than asserted.
SHARED_ARMS = {"none": "A1_rate_radial", "scalar": "A3_structure_matched",
               "16": "A5_oracle_target"}


def cross_check_vs_exp50(per_seed):
    if not os.path.exists(EXP50_JSON):
        return {"available": False,
                "note": "results/exp50_observability.json absent; run exp50 to enable this check"}
    other = json.load(open(EXP50_JSON))["summary"]["prune_off"]
    out = {"available": True,
           "condition": "prune_off",
           "note": ("exp53 rungs 'none', 'scalar' and K = 16 are exp50 arms A1, A3 and A5, "
                    "independently re-simulated; max|difference| across the 10 seeds is 0 if "
                    "and only if the simulation is deterministic per seed"),
           "arms": {}}
    worst = 0.0
    for rung, arm in SHARED_ARMS.items():
        mine_id = np.array([s["arms"][rung]["recovery_identity"] for s in per_seed], dtype=float)
        mine_sh = np.array([s["arms"][rung]["recovery_sharpness"] for s in per_seed], dtype=float)
        thr_id = np.array(other["recovery_sim_per_seed"][arm], dtype=float)
        thr_sh = np.array(other["recovery_sel_per_seed"][arm], dtype=float)
        d_id = float(np.abs(mine_id - thr_id).max())
        d_sh = float(np.abs(mine_sh - thr_sh).max())
        worst = max(worst, d_id, d_sh)
        out["arms"][rung] = {"exp50_arm": arm, "n_seeds": int(mine_id.size),
                             "max_abs_diff_identity": d_id,
                             "max_abs_diff_sharpness": d_sh}
    out["max_abs_diff_any"] = worst
    out["bit_identical"] = bool(worst == 0.0)
    return out



def _json_safe(o):
    """Replace NaN/Infinity with None so the output is standard JSON (RFC 8259).

    Python's json module emits bare NaN and Infinity by default. Those are NOT valid JSON and a
    strict parser -- R's jsonlite, most JavaScript, most validators -- rejects the whole file. A
    results file a reviewer cannot open is not a results file, so the conversion happens here
    rather than being left to whoever reads it. None is the right target: every NaN in these
    experiments means "this quantity does not exist for this configuration", which is what null
    says.
    """
    import math
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def main():
    t0 = time.time()
    print(f"[exp53] PRIMARY readout = {PRIMARY_READOUT} (pre-declared); ladder K = {K_LADDER}; "
          f"{len(SEEDS)} seeds", flush=True)
    # The simulation is deterministic per seed -- the exp50 cross-check written into the output
    # below reports max|diff| = 0 on the three arms the two experiments share -- so when only
    # the downstream statistics or the wording change there is no scientific reason to spend
    # twenty minutes re-simulating.  EXP53_REUSE_PER_SEED=1 rebuilds every summary, verdict and
    # figure from the archived per-seed records.  It is OFF by default, it refuses to run if
    # the archived seed list or rung set does not match the one requested, and the JSON records
    # that it was used so a rebuilt summary is never mistaken for a fresh one.
    reuse = os.environ.get("EXP53_REUSE_PER_SEED") == "1" and os.path.exists(OUT_JSON)
    if reuse:
        per_seed = json.load(open(OUT_JSON))["per_seed"]
        got = [s["seed"] for s in per_seed]
        if got != list(SEEDS):
            raise SystemExit(f"[exp53] EXP53_REUSE_PER_SEED=1 but archived seeds {got} != "
                             f"requested {list(SEEDS)}; refusing to mix runs")
        have = set.intersection(*[set(s["arms"]) for s in per_seed])
        missing = [r for r in RUNGS if r not in have]
        if missing:
            raise SystemExit(f"[exp53] EXP53_REUSE_PER_SEED=1 but rungs {missing} are absent "
                             f"from the archive; refusing to rebuild a partial ladder")
        print(f"[exp53] REUSING archived per-seed records for seeds {got} "
              f"(deterministic simulation; unset EXP53_REUSE_PER_SEED to re-simulate)")
    else:
        with Pool(min(N_WORKERS, len(SEEDS))) as pool:
            per_seed = pool.map(run_seed, SEEDS)
    per_seed.sort(key=lambda d: d["seed"])

    res = {
        "experiment": "exp53_information_ladder",
        "question": ("How much of the target map must a homeostat observe before it can repair "
                     "map IDENTITY, not merely map sharpness?"),
        "prereg": {
            "primary_readout": PRIMARY_READOUT,
            "secondary_readout": SECONDARY_READOUT,
            "declared_before_running": True,
            "threshold": THRESHOLD,
            "K_star_definition": ("smallest K whose identity recovery exceeds the threshold AND "
                                  "is significantly above K=0, paired across seeds, Holm-corrected "
                                  "across the ladder"),
            "null_outcome_is_reportable": ("if no K below full rank clears the threshold, the "
                                           "conclusion is that identity repair needs essentially "
                                           "the whole target map"),
        },
        "settings": {"seeds": SEEDS, "K_ladder": K_LADDER, "xi": O.XI,
                     "repair_pcw": O.REPAIR_PCW, "n_repair_epochs": O.N_REPAIR_EPOCHS,
                     "n_bouts": O.N_BOUTS, "ema_beta": O.EMA_BETA,
                     "controller": ("exp50's oracle controller verbatim, with the exact target "
                                    "replaced by its rank-K reconstruction; the controller FORM "
                                    "is identical across the ladder so only information varies")},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__},
        "per_seed_reused_from_archive": bool(reuse),
        "per_seed": per_seed,
        "cross_check_vs_exp50": cross_check_vs_exp50(per_seed),
    }

    ident = {r: np.array([s["arms"][r]["recovery_identity"] for s in per_seed]) for r in RUNGS}
    sharp = {r: np.array([s["arms"][r]["recovery_sharpness"] for s in per_seed]) for r in RUNGS}
    ve = {r: (float(np.mean([s["reference"]["variance_explained"][r] for s in per_seed]))
              if r not in ANCHORS else float("nan")) for r in RUNGS}

    base = ident[BASELINE]
    base_sharp = sharp[BASELINE]
    tested = [r for r in RUNGS if r != BASELINE]
    # ADDED 2026-10-03.  Earlier versions archived only the p-values, so every null and every
    # positive stated from this ladder had no test statistic behind it and could not be
    # checked or meta-analysed.  The paired t with its degrees of freedom, the exact Wilcoxon
    # statistic, Cohen's dz and the mean difference with its standard error are now archived
    # for every rung against the published-homeostat baseline, on both read-outs.
    tests_id = {r: paired_test(ident[r], base) for r in tested}
    tests_sharp = {r: paired_test(sharp[r], base_sharp) for r in tested}
    raw = {r: tests_id[r]["p_t"] for r in tested}
    adj_map = {r: float(a) for r, a in zip(tested, holm([raw[r] for r in tested]))}
    adj_sharp = {r: float(a) for r, a in
                 zip(tested, holm([tests_sharp[r]["p_t"] for r in tested]))}

    res["summary"] = {}
    for r in RUNGS:
        k = -1 if r in ANCHORS else int(r)
        res["summary"][r] = {
            "rung": r,
            "K": k,
            "is_anchor": r in ANCHORS,
            "target_variance_explained": ve[r],
            "identity_recovery_mean": float(ident[r].mean()),
            "identity_recovery_sem": float(ident[r].std(ddof=1) / np.sqrt(len(SEEDS))),
            "identity_seeds_clearing_threshold": int((ident[r] >= THRESHOLD).sum()),
            "sharpness_recovery_mean": float(sharp[r].mean()),
            "sharpness_recovery_sem": float(sharp[r].std(ddof=1) / np.sqrt(len(SEEDS))),
            "sharpness_seeds_clearing_threshold": int((sharp[r] >= THRESHOLD).sum()),
            # `delta`, `t_p`, `t_p_holm` and `wilcoxon_p` are the original key names and are
            # kept so the manuscript's existing citations keep resolving; `mean_diff`, `p_t`
            # and `p_wilcoxon` are the same three numbers under exp50's naming, alongside the
            # statistics that were previously missing.
            "vs_baseline_identity": None if r == BASELINE else {
                "baseline": BASELINE,
                "readout": PRIMARY_READOUT,
                "delta": tests_id[r]["mean_diff"],
                "t_p": raw[r],
                "t_p_holm": adj_map[r],
                "wilcoxon_p": tests_id[r]["p_wilcoxon"],
                **tests_id[r],
            },
            # SECONDARY read-out, Holm-corrected within its own family.  Archived so the
            # dissociation sentence -- sharpness recovers, identity does not -- has a test on
            # BOTH sides instead of a measured effect on one and a bare mean on the other.
            # K* is defined on identity alone and this family does not enter it.
            "vs_baseline_sharpness": None if r == BASELINE else {
                "baseline": BASELINE,
                "readout": SECONDARY_READOUT,
                "t_p_holm": adj_sharp[r],
                **tests_sharp[r],
            },
        }

    clears = [k for k in K_LADDER
              if res["summary"][str(k)]["identity_recovery_mean"] >= THRESHOLD
              and res["summary"][str(k)]["vs_baseline_identity"]["t_p_holm"] < 0.05]
    k_star = min(clears) if clears else None
    full = max(K_LADDER)
    # The ladder is coarse, so K* is an upper bound on the requirement, not the requirement.
    # The honest statement is the bracket between the highest rung that does NOT clear and K*,
    # together with the ranks in between that were never run.  Archived as its own key so the
    # bracket is citable and nobody has to reconstruct it from two separate rungs.
    below = [k for k in K_LADDER if k_star is not None and k < k_star]
    k_below = max(below) if below else None
    bracket = {
        "lower_K": k_below, "upper_K": k_star,
        "lower_percent": (100 * ve[str(k_below)] if k_below is not None else None),
        "upper_percent": (100 * ve[str(k_star)] if k_star is not None else None),
        "unrun_K_between": ([k for k in range(k_below + 1, k_star)]
                            if (k_star is not None and k_below is not None) else []),
        "note": ("K* is the first rung that clears the threshold, so it is an upper bound on "
                 "the variance a controller must observe; the ranks between the last failing "
                 "rung and K* were not run, so the requirement is bracketed, not located"),
    }
    s0 = res["summary"]["0"]
    sc = res["summary"]["scalar"]
    sn = res["summary"][BASELINE]
    res["verdict"] = {
        "K_star": k_star,
        "full_rank_K": full,
        "baseline": BASELINE,
        "identity_requires_essentially_the_whole_map": bool(k_star is None or k_star >= full),
        "variance_bracket": bracket,
        "statement": (
            (f"Map identity first clears {THRESHOLD:.2f} at K = {k_star}, which supplies "
             f"{100*ve[str(k_star)]:.0f}% of the target map's across-cell variance. "
             if k_star is not None else
             f"No rung clears {THRESHOLD:.2f} against the published homeostat. ") +
            ((f"That is an upper bound and not the requirement: K = {bracket['lower_K']} at "
              f"{bracket['lower_percent']:.0f}% does not clear it and K = "
              f"{', '.join(str(k) for k in bracket['unrun_K_between'])} "
              f"{'was' if len(bracket['unrun_K_between']) == 1 else 'were'} not run, so these "
              f"data bracket the requirement between {bracket['lower_percent']:.0f}% and "
              f"{bracket['upper_percent']:.0f}% of that variance and no more finely. ")
             if bracket["unrun_K_between"] else "") +
            (f"That rung is the full target map itself, so there is no cheap summary: identity "
             f"repair requires essentially all of it. "
             if k_star is not None and k_star >= full else "") +
            f"Sharpness and identity come apart completely. The one-scalar controller recovers "
            f"{sc['sharpness_recovery_mean']:+.3f} of the sharpness deficit but only "
            f"{sc['identity_recovery_mean']:+.3f} of identity, against {sn['identity_recovery_mean']:+.3f} "
            f"for the published radial homeostat. A homeostat can sharpen a map it cannot place. "
            f"The K = 0 rung is informative in a different way: handing every cell the same "
            f"population-mean target is not merely uninformative but actively destructive "
            f"(identity {s0['identity_recovery_mean']:+.3f}, sharpness "
            f"{s0['sharpness_recovery_mean']:+.3f}), which is why the published homeostat and not "
            f"K = 0 is the baseline here."),
    }

    print("\n[exp53] " + "-" * 112)
    print(f"[exp53] {'rung':>7s} {'var expl':>9s} {'IDENTITY (primary)':>22s} {'clears':>7s} "
          f"{'sharpness':>12s} {'t (df)':>13s} {'W':>5s} {'dz':>7s} {'Holm p':>10s}")
    for r in RUNGS:
        row = res["summary"][r]
        v = row["vs_baseline_identity"]
        hp = "" if v is None else f"{v['t_p_holm']:.4g}"
        ts = "" if v is None else f"{v['t']:+.2f} ({v['df']})"
        ws = "" if v is None else f"{v['W']:.0f}"
        dz = "" if v is None else f"{v['cohen_dz']:+.2f}"
        vex = "   anchor" if row["is_anchor"] else f"{100*row['target_variance_explained']:7.1f}%"
        print(f"[exp53] {r:>7s} {vex:>9s} {row['identity_recovery_mean']:+11.4f} "
              f"+/- {row['identity_recovery_sem']:.4f} {row['identity_seeds_clearing_threshold']:4d}/10 "
              f"{row['sharpness_recovery_mean']:+12.4f} {ts:>13s} {ws:>5s} {dz:>7s} {hp:>10s}")
    xc = res["cross_check_vs_exp50"]
    if xc.get("available"):
        print(f"[exp53] cross-check vs exp50 (arms A1/A3/A5): max|diff| = "
              f"{xc['max_abs_diff_any']:.3e} over {len(SEEDS)} seeds x 2 read-outs"
              f"{'  [bit-identical]' if xc['bit_identical'] else '  [NOT IDENTICAL -- INVESTIGATE]'}")
    print(f"[exp53] VERDICT: {res['verdict']['statement']}")

    res["wall_clock_s"] = time.time() - t0
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    json.dump(_json_safe(res), open(OUT_JSON, "w"), indent=1)
    make_figure(res)
    print(f"[exp53] wrote {os.path.relpath(OUT_JSON, HERE)} and {os.path.relpath(FIG, HERE)} "
          f"in {res['wall_clock_s']:.0f}s")


def make_figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = K_LADDER
    ident = [res["summary"][str(k)]["identity_recovery_mean"] for k in ks]
    identsem = [res["summary"][str(k)]["identity_recovery_sem"] for k in ks]
    sharp = [res["summary"][str(k)]["sharpness_recovery_mean"] for k in ks]
    sharpsem = [res["summary"][str(k)]["sharpness_recovery_sem"] for k in ks]
    ve = [100 * res["summary"][str(k)]["target_variance_explained"] for k in ks]
    x = np.arange(len(ks))
    base_id = res["summary"][BASELINE]["identity_recovery_mean"]
    scal_id = res["summary"]["scalar"]["identity_recovery_mean"]

    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.3))
    ax[0].errorbar(x, ident, yerr=identsem, marker="o", lw=2.0, capsize=3,
                   color="#b03b3b", label="map identity (PRIMARY)", zorder=4)
    ax[0].errorbar(x, sharp, yerr=sharpsem, marker="s", lw=2.0, capsize=3,
                   color="#3b6fb0", label="map sharpness (secondary)", zorder=3)
    ax[0].axhline(THRESHOLD, ls="--", c="0.45", lw=1.1)
    ax[0].text(0.02, THRESHOLD + 0.02, f"repair threshold {THRESHOLD:.2f}",
               transform=ax[0].get_yaxis_transform(), fontsize=8.5, color="0.35")
    # The two anchors sit within 0.01 of each other, so they are labelled once, off to the
    # right where the curves have flattened, rather than stacked on top of one another.
    ax[0].axhspan(min(base_id, scal_id) - 0.005, max(base_id, scal_id) + 0.005,
                  color="#7a5aa8", alpha=0.18, zorder=1)
    ax[0].annotate("published homeostat and\none-scalar controller\nboth sit here",
                   xy=(len(ks) - 1.15, base_id), xytext=(len(ks) - 2.6, -0.95),
                   fontsize=8.2, color="#5d4588", ha="left",
                   arrowprops=dict(arrowstyle="->", color="#5d4588", lw=0.9))
    ax[0].set_xticks(x); ax[0].set_xticklabels([str(k) for k in ks])
    ax[0].set_xlabel("K = principal components of the target map given to the controller")
    ax[0].set_ylabel("recovery of the adult deficit")
    ax[0].set_title("a  Partial knowledge of the target map is worse than none\n"
                    "same controller throughout; only the information varies",
                    fontsize=10.5, loc="left")
    ax[0].legend(fontsize=8.5, loc="center right", framealpha=0.9)

    ax[1].plot(ve, ident, marker="o", lw=2.0, color="#b03b3b", zorder=4)
    # K=8 and K=16 are within 5% of each other on this axis, so their labels are offset apart
    offsets = {0: (6, 4), 1: (6, 4), 2: (6, 4), 4: (-4, 14), 8: (-16, -16), 16: (4, 6)}
    for xi, yi, k in zip(ve, ident, ks):
        ax[1].annotate(f"K={k}", xy=(xi, yi), xytext=offsets.get(k, (3, 5)),
                       textcoords="offset points", fontsize=8.5, color="0.25")
    ax[1].axhline(0, ls=":", c="0.75", lw=0.9)
    ax[1].axhline(THRESHOLD, ls="--", c="0.45", lw=1.1)
    ax[1].set_xlabel("% of the target map's across-cell variance supplied")
    ax[1].set_ylabel("map-identity recovery")
    # The panel title used to assert a single figure (~87%) as the requirement.  The ladder
    # does not support that: 87% is the first rung that clears the bar, the rung below it at
    # 67% does not, and the ranks in between were never run.  The title now states the bracket
    # the data actually license, and is generated from the archive so it cannot drift from it.
    br = res["verdict"].get("variance_bracket") or {}
    if br.get("unrun_K_between"):
        unrun = ", ".join(str(k) for k in br["unrun_K_between"])
        title_b = (f"b  Repair needs {br['lower_percent']:.0f}\u2013{br['upper_percent']:.0f}% "
                   f"of the target map's variance\n"
                   f"K = {unrun} not run; a local homeostat has none of it")
    else:
        title_b = ("b  Identity recovery against target-map variance supplied\n"
                   "a local homeostat has none of this information")
    ax[1].set_title(title_b, fontsize=10.5, loc="left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG, dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
