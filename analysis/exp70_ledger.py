"""Experiment 70, addition N1: the exposure ledger's forecasts, fixed before the run (DECLARATION_exp70.md section 8).

Three accounts of how much plasticity an arm receives, none with a fitted parameter:
  R  u = 1                       the plasticity dose, regardless of timing
  C  u = (-40 - E_GABA)/35       that dose counted by GABA maturity (equals KCC2/(KCC2 + NKCC1) in the standard arms)
  P  u = 1 below 46 pcw, else 0  plasticity before birth only
For an arm, X_k = sum over the arm's own grid ages a of gain(a) x u_k(a), with gain and E_GABA taken from the frozen
schedules and dev_fns of the declared code (experiments/exp70_declared_tests.py and experiments/exp70x_additions.py). The
forecast of a closure fraction is F_k(arm) = [X_k(typ) - X_k(arm)] / [X_k(typ) - X_k(clock)], within the arm's own
schedule and grid. No network is run and no result is read.

Writes results/exp70_ledger_forecast.json (6 decimals), which is hashed in the freeze manifest and posted with the
registration; analysis/exp70s_secondary_reading.py scores it after the verdict. The script checks itself against the
declaration's Appendix B (3 decimals) and kappa = 1.7902, and exits 1 if either fails.
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import exp70_declared_tests as H
import exp70x_additions as X

OUT = os.path.join(ROOT, "results", "exp70_ledger_forecast.json")
ACCOUNTS = ("R", "C", "P")
PRENATAL_PCW = 46.0
SCORED = ["F_lag20", "F_lag45", "F_lag60", "F_mix20", "F_mix45", "F_mix60", "F_mixw25d20", "F_mixw75d20",
          "F_mixw25d45", "F_mixw75d45", "F_clockDM45", "chloride_share_off", "gate_share_off",
          "V4_F_lag45", "V4_F_dose45", "H_F_lag", "H_F_dose"]
APPENDIX_B = {   # DECLARATION_exp70.md Appendix B (R, C, P), 3 decimals
    "F_lag20": (-0.011, 0.319, 0.857), "F_lag45": (0.159, 0.412, 0.943), "F_lag60": (0.220, 0.454, 0.965),
    "F_mix20": (0.495, 0.659, 0.928), "F_mix45": (0.579, 0.706, 0.971), "F_mix60": (0.610, 0.727, 0.983),
    "F_mixw25d20": (0.242, 0.489, 0.893), "F_mixw75d20": (0.747, 0.830, 0.964),
    "F_mixw25d45": (0.369, 0.559, 0.957), "F_mixw75d45": (0.790, 0.853, 0.986),
    "F_clockDM45": (0.0, 0.456, 0.442), "chloride_share_off": (0.0, 0.639, 0.0), "gate_share_off": (1.0, 0.691, 1.0),
    "V4_F_lag45": (0.472, 0.596, 0.966), "V4_F_dose45": (0.0, 0.642, 0.0),
    "H_F_lag": (0.233, 0.422, 0.956), "H_F_dose": (0.0, 0.803, 0.0)}
KAPPA_DECLARED = 1.7902


def core_state_fn(name: str):
    """State function of a core arm, exactly as the harness builds it (dev_fn, else the arm's own schedule)."""
    d, f, clamp, rd = H.arm_spec(name)
    assert not clamp and not rd
    return f if f is not None else H.schedule(d).state_at


def human_state_fn(name: str):
    T, D = X.schedule_H(0.0), X.schedule_H(X.d_m())
    return {"H_typ": T.state_at, "H_clock": D.state_at, "H_lag": X.lag_fn_pair(T, D), "H_dose": X.dose_fn_pair(T, D)}[name]


def ledger(state_fn, grid) -> dict:
    g = np.array([float(state_fn(a).plasticity_gain) for a in grid])
    e = np.array([float(state_fn(a).E_gaba) for a in grid])
    u = {"R": np.ones_like(g), "C": (-40.0 - e) / 35.0, "P": (np.asarray(grid) < PRENATAL_PCW).astype(float)}
    return {"X": {k: float(np.sum(g * u[k])) for k in ACCOUNTS},
            "per_age": {"pcw": [float(a) for a in grid], "gain": g.tolist(), "E_gaba": e.tolist()}}


def main():
    G, V4 = np.asarray(H.GRID, float), np.asarray(X.V4_GRID, float)
    core = ["typ"] + [f"{r}{d}" for d in (15, 20, 45, 60) for r in ("clock", "lag", "mix")] + \
           ["mixw25d20", "mixw75d20", "mixw25d45", "mixw75d45", "clockDM45", "dose45", "splitDT45", "lagLR45", "lagKM45"]
    L = {a: ledger(core_state_fn(a), G) for a in core}
    L.update({f"V4_{a}": ledger(core_state_fn(a), V4) for a in ("typ", "clock45", "lag45", "dose45")})
    L.update({a: ledger(human_state_fn(a), G) for a in ("H_typ", "H_clock", "H_lag", "H_dose")})
    Fk = lambda arm, typ, clock: {k: (L[typ]["X"][k] - L[arm]["X"][k]) / (L[typ]["X"][k] - L[clock]["X"][k])
                                  for k in ACCOUNTS}
    q = {}
    for d in (20, 45, 60):
        q[f"F_lag{d}"], q[f"F_mix{d}"] = Fk(f"lag{d}", "typ", f"clock{d}"), Fk(f"mix{d}", "typ", f"clock{d}")
    for a in ("mixw25d20", "mixw75d20", "mixw25d45", "mixw75d45"):
        q[f"F_{a}"] = Fk(a, "typ", "clock" + a.split("d")[-1])
    q["F_clockDM45"] = Fk("clockDM45", "typ", "clock45")
    q["chloride_share_off"], q["gate_share_off"] = Fk("dose45", "typ", "clock45"), Fk("splitDT45", "typ", "clock45")
    q["V4_F_lag45"], q["V4_F_dose45"] = Fk("V4_lag45", "V4_typ", "V4_clock45"), Fk("V4_dose45", "V4_typ", "V4_clock45")
    q["H_F_lag"], q["H_F_dose"] = Fk("H_lag", "H_typ", "H_clock"), Fk("H_dose", "H_typ", "H_clock")
    unscored = {"F_lagLR45": Fk("lagLR45", "typ", "clock45"), "F_lagKM45": Fk("lagKM45", "typ", "clock45"),
                "F_lag15": Fk("lag15", "typ", "clock15"), "F_mix15": Fk("mix15", "typ", "clock15")}
    T0, D45 = H.schedule(0.0), H.schedule(45.0)
    kappa = float(np.sum([T0.plasticity_gain(a) for a in G]) / np.sum([D45.plasticity_gain(a) for a in G]))
    rnd = lambda v: {k: round(x, 6) for k, x in v.items()}
    worst = max(abs(round(q[n][k], 3) - APPENDIX_B[n][i]) for n in SCORED for i, k in enumerate(ACCOUNTS))
    ok_b = worst < 5e-4 + 1e-12
    ok_k = abs(kappa - KAPPA_DECLARED) < 5e-5
    out = {"experiment": "exp70_ledger_forecast", "accounts": list(ACCOUNTS),
           "account_definitions": {"R": "u = 1", "C": "u = (-40 - E_GABA)/35", "P": "u = 1 below 46 pcw, else 0"},
           "scored": SCORED, "forecasts": {n: rnd(q[n]) for n in SCORED},
           "not_scored_forecasts": {n: rnd(v) for n, v in unscored.items()},
           "not_scored_reason": "lagLR45 and lagKM45 receive more plasticity than typical (the linear accounts do not "
                                "apply); the 15-week arms are imprecise (about +/-0.16)",
           "kappa": kappa, "d_m": X.d_m(), "primary_onset_shift": X.primary_shift(),
           "X": {a: v["X"] for a, v in L.items()}, "per_age": {a: v["per_age"] for a, v in L.items()},
           "appendix_b_reproduced": bool(ok_b), "appendix_b_max_abs_diff_3dp": worst, "kappa_reproduced": bool(ok_k)}
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"[ledger] Appendix B reproduced to 3 decimals: {ok_b} (largest difference {worst:.4f}); kappa {kappa:.4f} "
          f"({'matches' if ok_k else 'DIFFERS FROM'} 1.7902); d_m {X.d_m():.3f} weeks; wrote {OUT}")
    sys.exit(0 if ok_b and ok_k else 1)


if __name__ == "__main__":
    main()
