"""Known-answer tests of the decision logic in analysis/exp70_reading.py, on synthetic numbers only.

No model output is read. Each case builds data whose verdict is known by construction (for example F = 0.1 with no
substrate effect must fire K1) and checks that the reading returns it. Prints one PASS/FAIL line per case; exit code 1
if any fails.
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis")]
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import exp70_reading as X

D = dict(primary_delay=45, delays=[20, 45, 60], sensitivity_lag_metrics={"lagLR": "", "lagKM": ""},
         additions_enabled=[], addition_arms={}, clamp_below_pcw=46.0, clamp_targets_hz=[8.0, 15.0],
         clamp_check_arms=["clock45_cl", "lag45_cl", "mix45_cl", "dose45_cl"])
FAILS = []


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        FAILS.append(name)


def sharpness(F=0.1, Dm=0.0, Fcl=None, Dcl=None, Fclamp=1.0, n=40, seed=0):
    """Synthetic adult sharpness with a true closure fraction F, substrate effect Dm and clamp fraction Fclamp."""
    r = np.random.default_rng(seed); e = lambda: r.normal(0, 0.004, n)
    typ = 0.515 + r.normal(0, 0.0126, n)
    S = {"typ": typ}
    for d, loss in ((20, 0.126), (45, 0.236), (60, 0.287)):
        S[f"clock{d}"] = typ * (1 - loss) + e()
        gap = typ - S[f"clock{d}"]
        S[f"lag{d}"] = typ - F * gap + e(); S[f"mix{d}"] = typ - 0.5 * (1 + F) * gap + e()
        S[f"dose{d}"] = typ * (1 - Dm) + e()
    S["lagLR45"], S["lagKM45"] = S["lag45"] + e(), S["lag45"] + e()
    S["typ_cl"] = typ + e()
    S["clock45_cl"] = S["typ_cl"] - Fclamp * (typ - S["clock45"]) + e()
    gcl = S["typ_cl"] - S["clock45_cl"]
    S["lag45_cl"] = S["typ_cl"] - (F if Fcl is None else Fcl) * gcl + e()
    S["mix45_cl"] = S["typ_cl"] - 0.5 * gcl + e()
    S["dose45_cl"] = S["typ_cl"] * (1 - (Dm if Dcl is None else Dcl)) + e()
    for a in ("splitDT45", "egaba45", "gcond45"):
        S[a] = typ - 0.5 * (typ - S["clock45"]) + e()
    S["splitDT45_cl"] = S["typ_cl"] - 0.5 * gcl + e()
    return S


# 1. bands
check("band A", X.band_of({"point": 0.8, "lo": 0.5}) == "A")
check("band B", X.band_of({"point": 0.5, "lo": 0.4}) == "B")
check("band C", X.band_of({"point": 0.2, "lo": 0.1}) == "C")
check("band inconclusive", X.band_of({"point": 0.4, "lo": 0.3}) == "inconclusive")

# 2. Test 1 verdicts
o = X.test1(sharpness(F=0.1, Dm=0.0), D); v = X.verdicts1(o, False, D)
check("F = 0.1, no substrate, clamp invalid: band C and K1 fires", v["band"] == "C" and v["K1_fires"] and not v["substrate_effect"])
check("F point recovered (0.1 +- 0.05)", abs(o["F_lag45"]["point"] - 0.1) < 0.05)
o = X.test1(sharpness(F=0.1, Dm=0.15), D); v = X.verdicts1(o, False, D)
check("F = 0.1 with substrate 0.15: K1 does not fire, substrate effect present", v["band"] == "C" and not v["K1_fires"] and v["substrate_effect"])
o = X.test1(sharpness(F=0.1, Dm=0.15, Dcl=0.0), D); v = X.verdicts1(o, True, D)
check("substrate only unclamped, clamp valid: K1 fires and effect labelled as mediated", v["K1_fires"] and v["substrate_mediated_by_prenatal_activity"])
o = X.test1(sharpness(F=0.9), D); v = X.verdicts1(o, True, D)
check("F = 0.9, clamp valid, F_cl 0.9: band A, survival net of clamp", v["band"] == "A" and v["survival_claim"] and v["survival_net_of_clamp"])
o = X.test1(sharpness(F=0.9, Fcl=0.1), D); v = X.verdicts1(o, True, D)
check("F = 0.9 but F_cl = 0.1 with a valid clamp: no survival claim", v["band"] == "A" and not v["survival_claim"])
o = X.test1(sharpness(F=0.5), D); v = X.verdicts1(o, False, D)
check("F = 0.5: band B", v["band"] == "B")
o = X.test1(sharpness(F=0.0, Dm=0.0), D); v = X.verdicts1(o, False, D)
check("F = 0: no lasting deficit shown by equivalence", v["no_lasting_deficit"])

# 3. Holm
check("Holm: both rejected", X.holm({"a": 0.01, "b": 0.02}) == {"a": True, "b": True})
check("Holm: none rejected", X.holm({"a": 0.02, "b": 0.03}) == {"a": False, "b": False})


# 4. clamp check and K4
def traj_records(rate_sd, clip, seeds=range(5)):
    r = np.random.default_rng(1); grid = [20.0, 23.8, 28.3, 33.6, 40.0, 42.0, 45.8, 50.0]
    T = {}
    for arm in D["clamp_check_arms"]:
        T[arm] = {s: {"traj": {"rateE": list(8 + r.normal(0, rate_sd, 8)), "rateI": list(15 + r.normal(0, rate_sd * 1.8, 8))},
                      "theta_at_clip_traj": [clip] * 8} for s in seeds}
    return T, list(seeds), grid


T, sd, grid = traj_records(0.3, 0.0); _, ok, _ = X.clamp_check(T, sd, grid, D)
check("clamp check passes when rates sit at target", ok)
T, sd, grid = traj_records(4.0, 0.0); _, ok, ff = X.clamp_check(T, sd, grid, D)
check("clamp check fails when rates swing, and names a failing age", (not ok) and ff is not None)
T, sd, grid = traj_records(0.3, 0.2); _, ok, _ = X.clamp_check(T, sd, grid, D)
check("clamp check fails when > 10% of cells sit at a threshold bound", not ok)
o2 = X.test2(sharpness(Fclamp=0.2))
check("K4 fires with a valid clamp and F_clamp = 0.2", X.verdicts2(o2, True, None)["K4_fires"] is True)
check("K4 not testable with an invalid clamp", X.verdicts2(o2, False, 33.6)["K4_fires"] == "not testable")
o2 = X.test2(sharpness(Fclamp=0.95))
v2 = X.verdicts2(o2, True, None)
check("F_clamp = 0.95: K4 does not fire; not removed by the clamp", v2["K4_fires"] is False and v2["not_removed_by_clamp"])

# 5. identity with ceilings
r = np.random.default_rng(2); n = 40
same = lambda m: m + r.normal(0, 0.01, n)
g = X.boot(X.rstar_gap, same(0.9), same(0.9), same(0.9), key="t1")
check("r_x equal to both reliabilities: 1 - r* near 0, K2 would fire", g["lo"] <= 0 or g["point"] < X.K2_MIN)
g = X.boot(X.rstar_gap, same(0.6), same(0.9), same(0.9), key="t2")
check("r_x 0.6 against reliabilities 0.9: 1 - r* about 0.33, K2 would not fire", g["lo"] > 0 and g["point"] >= X.K2_MIN)
A = np.random.default_rng(3).poisson(5, (400, 16)).astype(float)
check("identity of a map with itself is r = 1", abs(X.r_of(A, A) - 1.0) < 1e-9)

# 6. decoding range rule and K3
ic = {"accuracy_mean": 0.99, "dprime_mean": 3.0}
acc = {"typ": 0.60 + r.normal(0, 0.01, n), "clock45": 0.45 + r.normal(0, 0.01, n), "lag45": 0.50 + r.normal(0, 0.01, n)}
dpr = {k: np.full(n, 1.5) for k in acc}
dv = X.decoding_verdicts(acc, dpr, ic)
check("accuracy mode: delta(clock45) about 0.28, K3 does not fire; lag45 functional", dv["mode"] == "accuracy" and dv["K3_fires"] is False and dv["functional_under_lag"])
acc2 = {k: np.full(n, 0.97) + r.normal(0, 0.003, n) for k in acc}
dpr2 = {"typ": np.full(n, 2.0) + r.normal(0, 0.02, n), "clock45": np.full(n, 1.95) + r.normal(0, 0.02, n), "lag45": np.full(n, 1.98)}
dv = X.decoding_verdicts(acc2, dpr2, ic)
check("typical accuracy above the cap: d' fallback used; tiny d' loss fires K3", dv["mode"] == "dprime" and dv["K3_fires"] is True)
dpr3 = {k: np.full(n, 2.9) for k in acc}
dv = X.decoding_verdicts(acc2, dpr3, ic)
check("both at ceiling: K3 not testable (never 'no deficit')", dv["mode"] == "not testable" and dv["K3_fires"] == "not testable")

# 7. combined reading
base1 = {"K1_fires": False, "band": "A", "survival_claim": True, "survival_net_of_clamp": True, "substrate_effect": False}
base2 = {"K4_fires": False}
base3 = {"K2_fires": False, "decoding": {"K3_fires": False, "functional_under_lag": True}}
check("S1", X.combine(base1, base2, base3, True, True)["scenario"] == "S1")
check("S2a: band A without function", X.combine(base1, base2, {**base3, "decoding": {"K3_fires": True, "functional_under_lag": False}}, True, True)["scenario"] == "S2a")
check("S2a: band A with an invalid clamp (survival not net of clamp)", X.combine({**base1, "survival_net_of_clamp": False}, base2, base3, True, True)["scenario"] == "S2a")
check("S2b", X.combine({**base1, "band": "C", "survival_claim": False, "substrate_effect": True}, base2, base3, True, True)["scenario"] == "S2b")
check("S3 on K1", X.combine({**base1, "band": "C", "K1_fires": True, "survival_claim": False}, base2, base3, True, True)["scenario"] == "S3")
check("S3 when inconclusive", X.combine({**base1, "band": "inconclusive", "survival_claim": False}, base2, base3, True, True)["scenario"] == "S3")
check("S4 overrides", X.combine(base1, {"K4_fires": True}, base3, True, True)["scenario"] == "S4")
check("no verdict without K7", X.combine(base1, base2, base3, None, True)["scenario"] == "no verdict")
check("no verdict when incomplete", X.combine(None, None, None, True, False)["scenario"] == "no verdict")

# 8. bootstrap streams
a, b = r.normal(1, 0.1, n), r.normal(2, 0.1, n)
q1, q2, q3 = X.boot(X.ratio_sums, a, b, key="k"), X.boot(X.ratio_sums, a, b, key="k"), X.boot(X.ratio_sums, a, b, key="other")
check("same key gives the same interval; another key another resample", q1 == q2 and q1["lo"] != q3["lo"])

# 9. additions: each addition arm is compared with the clock arm of its own delay; a missing arm never blocks
DA = {**D, "additions_enabled": ["A1", "A2"],
      "addition_arms": {"A1": ["mixw25d20", "mixw75d20", "mixw25d45", "mixw75d45"], "A2": ["clock15", "lag15", "mix15", "clockDM45"]}}
Sa = sharpness(F=0.1); typ = Sa["typ"]
for d in (20, 45):
    gap = typ - Sa[f"clock{d}"]
    Sa[f"mixw25d{d}"], Sa[f"mixw75d{d}"] = typ - 0.25 * gap, typ - 0.75 * gap      # F exactly 0.25 and 0.75
Sa["clock15"] = typ * (1 - 0.10); g15 = typ - Sa["clock15"]
Sa["lag15"], Sa["mix15"] = typ - 0.2 * g15, typ - 0.6 * g15
Sa["clockDM45"] = typ - 0.4 * (typ - Sa["clock45"])
oa = X.test1(Sa, DA)
check("A1: F_mixw25d20 = 0.25 against clock20, not clock45", abs(oa["F_mixw25d20"]["point"] - 0.25) < 1e-9)
check("A1: F_mixw75d45 = 0.75 against clock45", abs(oa["F_mixw75d45"]["point"] - 0.75) < 1e-9)
check("A2: F_clockDM45 = 0.4 against clock45, with its deficit", abs(oa["F_clockDM45"]["point"] - 0.4) < 1e-9 and "deficit_clockDM45" in oa)
check("A2: F_lag15 = 0.2 against clock15; deficit_clock15 = 0.10",
      abs(oa["F_lag15"]["point"] - 0.2) < 1e-9 and abs(oa["deficit_clock15"]["point"] - 0.10) < 1e-9)
ob = X.test1({k: v for k, v in Sa.items() if k != "mixw25d20"}, DA)
check("a missing addition arm is 'not available' and leaves the core quantities unchanged",
      ob["F_mixw25d20"].get("not_available") is True and ob["F_lag45"] == oa["F_lag45"])

# 10. read_all: an absent record (not merely a failed one) gives "no verdict", never a crash
import json, tempfile
with tempfile.TemporaryDirectory() as td:
    arms, seeds = ["typ", "clock45"], [11, 12]
    rec = lambda a, s: {"arm": a, "seed": s, "adult": {"mean_selectivity": 0.5, "mean_selectivity_n_zero": 0}}
    json.dump({"declared": {**D, "reproduction_seeds": list(range(1, 11))}, "seeds": seeds, "grid_pcw": [20.0],
               "arms": arms, "records": [rec("typ", 11), rec("typ", 12), rec("clock45", 11)], "beacon_value": "b",
               "raw_content_sha256": {}, "freeze_manifest_sha256": "m", "git_head": "h"},
              open(os.path.join(td, "exp70_declared_tests.json"), "w"))
    for f in ("exp70d_controller_rescoring.json", "exp70f_foreign_ceilings.json"):
        json.dump({"beacon_value": "b", "seeds": seeds, "n_failed": 0, "failed": []}, open(os.path.join(td, f), "w"))
    json.dump({"accuracy_mean": 0.9, "dprime_mean": 2.0}, open(os.path.join(td, "exp70_input_ceiling.json"), "w"))
    try:
        out = X.read_all(td)
        ok = (out["verdicts"]["combined"]["scenario"] == "no verdict"
              and ["clock45", 12] in out["completeness"]["missing_or_failed_arm_seeds"])
    except Exception as e:
        ok = False
    check("read_all: an absent arm-seed record gives 'no verdict' without a crash", ok)

print(f"{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
