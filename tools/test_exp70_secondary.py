"""Known-answer tests of analysis/exp70s_secondary_reading.py, on synthetic numbers only.

No model output is read. Each case builds data whose secondary reading is known by construction (for example
F(45, w) = 0.1, 0.3 and 0.5 at w = 0, 0.25 and 0.5 must give w* = 0.25 + 0.25 x (1/3 - 0.3)/(0.5 - 0.3)) and checks
that the reading returns it. Synthetic arms carry zero-mean noise, so each constructed ratio is exact while its
interval has width. The last cases run the script end to end in --code-test mode on a small synthetic results folder
written to a temporary directory (under $EXP70S_TEST_TMP if set, otherwise the system's), including its refusals. Prints
one PASS/FAIL line per case; exit code 1 if any fails.
"""
import hashlib, json, os, re, shutil, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import exp70_reading as X
import exp70s_secondary_reading as Y

SCRIPT = os.path.join(ROOT, "analysis", "exp70s_secondary_reading.py")
SCORED = ["F_lag20", "F_lag45", "F_lag60", "F_mix20", "F_mix45", "F_mix60", "F_mixw25d20", "F_mixw75d20", "F_mixw25d45",
          "F_mixw75d45", "F_clockDM45", "chloride_share_off", "gate_share_off", "V4_F_lag45", "V4_F_dose45", "H_F_lag",
          "H_F_dose"]                                            # docs/EXP70_OUTPUTS.md section 3, in the declared order
APPENDIX_B = [(-0.011, 0.319, 0.857), (0.159, 0.412, 0.943), (0.220, 0.454, 0.965), (0.495, 0.659, 0.928),
              (0.579, 0.706, 0.971), (0.610, 0.727, 0.983), (0.242, 0.489, 0.893), (0.747, 0.830, 0.964),
              (0.369, 0.559, 0.957), (0.790, 0.853, 0.986), (0.0, 0.456, 0.442), (0.0, 0.639, 0.0), (1.0, 0.691, 1.0),
              (0.472, 0.596, 0.966), (0.0, 0.642, 0.0), (0.233, 0.422, 0.956), (0.0, 0.803, 0.0)]   # R, C, P
FC = {q: dict(zip(Y.ACCOUNTS, b)) for q, b in zip(SCORED, APPENDIX_B)}     # the declared forecasts, as test data
DEPENDING = X.SENTENCES["S2a"].replace("in proportion to", "depending on")
FAILS = []


def check(name, ok):
    print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        FAILS.append(name)


def zm(r, n, sd):
    """Zero-mean noise: a constructed ratio stays exact while its bootstrap interval has width."""
    z = r.normal(0, sd, n)
    return z - z.mean()


def base(n=40, seed=0):
    r = np.random.default_rng(seed)
    typ = 0.515 + r.normal(0, 0.0126, n)
    S = {"typ": typ}
    for d, l in ((15, 0.10), (20, 0.126), (45, 0.236), (60, 0.287)):
        S[f"clock{d}"] = typ * (1 - l) + r.normal(0, 0.004, n)
    return S, r


def put_F(S, arm, f, ref="typ", clock="clock45", r=None, sd=0.0):
    """S[arm] such that sum(S[ref] - S[arm]) / sum(S[ref] - S[clock]) = f."""
    S[arm] = S[ref] - f * (S[ref] - S[clock]) + (zm(r, S[ref].size, sd) if sd else 0.0)


def put_loss(S, arm, l, ref="typ", r=None, sd=0.0):
    """S[arm] such that 1 - mean(S[arm]) / mean(S[ref]) = l."""
    S[arm] = S[ref] * (1 - l) + (zm(r, S[ref].size, sd) if sd else 0.0)


def VV(S, **f):
    return {"S": S, "rateE": f.get("rateE", {}), "ei_ratio": f.get("ei_ratio", {}), "w_sel": f.get("w_sel", {})}


close = lambda a, b, tol=1e-9: a is not None and b is not None and abs(a - b) < tol

# ---- 1. w*(45) ----
check("w*: F(45, w) = 0.1, 0.3, 0.5 at w = 0, 0.25, 0.5 gives 0.25 + 0.25 x (1/3 - 0.3)/(0.5 - 0.3)",
      close(Y.wstar(0.1, 0.3, 0.5, 0.7), 0.25 + 0.25 * (1 / 3 - 0.3) / (0.5 - 0.3), 1e-12))
check("w*: the linear curve F = 0.16 + 0.84 w gives (1/3 - 0.16)/0.84 = 0.2063",
      close(Y.wstar(0.16, 0.16 + 0.21, 0.16 + 0.42, 0.16 + 0.63), (1 / 3 - 0.16) / 0.84, 1e-12))
check("w*: on a non-monotone curve (0.1, 0.4, 0.2, 0.5) the first crossing counts",
      close(Y.wstar(0.1, 0.4, 0.2, 0.5), 0.25 * (1 / 3 - 0.1) / 0.3, 1e-12))
check("w* = 0 if F(45, 0) >= 1/3 (0.4, and exactly 1/3)",
      Y.wstar(0.4, 0.2, 0.1, 0.0) == 0.0 and Y.wstar(1 / 3, 0.1, 0.1, 0.1) == 0.0)
check("w*: crossing on the last segment towards F(45, 1) = 1; never above 1",
      close(Y.wstar(0.1, 0.1, 0.2, 0.3), 0.75 + 0.25 * (1 / 3 - 0.3) / 0.7, 1e-12)
      and Y.wstar(-0.5, -0.5, -0.5, -0.5) <= 1.0)
w_arr = Y.wstar(np.array([0.1, 0.4]), np.array([0.3, 0.5]), np.array([0.5, 0.6]), np.array([0.7, 0.8]))
check("w*: vectorised over resamples",
      w_arr.shape == (2,) and close(w_arr[0], 0.25 + 0.25 * (1 / 3 - 0.3) / 0.2) and w_arr[1] == 0.0)

S, r = base(seed=1)
for arm, f in (("lag45", 0.1), ("mixw25d45", 0.3), ("mix45", 0.5), ("mixw75d45", 0.7)):
    put_F(S, arm, f, r=r, sd=0.01)
for arm, f in (("mixw25d20", 0.25), ("mixw75d20", 0.75)):
    put_F(S, arm, f, clock="clock20", r=r, sd=0.01)
a1 = Y.read_A1(VV(S))
want = 0.25 + 0.25 * (1 / 3 - 0.3) / 0.2
check("A1 from sharpness: w* point, F(45, w) points (F(45, 1) = 1) and F(20, w) points",
      close(a1["w_star45"]["point"], want) and close(a1["F45_w_points"]["0.25"], 0.3) and a1["F45_w_points"]["1"] == 1.0
      and close(a1["F20_w"]["0.75"]["point"], 0.75))
idx = Y.stream_index("w_star45", 40)
Fb = [(S["typ"][idx] - S[a][idx]).sum(1) / (S["typ"][idx] - S["clock45"][idx]).sum(1)
      for a in ("lag45", "mixw25d45", "mix45", "mixw75d45")]
wb = Y.wstar(*Fb)
check("A1: w* interval from ONE matrix of resampled seeds (stream w_star45) shared by all arms; 95% and 90% percentiles",
      all(close(a1["w_star45"][k], float(np.percentile(wb, q)), 1e-12)
          for k, q in (("lo", 2.5), ("hi", 97.5), ("lo90", 5), ("hi90", 95)))
      and a1["w_star45"]["lo"] < want < a1["w_star45"]["hi"])
check("A1: points rising strictly -> rises_strictly and the declared S2a sentence ('in proportion to')",
      a1["available"] is True and a1["rises_strictly"] is True and Y.s2a_sentence(a1) == X.SENTENCES["S2a"])
S2 = dict(S); put_F(S2, "mixw75d45", 0.4)
a1b = Y.read_A1(VV(S2))
check("A1: points not rising (0.1, 0.3, 0.5, 0.4, 1) -> rises_strictly False and 'depending on'",
      a1b["rises_strictly"] is False and Y.s2a_sentence(a1b) == DEPENDING and "depending on how much closure" in DEPENDING)
S2 = {**S, "mix45": S["mixw25d45"].copy()}
check("A1: two equal points (F(45, 0.25) = F(45, 0.5)) are not a strict rise", Y.read_A1(VV(S2))["rises_strictly"] is False)
a1c = Y.read_A1(VV({k: v for k, v in S.items() if k != "mixw25d20"}))
check("A1 with a failed 20-week arm: not available, 'depending on'; w* still computed; F(20, 0.25) not available",
      a1c["available"] is False and a1c["rises_strictly"] is None and Y.s2a_sentence(a1c) == DEPENDING
      and close(a1c["w_star45"]["point"], want) and a1c["F20_w"]["0.25"].get("not_available") is True)

# ---- 2. A2: dose key, 15-week bands, R15, saturation ----
iv = lambda p, lo, hi, lo90, hi90: {"point": p, "lo": lo, "hi": hi, "lo90": lo90, "hi90": hi90}
FDM_mid, FDM_high, FDM_wide = iv(0.5, 0.4, 0.6, 0.42, 0.58), iv(0.8, 0.7, 0.9, 0.72, 0.88), iv(0.7, 0.3, 1.1, 0.35, 1.0)
check("dose key: T_DM's 90% interval inside +/-0.08 -> dose_explains",
      Y.dose_key(iv(0.01, -0.05, 0.07, -0.04, 0.06), FDM_high) == "dose_explains")
check("dose key: T_DM >= 0.08, lower bound > 0, F_DM < 2/3 -> timing_matters",
      Y.dose_key(iv(0.15, 0.1, 0.2, 0.11, 0.19), FDM_mid) == "timing_matters")
check("dose key: ... and F_DM >= 2/3 with lower bound > 1/3 -> timing_matters_most_remains",
      Y.dose_key(iv(0.15, 0.1, 0.2, 0.11, 0.19), FDM_high) == "timing_matters_most_remains")
check("dose key: F_DM >= 2/3 but lower bound <= 1/3 -> timing_matters",
      Y.dose_key(iv(0.15, 0.1, 0.2, 0.11, 0.19), FDM_wide) == "timing_matters")
check("dose key: neither (T_DM 0.06, 90% interval to 0.12) -> unresolved",
      Y.dose_key(iv(0.06, -0.02, 0.14, 0.0, 0.12), FDM_mid) == "unresolved")
check("dose key: T_DM 0.10 but lower bound <= 0 -> unresolved",
      Y.dose_key(iv(0.10, -0.01, 0.21, 0.01, 0.19), FDM_high) == "unresolved")


def a2_S(l_dm, sd_dm=0.01, d15=0.12, r15_f=0.2, seed=2):
    S, r = base(seed=seed)
    put_loss(S, "clock15", d15, r=r, sd=0.004)
    put_F(S, "lag15", r15_f, clock="clock15", r=r, sd=0.003); put_F(S, "mix15", 0.6, clock="clock15", r=r, sd=0.003)
    put_loss(S, "clockDM45", l_dm, r=r, sd=sd_dm)
    return S


keys = {l: Y.read_A2(VV(a2_S(l, sd)), {})["dose_key"] for l, sd in ((0.0, 0.01), (0.12, 0.01), (0.20, 0.01), (0.07, 0.05))}
check("A2 from sharpness: matched-dose loss 0, 0.12, 0.20, 0.07 (noisy) -> dose_explains, timing_matters, "
      "timing_matters_most_remains, unresolved",
      keys == {0.0: "dose_explains", 0.12: "timing_matters", 0.20: "timing_matters_most_remains", 0.07: "unresolved"})
a2 = Y.read_A2(VV(a2_S(0.12)), {})
check("A2: D15 = 0.12 (lower bound >= 0.08): bands given (F15_lag 0.2 -> C, F15_mix 0.6 -> B); "
      "R15 = 0.024 -> no lasting deficit",
      a2["F15_interpretable"] is True and a2["band15_lag"] == "C" and a2["band15_mix"] == "B"
      and close(a2["D15"]["point"], 0.12)
      and close(a2["R15"]["point"], 0.2 * 0.12) and a2["no_lasting_deficit_15"] is True)
a2 = Y.read_A2(VV(a2_S(0.12, d15=0.05, r15_f=0.2)), {})
check("A2: D15 = 0.05 (lower bound < 0.08): F15 bands 'not interpreted'",
      a2["F15_interpretable"] is False and a2["band15_lag"] == a2["band15_mix"] == "not interpreted")
a2 = Y.read_A2(VV(a2_S(0.12, d15=0.30, r15_f=0.5)), {})
check("A2: R15 = 0.15 -> no lasting deficit not shown", a2["no_lasting_deficit_15"] is False)
S2 = a2_S(0.12); put_loss(S2, "clock15", 0.09, r=np.random.default_rng(12), sd=0.05)
a2 = Y.read_A2(VV(S2), {})
check("A2: D15 point 0.09 but lower bound < 0.08 -> 'not interpreted' (the bound decides, not the point)",
      close(a2["D15"]["point"], 0.09) and a2["D15"]["lo"] < 0.08 and a2["band15_lag"] == "not interpreted")
W = np.zeros((4, 3), np.float32); W[0] = [4.0, np.float32(4.0) - np.float32(4e-7), 2.0]; W[1, 0] = 4.0 - 2e-6
check("saturation: share of nonzero W_ff entries within 1e-6 of 4.0 (2 of 4); all-zero W -> NaN",
      close(Y.saturation_share(W), 0.5, 1e-12) and np.isnan(Y.saturation_share(np.zeros((3, 3)))))
sat = {"typ": np.full(40, 0.1), "clock45": np.full(40, 0.3)}
a2 = Y.read_A2(VV(a2_S(0.12)), sat)
check("A2: saturation mean over seeds for typ and clock45; clockDM45 without arrays -> not available",
      close(a2["saturation"]["clock45"]["point"], 0.3) and a2["saturation"]["clockDM45"].get("not_available") is True)
S2 = a2_S(0.12); del S2["clock15"]
a2 = Y.read_A2(VV(S2), {})
check("A2 with a failed clock15: not available, no key; D15 not available; F_DM and R15 still computed",
      a2["available"] is False and a2["dose_key"] is None and a2["D15"].get("not_available") is True
      and a2["F_DM"]["point"] is not None and a2["R15"]["point"] is not None)

# ---- 3. A3, A4, A6 and band_differs ----
S, r = base(seed=3)
put_loss(S, "kcc2low", 0.01, r=r, sd=0.003)
rE = {"typ": 8 + zm(r, 40, 0.2), "kcc2low": None}; rE["kcc2low"] = rE["typ"] * 1.1
a3 = Y.read_A3(VV(S, rateE=rE))
check("A3: L = 0.01 -> no deficit of 0.08 or more; rateE ratio 1.1; E/I ratio not available",
      a3["no_deficit"] is True and close(a3["L"]["point"], 0.01) and close(a3["rateE_ratio"]["point"], 1.1)
      and a3["ei_ratio_ratio"].get("not_available") is True)
put_loss(S, "kcc2low", 0.10, r=r, sd=0.003)
check("A3: L = 0.10 -> estimate reported, no 'no deficit'", Y.read_A3(VV(S))["no_deficit"] is False)


def h_S(deficit=0.25, F=0.9, seed=4):
    S, r = base(seed=seed)
    S["H_typ"] = S["typ"] * 1.01 + zm(r, 40, 0.003)
    put_loss(S, "H_clock", deficit, ref="H_typ", r=r, sd=0.003)
    put_F(S, "H_lag", F, ref="H_typ", clock="H_clock", r=r, sd=0.003)
    put_loss(S, "H_dose", 0.02, ref="H_typ", r=r, sd=0.003)
    return S


a4 = Y.read_A4(VV(h_S()), 35.712, "C")
check("A4: deficit_H 0.25, F_H 0.9 -> band A, which differs from a primary band C",
      a4["band_H"] == "A" and a4["band_differs"] is True
      and close(a4["F_H"]["point"], 0.9) and a4["d_m"] == 35.712)
check("A4: same data against a primary band A -> band_differs False",
      Y.read_A4(VV(h_S()), 35.712, "A")["band_differs"] is False)
a4u = Y.read_A4(VV(h_S(deficit=0.03, F=0.1)), 35.712, "A")
check("A4: deficit_H 0.03 (lower bound < 0.08) -> 'uninformative', band_differs False",
      a4u["band_H"] == "uninformative" and a4u["band_differs"] is False)
a4m = Y.read_A4(VV({k: v for k, v in h_S().items() if k != "H_dose"}), 35.712, "C")
check("A4 with a failed H_dose: not available, no band; D_M_H not available; deficit_H and F_H still computed",
      a4m["available"] is False and a4m["band_H"] is None and a4m["band_differs"] is False
      and a4m["D_M_H"].get("not_available") is True and a4m["F_H"]["point"] is not None)


def v_S(F={}, deficit={}, seed=5):
    S, r = base(seed=seed)
    for v in Y.VARIANTS:
        S[f"{v}_typ"] = S["typ"] + zm(r, 40, 0.003)
        put_loss(S, f"{v}_clock45", deficit.get(v, 0.236), ref=f"{v}_typ", r=r, sd=0.003)
        put_F(S, f"{v}_lag45", F.get(v, 0.1), ref=f"{v}_typ", clock=f"{v}_clock45", r=r, sd=0.003)
        put_loss(S, f"{v}_dose45", 0.0, ref=f"{v}_typ", r=r, sd=0.003)
    return S


a6 = Y.read_A6(VV(v_S(F={"V2": 0.9}, deficit={"V3": 0.04})), "C")
S2 = v_S(); put_loss(S2, "V1b_clock45", 0.09, ref="V1b_typ", r=np.random.default_rng(13), sd=0.05)
a6n = Y.read_A6(VV(S2), "A")
check("A6: V1b clock deficit point 0.09 but lower bound < 0.08 -> 'uninformative', band_differs False",
      close(a6n["V1b"]["deficit"]["point"], 0.09) and a6n["V1b"]["deficit"]["lo"] < 0.08
      and a6n["V1b"]["band"] == "uninformative" and a6n["V1b"]["band_differs"] is False)
check("A6: V2 with F 0.9 -> band A, differs from C; V1a band C, does not differ",
      a6["V2"]["band"] == "A" and a6["V2"]["band_differs"] is True
      and a6["V1a"]["band"] == "C" and a6["V1a"]["band_differs"] is False)
check("A6: V3 clock deficit 0.04 (lower bound < 0.08) -> 'uninformative', band_differs False",
      a6["V3"]["band"] == "uninformative" and a6["V3"]["band_differs"] is False
      and close(a6["V3"]["deficit"]["point"], 0.04))
S2 = v_S(); del S2["V2_lag45"]
a6m = Y.read_A6(VV(S2), "C")
check("A6 with a failed V2_lag45: only V2 not available (F not available, no band); V1a unaffected",
      a6m["V2"]["available"] is False and a6m["V2"]["F"].get("not_available") is True and a6m["V2"]["band"] is None
      and a6m["V2"]["deficit"]["point"] is not None and a6m["V1a"]["available"] is True)

# ---- 4. robustness clause ----
held = lambda b="C": {"available": True, "band": b, "band_H": b, "band_differs": False}
sens0 = {m: {"band": "C", "band_differs": False} for m in ("lagLR45", "lagKM45")}
a6h = {v: held() for v in Y.VARIANTS}
rb = Y.robustness(sens0, held(), a6h, "robust", "S3", "C")
check("robustness: no band change -> 'The verdict held under all eight declared variants'",
      rb["clause"] == "The verdict held under all eight declared variants" and rb["changed"] == [])
a4c = {"available": True, "band_H": "A", "band_differs": True}
a6c = {**a6h, "V2": {"available": True, "band": "A", "band_differs": True},
       "V3": {"available": True, "band": "uninformative", "band_differs": False}}
rb = Y.robustness(sens0, a4c, a6c, "not_applicable", "S3", "C")
check("robustness: A4 and V2 change, V3 uninformative -> clause names A4 and V2 only, in plain words; V3 goes to the Results note",
      rb["clause"] == "The band changed under single-nucleus KCC2 timing and more bouts at half gain"
      and rb["results_note"] == "uninformative under V3"
      and rb["changed"] == ["A4", "V2"]
      and rb["uninformative"] == ["V3"])
rb = Y.robustness(sens0, a4c, a6h, "robust", "S2a", "B")
check("robustness: A4 changes in S2a -> adds 'Band B held under the bulk-tissue schedule only'",
      rb["clause"] == "The band changed under single-nucleus KCC2 timing; Band B held under the bulk-tissue schedule only")
sens1 = {**sens0, "lagKM45": {"band": "B", "band_differs": True}}
rb = Y.robustness(sens1, held(), a6h, "depends", "S3", "C")
check("robustness: lagKM45 changes and N3 depends -> both named",
      rb["clause"] == "The band changed under the KCC2-midpoint lag; the clamp result depends on clamp strength")
a6four = {**a6h, **{v: {"available": True, "band": "A", "band_differs": True} for v in ("V1a", "V1b", "V3")}}
rb = Y.robustness(sens1, held(), a6four, "robust", "S3", "C")
check("robustness: four variants change -> the clause counts them ('four of the eight declared variants'), names none",
      rb["clause"] == "The band changed under four of the eight declared variants"
      and rb["changed"] == ["lagKM45", "V1a", "V1b", "V3"] and len(rb["changed_plain"]) == 4)
rb = Y.robustness(sens1, held(), {**a6h, "V1a": a6four["V1a"], "V3": a6four["V3"]}, "robust", "S3", "C")
check("robustness: three variants change -> all three named in plain words",
      rb["clause"] == "The band changed under the KCC2-midpoint lag, slower homeostats and a larger network")
check("robustness: N3 depends alone -> 'The clamp result depends on clamp strength'",
      Y.robustness(sens0, held(), a6h, "depends", "S3", "C")["clause"] == "The clamp result depends on clamp strength")
uninf3 = {**a6h, "V3": {"available": True, "band": "uninformative", "band_differs": False}}
rb = Y.robustness(sens0, held(), uninf3, "robust", "S3", "C")
check("robustness: held with V3 uninformative -> 'held under the seven declared variants that could be read'",
      rb["clause"] == "The verdict held under the seven declared variants that could be read"
      and rb["results_note"] == "uninformative under V3")
unav1b = {**a6h, "V1b": {"available": False, "band": None, "band_differs": False}}
rb = Y.robustness(sens0, held(), unav1b, "robust", "S3", "C")
check("robustness: V1b not available -> seven could be read; V1b in the Results note",
      rb["clause"] == "The verdict held under the seven declared variants that could be read"
      and rb["results_note"] == "not available under V1b")
rb = Y.robustness(sens0, Y.read_A4(VV(h_S()), 35.712, "C"), a6, "robust", "S3", "C")
check("robustness from computed A4 and A6 outputs: names A4 and V2, lists V3 as uninformative",
      rb["changed"] == ["A4", "V2"] and rb["uninformative"] == ["V3"])

# ---- 5. exposure ledger (N1) ----
def ledger_S(account=None, values=None, forecasts=FC, sd=0.003, seed=6, drop=()):
    S, r = base(seed=seed)
    S["V4_typ"] = S["typ"] * 1.01 + zm(r, 40, 0.003); put_loss(S, "V4_clock45", 0.2, ref="V4_typ", r=r, sd=0.003)
    S["H_typ"] = S["typ"] * 0.99 + zm(r, 40, 0.003); put_loss(S, "H_clock", 0.25, ref="H_typ", r=r, sd=0.003)
    for q in SCORED:
        ref, arm, clk = Y.LEDGER_QUANTITIES[q]
        put_F(S, arm, forecasts[q][account] if account else values[q], ref=ref, clock=clk, r=r, sd=sd)
    return {k: v for k, v in S.items() if k not in drop}


cap = {}
def _capture(c):
    if c.shape[0] == X.N_BOOT:
        cap["idx"] = c.astype(int)
    return c[:, 0]
X.boot(_capture, np.arange(40, dtype=float), key="ledger")
check("ledger stream: stream_index('ledger') is exactly exp70_reading.boot's resample matrix for that name",
      np.array_equal(cap["idx"], Y.stream_index("ledger", 40)))
for k in Y.ACCOUNTS:
    n1 = Y.read_N1(VV(ledger_S(k)), FC)
    check(f"ledger: data from account {k}'s forecasts plus noise -> {k} holds alone and is best, abstract sentence given",
          n1["scored"] and n1["best"] == k and [a for a in Y.ACCOUNTS if n1["accounts"][a]["holds"]] == [k]
          and n1["best_share"] >= 0.95 and n1["abstract_sentence"] == Y.LEDGER_ABSTRACT.format(Y.LEDGER_TRACKED[k])
          and n1["results_sentence"] == n1["abstract_sentence"] and close(n1["observed"]["F_lag45"], FC["F_lag45"][k]))
check("ledger: the C sentence is the declared text word for word",
      Y.read_N1(VV(ledger_S("C")), FC)["abstract_sentence"]
      == "The results matched an exposure account fixed before the run: the adult deficit tracked that dose counted "
         "by GABA maturity.")
n1 = Y.read_N1(VV(ledger_S(values={q: 0.65 for q in SCORED})), FC)
check("ledger: data far from all three accounts -> 'None of the three exposure accounts ... matched the results'",
      n1["results_sentence"] == "None of the three exposure accounts fixed before the run matched the results"
      and n1["abstract_sentence"] is None
      and not any(n1["accounts"][a]["holds"] for a in Y.ACCOUNTS))
FC2 = {q: {"R": FC[q]["R"], "C": FC[q]["R"] + 0.02, "P": FC[q]["P"]} for q in SCORED}
n1 = Y.read_N1(VV(ledger_S("R", forecasts=FC2)), FC2)
check("ledger: two accounts hold equally (forecasts 0.02 apart) -> 'At least one ... but the data did not single out one account'",
      n1["accounts"]["R"]["holds"] and n1["accounts"]["C"]["holds"] and n1["best"] is None
      and n1["abstract_sentence"] is None
      and n1["results_sentence"] == "At least one exposure account fixed before the run matched the results, but the "
                                    "data did not single out one account")
FC3 = {q: {"R": FC[q]["R"], "C": FC[q]["R"], "P": FC[q]["P"]} for q in SCORED}
FC3["H_F_dose"] = {"R": 0.0, "C": 1.7, "P": 0.0}          # R and C differ on one quantity only
S3 = ledger_S("R", forecasts=FC3)
put_F(S3, "H_dose", 0.2, ref="H_typ", clock="H_clock", r=np.random.default_rng(14), sd=0.5)   # observed 0.2, very noisy
n1 = Y.read_N1(VV(S3), FC3)
check("ledger: lowest error by >= 0.05 but lowest in < 95% of resamples -> no best account",
      n1["lowest_error"] == "R" and n1["margin_to_next"] >= 0.05 and n1["best_share"] < 0.95 and n1["best"] is None)
n1 = Y.read_N1(VV(ledger_S("P", drop=("V4_typ", "H_typ", "mixw25d20", "mixw75d20"))), FC)
check("ledger: 11 of 17 quantities available -> not scored, no account holds, no sentence for the abstract",
      n1["n_available"] == 11 and n1["scored"] is False and n1["best"] is None and n1["abstract_sentence"] is None
      and n1["results_sentence"].startswith("The exposure ledger was not scored") and n1["observed"]["H_F_lag"] is None)
n1 = Y.read_N1(VV(ledger_S("P", drop=("V4_typ", "H_typ", "mixw25d20"))), FC)
check("ledger: exactly 12 available -> scored, P best",
      n1["n_available"] == 12 and n1["scored"] is True and n1["best"] == "P")
check("ledger: no forecast file -> not scored, without a crash", Y.read_N1(VV(ledger_S("C")), None)["scored"] is False)
check("ledger: the observed counterparts cover the 17 quantities of docs section 3, in the declared order",
      list(Y.LEDGER_QUANTITIES) == SCORED)
n1 = Y.read_N1(VV(ledger_S("C")), FC, SCORED + ["F_unknown"])
check("ledger: a scored name without an observed counterpart is not available, never a crash",
      n1["observed"]["F_unknown"] is None and n1["n_available"] == 17 and n1["best"] == "C")

# ---- 6. N3 clamp strength ----
GRID8 = [20.0, 23.8, 28.3, 33.6, 39.9, 44.0, 45.8, 54.6]
D3 = {"clamp_below_pcw": 46.0, "clamp_targets_hz": [8.0, 15.0]}
SEEDS40 = list(range(100, 140))


def n3_case(f05=0.9, f2=0.9, sd05=0.004, sd2=0.004, swing=(), clamp_valid=True, declared=0.9, not_removed=True, drop=()):
    S, r = base(seed=8)
    for k, f, sd in (("K05", f05, sd05), ("K2", f2, sd2)):
        S[f"typ_cl{k}"] = S["typ"] + zm(r, 40, 0.002)
        S[f"clock45_cl{k}"] = S[f"typ_cl{k}"] - f * (S["typ"] - S["clock45"]) + zm(r, 40, sd)
    T = {}
    for k in ("K05", "K2"):
        a, sdr = f"clock45_cl{k}", (4.0 if f"clock45_cl{k}" in swing else 0.3)
        T[a] = {s: {"traj": {"rateE": list(8 + r.normal(0, sdr, 8)), "rateI": list(15 + r.normal(0, 1.8 * sdr, 8))},
                    "theta_at_clip_traj": [0.0] * 8} for s in SEEDS40}
    prim = {"clamp_valid": clamp_valid, "F_clamp_point": declared, "not_removed_by_clamp": not_removed}
    return Y.read_N3(VV({k: v for k, v in S.items() if k not in drop}), T, SEEDS40, GRID8, D3, {"K05": 5, "K2": 20}, prim)


n3 = n3_case(f05=0.85, f2=0.95)
check("N3: both strengths pass the check, points 0.85 and 0.95 on the declared side, lower bounds > 0.5 -> robust",
      n3["key"] == "robust" and n3["K05"]["clamp_valid"] is True and close(n3["K2"]["F_clamp"]["point"], 0.95)
      and n3["K05"]["settle_bouts"] == 5 and n3["K2"]["settle_bouts"] == 20)
n3s = n3_case(swing=("clock45_clK2",))
check("N3: the 2K* clock45 arm fails section 5's check (rates swing) -> depends",
      n3s["key"] == "depends" and n3s["K2"]["clamp_valid"] is False)
check("N3: one point on the other side of 0.5 -> depends", n3_case(f2=0.3)["key"] == "depends")
n3a, n3b = n3_case(f05=0.55, sd05=0.05, not_removed=True), n3_case(f05=0.55, sd05=0.05, not_removed=False)
check("N3: point 0.55 with lower bound <= 0.5 -> depends when 'not removed by the clamp' is stated, robust otherwise",
      n3a["K05"]["F_clamp"]["lo"] <= 0.5 and n3a["key"] == "depends" and n3b["key"] == "robust")
check("N3: K4 fires (declared 0.3) and both strengths below 0.5 -> robust",
      n3_case(f05=0.35, f2=0.2, declared=0.3, not_removed=False)["key"] == "robust")
n3c = n3_case(clamp_valid=False)
check("N3: declared clamp invalid -> not_applicable (quantities still reported)",
      n3c["key"] == "not_applicable" and n3c["applicable"] is False and n3c["K05"]["F_clamp"]["point"] is not None)
n3d = n3_case(drop=("typ_clK2",))
check("N3 with a failed typ_clK2: not_available; F_clamp(K2) not available", n3d["key"] == "not_available"
      and n3d["K2"]["F_clamp"].get("not_available") is True and n3d["K05"]["F_clamp"]["point"] is not None)

# ---- 7. N4 subthreshold cap ----
def n4_case(c, sd=0.004, drop=()):
    S, r = base(seed=9)
    put_F(S, "clock45_cap", c, r=r, sd=sd)
    put_F(S, "lag45_cap", 0.4, clock="clock45_cap", r=r, sd=0.003)
    put_loss(S, "dose45_cap", 0.02, r=r, sd=0.003)
    return Y.read_N4(VV({k: v for k, v in S.items() if k not in drop}))


n4 = n4_case(0.2)
check("N4: C_cap 0.2 (upper bound < 0.5) -> requires; F_cap 0.4",
      n4["key"] == "requires" and close(n4["C_cap"]["point"], 0.2)
      and close(n4["F_cap"]["point"], 0.4))
check("N4: C_cap 0.9 (lower bound > 0.5) -> not_explained", n4_case(0.9)["key"] == "not_explained")
n4 = n4_case(0.5, sd=0.02)
check("N4: C_cap 0.5 with an interval across 0.5 -> partly",
      n4["key"] == "partly" and n4["C_cap"]["lo"] < 0.5 < n4["C_cap"]["hi"])
n4 = n4_case(0.45, sd=0.03)
check("N4: C_cap point 0.45 but upper bound > 0.5 -> partly (the bound decides, not the point)",
      n4["key"] == "partly" and close(n4["C_cap"]["point"], 0.45) and n4["C_cap"]["hi"] > 0.5)
n4 = n4_case(0.2, drop=("dose45_cap",))
check("N4 with a failed dose45_cap: not available, no key; C_cap still computed",
      n4["available"] is False and n4["key"] is None and n4["D_M_cap"].get("not_available") is True
      and n4["C_cap"]["point"] is not None)

# ---- 8. N5 weight-space read-out ----
Wd, r = base(seed=10)
put_F(Wd, "lag45", 0.8, r=r, sd=0.003); put_loss(Wd, "dose45", 0.03, r=r, sd=0.003)
Wd["typ_cl"] = Wd["typ"] + zm(r, 40, 0.003)
Wd["clock45_cl"] = Wd["typ_cl"] - 0.7 * (Wd["typ"] - Wd["clock45"]) + zm(r, 40, 0.003)
put_F(Wd, "lag45_cl", 0.6, ref="typ_cl", clock="clock45_cl", r=r, sd=0.003)
n5 = Y.read_N5(VV({}, w_sel=Wd), "C")
check("N5: F_w 0.8 -> band A, differs from C; F_w,cl 0.6, F_clamp,w 0.7, D_M,w 0.03",
      n5["band_w"] == "A" and n5["band_differs"] is True and close(n5["F_w_cl"]["point"], 0.6)
      and close(n5["F_clamp_w"]["point"], 0.7) and close(n5["D_M_w"]["point"], 0.03))
check("N5: same against a primary band A -> band_differs False", Y.read_N5(VV({}, w_sel=Wd), "A")["band_differs"] is False)


# ---- 9. records: failed, missing and NaN values ----
def recs_for(arms, seeds, val=0.5, wsel=(0.3, 0.3, 0.3)):
    return [{"arm": a, "seed": s, "adult": {"mean_selectivity": val, "rateE": 8.0, "ei_ratio": 1.0},
             "w_sel_traj": [0.1] + list(wsel)} for a in arms for s in seeds]


rc = recs_for(["typ", "lag45", "mix45", "dose45"], [1, 2, 3])
rc[4] = {"arm": "lag45", "seed": 2, "failed": "Traceback (synthetic)"}
rc[7]["adult"]["mean_selectivity"] = None
rc = [x for x in rc if not (x["arm"] == "dose45" and x["seed"] == 3)]
rc[0]["w_sel_traj"][-1] = None
V, T = Y.readouts(rc, [1, 2, 3], ["typ", "lag45", "mix45", "dose45"], 3)
check("records: a failed seed, a null value or a missing seed leaves the arm out; a null w_sel leaves only w_sel out",
      sorted(V["S"]) == ["typ"] and "typ" not in V["w_sel"] and "typ" in V["rateE"] and T["lag45"][2].get("failed"))

# ---- 10. end to end: the script in --code-test mode on a synthetic results folder ----
ARMS1 = (["typ"] + [f"{r_}{d}" for d in (20, 45, 60) for r_ in ("clock", "lag", "mix", "dose")] + ["lagLR45", "lagKM45"]
         + ["splitDT45", "egaba45", "gcond45", "typ_cl", "clock45_cl", "lag45_cl", "mix45_cl", "dose45_cl", "splitDT45_cl"]
         + ["typ_rd1", "typ_rd2", "clock45_rd1", "clock45_rd2"] + list(Y.ADDITION_ARMS["A1"]) + list(Y.ADDITION_ARMS["A2"]))
DECL = {"primary_delay": 45, "delays": [20, 45, 60], "n_adult": 3, "sensitivity_lag_metrics": {"lagLR": "", "lagKM": ""},
        "additions_enabled": ["A1", "A2"],
        "addition_arms": {"A1": list(Y.ADDITION_ARMS["A1"]), "A2": list(Y.ADDITION_ARMS["A2"])},
        "clamp_below_pcw": 46.0, "clamp_targets_hz": [8.0, 15.0],
        "clamp_check_arms": ["clock45_cl", "lag45_cl", "mix45_cl", "dose45_cl"]}


def synthetic_results(d, n=10, k="C"):
    """Writes the five input files of the secondary reading (all synthetic) to d; returns the sharpness used."""
    S, r = base(n=n, seed=11)
    z = lambda sd=0.003: zm(r, n, sd)
    for dd in (20, 45, 60):
        put_F(S, f"lag{dd}", FC[f"F_lag{dd}"][k], clock=f"clock{dd}", r=r, sd=0.003)
        put_F(S, f"mix{dd}", FC[f"F_mix{dd}"][k], clock=f"clock{dd}", r=r, sd=0.003)
        put_loss(S, f"dose{dd}", 0.02, r=r, sd=0.003)
    put_F(S, "dose45", FC["chloride_share_off"][k], r=r, sd=0.003)
    put_F(S, "splitDT45", FC["gate_share_off"][k], r=r, sd=0.003)
    for a in ("lagLR45", "lagKM45"):
        put_F(S, a, FC["F_lag45"][k] + 0.02, r=r, sd=0.003)
    for a in ("egaba45", "gcond45"):
        put_F(S, a, 0.3, r=r, sd=0.003)
    S["typ_cl"] = S["typ"] + z(); S["clock45_cl"] = S["typ_cl"] - 0.9 * (S["typ"] - S["clock45"]) + z()
    put_F(S, "lag45_cl", FC["F_lag45"][k], ref="typ_cl", clock="clock45_cl", r=r, sd=0.003)
    put_F(S, "mix45_cl", 0.7, ref="typ_cl", clock="clock45_cl", r=r, sd=0.003)
    put_F(S, "splitDT45_cl", 0.6, ref="typ_cl", clock="clock45_cl", r=r, sd=0.003)
    put_loss(S, "dose45_cl", 0.02, ref="typ_cl", r=r, sd=0.003)
    for a, b in (("typ_rd1", "typ"), ("typ_rd2", "typ"), ("clock45_rd1", "clock45"), ("clock45_rd2", "clock45")):
        S[a] = S[b] + z()
    for w in (25, 75):
        for dd in (20, 45):
            put_F(S, f"mixw{w}d{dd}", FC[f"F_mixw{w}d{dd}"][k], clock=f"clock{dd}", r=r, sd=0.003)
    put_F(S, "lag15", 0.2, clock="clock15", r=r, sd=0.003); put_F(S, "mix15", 0.6, clock="clock15", r=r, sd=0.003)
    put_F(S, "clockDM45", FC["F_clockDM45"][k], r=r, sd=0.003)
    put_loss(S, "kcc2low", 0.01, r=r, sd=0.003)
    S["H_typ"] = S["typ"] * 1.01 + z(); put_loss(S, "H_clock", 0.25, ref="H_typ", r=r, sd=0.003)
    put_F(S, "H_lag", FC["H_F_lag"][k], ref="H_typ", clock="H_clock", r=r, sd=0.003)
    put_F(S, "H_dose", FC["H_F_dose"][k], ref="H_typ", clock="H_clock", r=r, sd=0.003)
    for v in Y.VARIANTS:
        S[f"{v}_typ"] = S["typ"] + z(); put_loss(S, f"{v}_clock45", 0.236, ref=f"{v}_typ", r=r, sd=0.003)
        vk = dict(ref=f"{v}_typ", clock=f"{v}_clock45", r=r, sd=0.003)
        put_F(S, f"{v}_lag45", FC["V4_F_lag45" if v == "V4" else "F_lag45"][k], **vk)
        put_F(S, f"{v}_dose45", FC["V4_F_dose45"][k] if v == "V4" else 0.05, **vk)
    for kk in ("K05", "K2"):
        S[f"typ_cl{kk}"] = S["typ"] + z(); S[f"clock45_cl{kk}"] = S[f"typ_cl{kk}"] - 0.9 * (S["typ"] - S["clock45"]) + z()
    put_F(S, "clock45_cap", 0.3, r=r, sd=0.003); put_F(S, "lag45_cap", 0.4, clock="clock45_cap", r=r, sd=0.003)
    put_loss(S, "dose45_cap", 0.02, r=r, sd=0.003)
    seeds = [int(x) for x in r.integers(11, 2 ** 32 - 1, n)]
    grid = [20.0, 23.8, 28.3, 33.6, 39.9, 44.0, 45.8, 54.6, 300.0, 400.0, 500.0]

    def rec(a, i, s):
        rr = np.random.default_rng([i, len(a)])
        return {"arm": a, "seed": s, "wall_s": 1.0,
                "adult": {"mean_selectivity": float(S[a][i]), "ei_ratio": float(0.9 + 0.01 * rr.random()),
                          "rateE": float(8 + 0.1 * rr.random()), "mean_selectivity_n_zero": 0,
                          "mean_selectivity_n_nonfinite": 0},
                "traj": {"pcw": grid, "mean_selectivity": [float(S[a][i])] * len(grid),
                         "rateE": list(8 + rr.normal(0, 0.3, len(grid))), "rateI": list(15 + rr.normal(0, 0.5, len(grid)))},
                "w_sel_traj": [0.2] * (len(grid) - 3) + [float(S[a][i]) + 0.1] * 3, "theta_at_clip_traj": [0.0] * len(grid)}

    beacon = hashlib.sha256(b"exp70s code test, not a beacon value").hexdigest()
    R1 = {"experiment": "exp70_declared_tests", "declared": DECL, "arms": ARMS1, "seeds": seeds, "beacon_value": beacon,
          "grid_pcw": grid, "freeze_manifest_sha256": "code-test", "git_head": "code-test",
          "reproduction_checks_passed": True, "raw_content_sha256": {}, "n_failed": 0, "failed": [],
          "records": [rec(a, i, s) for i, s in enumerate(seeds) for a in ARMS1]}
    R4 = {"experiment": "exp70x_additions", "arms": list(Y.RUN4_ARMS), "seeds": seeds, "beacon_value": beacon,
          "k7x_passed": True, "cross_run_identity": True, "d_m": 35.712, "K_star": 10,
          "n3_settle_bouts": {"K05": 5, "K2": 20},
          "grids": {"declared": grid, "V4": grid}, "n_failed": 0, "failed": [],
          "records": [rec(a, i, s) for i, s in enumerate(seeds) for a in Y.RUN4_ARMS]}
    S1 = {a: S[a] for a in ARMS1}
    o1, o2 = X.test1(S1, DECL), X.test2(S1)
    v1, v2 = X.verdicts1(o1, True, DECL), X.verdicts2(o2, True, None)
    v3 = {"K2_fires": False, "decoding": {"K3_fires": False, "functional_under_lag": False}}
    R = {"seeds": seeds, "inputs": {"beacon_value": beacon}, "test1": o1, "test2": o2,
         "verdicts": {"test1": v1, "test2": v2, "combined": X.combine(v1, v2, v3, True, True)}}
    L = {"experiment": "exp70_ledger_forecast", "accounts": list(Y.ACCOUNTS), "scored": SCORED, "forecasts": FC,
         "kappa": 1.7902, "d_m": 35.712, "X": {}, "per_age": {}, "appendix_b_reproduced": True, "kappa_reproduced": True}
    os.makedirs(os.path.join(d, "exp70_raw"), exist_ok=True)
    for name, obj in (("exp70_declared_tests.json", R1), ("exp70x_additions.json", R4), ("exp70_reading.json", X.clean(R)),
                      ("exp70_ledger_forecast.json", L)):
        with open(os.path.join(d, name), "w") as fh:
            json.dump(obj, fh, indent=1, allow_nan=False)
    for i, s in enumerate(seeds):
        Wf = {}
        for j, a in enumerate(Y.SATURATION_ARMS):
            w = np.random.default_rng([i, j]).uniform(0, 4, (400, 32)).astype(np.float32)
            w[:, :8] = 0.0; w[:, 8:8 + 4 * (j + 1)] = 4.0       # 4, 8 or 12 of 24 nonzero entries per row saturated
            Wf[f"{a}__W_ff"] = w
        np.savez_compressed(os.path.join(d, "exp70_raw", f"seed{s}.npz"), **Wf)
    return S, seeds


def run_script(d):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    p = subprocess.run([sys.executable, SCRIPT, "--code-test", d], capture_output=True, text=True, env=env)
    out = json.load(open(os.path.join(d, Y.OUT_NAME))) if p.returncode == 0 else None
    return p, out


def edit_json(d, name, fn):
    path = os.path.join(d, name)
    obj = json.load(open(path))
    fn(obj)
    with open(path, "w") as fh:
        json.dump(obj, fh)


SCHEMA = {"inputs": ["exp70_reading_sha256", "exp70_declared_tests_sha256", "exp70x_sha256", "ledger_sha256",
                     "beacon_value"],
          "primary": ["scenario", "band", "clamp_valid", "F_clamp_point"],
          "A1": ["available", "F45_w_points", "w_star45", "rises_strictly", "F20_w"],
          "A2": ["available", "D15", "F15_lag", "F15_mix", "F15_interpretable", "band15_lag", "band15_mix", "R15",
                 "no_lasting_deficit_15", "T_DM", "F_DM", "dose_key", "saturation"],
          "A3": ["available", "L", "no_deficit", "rateE_ratio", "ei_ratio_ratio"],
          "A4": ["available", "d_m", "deficit_H", "F_H", "D_M_H", "band_H", "band_differs"],
          "A6": list(Y.VARIANTS), "sensitivity": ["lagLR45", "lagKM45"], "robustness": ["changed", "clause"],
          "N1": ["scored", "n_available", "observed", "forecasts", "accounts", "best", "best_share", "abstract_sentence",
                 "results_sentence"],
          "N3": ["applicable", "K05", "K2", "key"], "N4": ["available", "C_cap", "F_cap", "D_M_cap", "key"],
          "N5": ["deficit_w", "F_w", "F_w_cl", "D_M_w", "F_clamp_w", "band_w", "band_differs"], "s2a_sentence": []}
INTERVAL = ["point", "lo", "hi", "lo90", "hi90", "n_seeds"]

tmp_base = os.environ.get("EXP70S_TEST_TMP")
if tmp_base:
    os.makedirs(tmp_base, exist_ok=True)
TMP = tempfile.mkdtemp(prefix="exp70s_", dir=tmp_base)
try:
    d0 = os.path.join(TMP, "results")
    S_e2e, seeds_e2e = synthetic_results(d0)
    p, out = run_script(d0)
    check("end to end: the script runs in --code-test mode on a synthetic results folder",
          p.returncode == 0 and out is not None)
    printed = p.stdout.replace(os.path.join(d0, Y.OUT_NAME), "")
    check("end to end: --code-test prints only section names, never a value",
          p.stdout.startswith("code test: wrote") and "sections" in p.stdout and not re.search(r"\d\.\d|\d{2,}", printed))
    out = out or {}
    check("end to end: every section and key of docs/EXP70_OUTPUTS.md section 5 is present",
          all(s in out and all(k in out[s] for k in ks) for s, ks in SCHEMA.items())
          and all(k in out["A6"][v] for v in Y.VARIANTS for k in ("available", "deficit", "F", "D_M", "band", "band_differs",
                                                                   "rateE_ratio", "ei_ratio_ratio"))
          and all(k in out["A2"]["T_DM"] for k in INTERVAL)
          and all(k in out["N3"]["K2"] for k in ("settle_bouts", "clamp_valid", "F_clamp")))
    files = {"exp70_reading_sha256": "exp70_reading.json", "exp70_declared_tests_sha256": "exp70_declared_tests.json",
             "exp70x_sha256": "exp70x_additions.json", "ledger_sha256": "exp70_ledger_forecast.json"}
    sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
    check("end to end: inputs record the SHA-256 of every input file, the npz files included",
          all(out.get("inputs", {}).get(k) == sha(os.path.join(d0, f)) for k, f in files.items())
          and out["inputs"]["exp70_raw_npz_sha256"]
          == {str(s): sha(os.path.join(d0, "exp70_raw", f"seed{s}.npz")) for s in seeds_e2e})
    Rr = json.load(open(os.path.join(d0, "exp70_reading.json")))
    check("end to end: the primary verdict is copied from the reading",
          out["primary"]["scenario"] == Rr["verdicts"]["combined"]["scenario"]
          and out["primary"]["band"] == Rr["verdicts"]["test1"]["band"])
    check("end to end: data from account C -> the ledger names C, with the abstract sentence",
          out["N1"]["best"] == "C" and out["N1"]["abstract_sentence"] == Y.LEDGER_ABSTRACT.format(Y.LEDGER_TRACKED["C"])
          and out["N1"]["n_available"] == 17 and out["N1"]["forecast_file"]["appendix_b_reproduced"] is True
          and out["N1"]["forecast_file"]["scored_names_known"] is True)
    check("end to end: F(45, 0) = 0.412 >= 1/3 -> w* = 0; C's points rise strictly -> the declared S2a sentence",
          out["A1"]["w_star45"]["point"] == 0.0 and out["A1"]["rises_strictly"] is True
          and out["s2a_sentence"] == X.SENTENCES["S2a"])
    check("end to end: saturation 4, 8 and 12 of 24 nonzero entries for typ, clock45 and clockDM45",
          all(close(out["A2"]["saturation"][a]["point"], (j + 1) / 6, 1e-6) for j, a in enumerate(Y.SATURATION_ARMS)))
    check("end to end: clamp strengths pass and keep the declared side -> N3 robust; robustness clause held",
          out["N3"]["key"] == "robust"
          and out["robustness"]["clause"] == "The verdict held under all eight declared variants")

    d1 = os.path.join(TMP, "no_exp70x"); shutil.copytree(d0, d1); os.remove(os.path.join(d1, "exp70x_additions.json"))
    p, out = run_script(d1)
    check("end to end, exp70x missing: runs; run-4 additions not available; ledger scored on 13 quantities",
          p.returncode == 0 and out["A3"]["available"] is False
          and out["robustness"]["not_available"] == ["A4"] + list(Y.VARIANTS)
          and out["N3"]["key"] == "not_available" and out["N4"]["key"] is None and out["N1"]["n_available"] == 13
          and out["N1"]["scored"] is True and out["inputs"]["exp70x_sha256"] is None)
    d2 = os.path.join(TMP, "failed_arm"); shutil.copytree(d0, d2)
    edit_json(d2, "exp70x_additions.json", lambda o: o["records"].__setitem__(
        next(i for i, x in enumerate(o["records"]) if x["arm"] == "V2_lag45"),
        {"arm": "V2_lag45", "seed": o["seeds"][0], "failed": "Traceback (synthetic)"}))
    p, out = run_script(d2)
    check("end to end, one failed V2_lag45 job: runs; only V2 not available and named so in the clause",
          p.returncode == 0 and out["A6"]["V2"]["available"] is False and out["A6"]["V2"]["F"].get("not_available") is True
          and out["A6"]["V1a"]["available"] is True and out["robustness"]["not_available"] == ["V2"]
          and out["robustness"]["results_note"] == "not available under V2"
          and "not available" not in out["robustness"]["clause"])
    d3 = os.path.join(TMP, "seed_order"); shutil.copytree(d0, d3)
    edit_json(d3, "exp70x_additions.json", lambda o: o.__setitem__("seeds", o["seeds"][::-1]))
    p, _ = run_script(d3)
    check("end to end: run 4 lists the seeds in another order -> refused", p.returncode != 0 and "REFUSED" in p.stderr)
    d4 = os.path.join(TMP, "no_verdict"); shutil.copytree(d0, d4)
    edit_json(d4, "exp70_reading.json",
              lambda o: o["verdicts"].__setitem__("combined", {"scenario": "no verdict", "reason": "K7"}))
    p, _ = run_script(d4)
    check("end to end: the reading holds no scenario -> refused", p.returncode != 0 and "REFUSED" in p.stderr)
    d5 = os.path.join(TMP, "other_reading"); shutil.copytree(d0, d5)
    edit_json(d5, "exp70_reading.json",
              lambda o: o["test1"]["F_lag45"].__setitem__("point", o["test1"]["F_lag45"]["point"] + 0.01))
    p, _ = run_script(d5)
    check("end to end: a reading not computed from these records -> refused", p.returncode != 0 and "REFUSED" in p.stderr)

    man = os.path.join(TMP, "FREEZE_MANIFEST_exp70.json")
    saved, Y.MANIFEST = Y.MANIFEST, man
    try:
        outcomes, good = [], sha(os.path.join(d0, "exp70_ledger_forecast.json"))
        for content in (None, {"files": {"results/exp70_ledger_forecast.json": "0" * 64}},
                        {"files": {"results/exp70_ledger_forecast.json": good}}):
            if content is not None:
                with open(man, "w") as fh:
                    json.dump(content, fh)
            try:
                outcomes.append(Y.secondary(d0, declared=True)["inputs"]["ledger_sha256_frozen"] is not None)
            except SystemExit:
                outcomes.append("refused")
        check("declared reading: refused without the manifest or on a changed ledger forecast; runs when the hash matches",
              outcomes == ["refused", "refused", True])
    finally:
        Y.MANIFEST = saved
finally:
    shutil.rmtree(TMP, ignore_errors=True)

print(f"{len(FAILS)} failure(s)")
sys.exit(1 if FAILS else 0)
