"""Secondary reading of experiment 70 (DECLARATION_exp70.md section 8): every secondary and exploratory quantity.

It runs only after the verdict of analysis/exp70_reading.py has been signed, and it never changes that verdict: the
scenario, the primary band and the clamp's validity are copied from results/exp70_reading.json. Inputs:
results/exp70_reading.json; results/exp70_declared_tests.json and results/exp70_raw/seed<s>.npz (run 1: core arms and
additions A1 and A2); results/exp70x_additions.json (run 4: A3, A4, A6, N3 and N4); results/exp70_ledger_forecast.json
(N1's forecasts, posted with the registration). Output: results/exp70s_secondary_reading.json, in the structure of
docs/EXP70_OUTPUTS.md section 5, with the SHA-256 of every input file. The script refuses to run if the reading holds no
scenario, if run 1 and run 4 do not list the same seeds in the same order, if the reading was not computed from run 1's
records, or (declared reading only) if the ledger forecast differs from the one hashed in FREEZE_MANIFEST_exp70.json.

Each quantity is computed per seed (the seed is the unit; ratios are ratios of seed sums) from the adult read-outs in
the declared seed order: sharpness, and also rates and E/I ratio (A3, A6), weight-space selectivity (N5) and the saved
final weights (A2), with the functions and constants of analysis/exp70_reading.py. Every interval is
exp70_reading.boot, a paired percentile bootstrap on the quantity's own named stream; a quantity the core reading
already computes keeps the core's stream name, so its interval is identical there. w*(45) and the ledger each use one
matrix of resampled seeds, shared by every arm they need, across both runs. A failed or missing arm makes only the
quantities that need it "not available"; the addition it belongs to is then reported as not available and its declared
readings (bands, keys, wording) are not made. Nothing else is blocked. The robustness clause, the ledger sentences and
the S2a wording are generated here, never by hand.

Modes
  (default)         reads results/, writes results/exp70s_secondary_reading.json and prints a short summary.
  --code-test DIR   reads DIR instead of results/, writes DIR/exp70s_secondary_reading.json and prints only the names
                    of the sections produced, never a value (code tests on synthetic or smoke outputs).
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from gabaswitch.network import NetworkConfig
from exp70_reading import (BOOT_SEED, CLAMP_SHARE, CLAMP_TOL, F_BAND_A, F_MIN, K4_F_MAX, N_BOOT, SENTENCES, SESOI,
                           THETA_CLIP_MAX, band_of, boot, clamp_check, clean, loss, mean_, present, ratio_sums)

# ---- constants of the secondary reading (DECLARATION_exp70.md section 8 and Appendix A) ----
RESULTS = os.path.join(ROOT, "results")
MANIFEST = os.path.join(ROOT, "FREEZE_MANIFEST_exp70.json")
OUT_NAME = "exp70s_secondary_reading.json"
SCENARIOS = ("S1", "S2a", "S2b", "S3", "S4")
W_LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)      # A1: F(45, w) joined by straight lines over these w; F(45, 1) = 1
W_KEYS = ("0", "0.25", "0.5", "0.75", "1")
W_MAX_FF, SAT_TOL = NetworkConfig().wmax_ff, 1e-6   # A2: a final W_ff entry is saturated if within 1e-6 of the bound (4.0)
ACCOUNTS = ("R", "C", "P")                  # N1: dose; dose counted by GABA maturity; prenatal dose only
LEDGER_TOL_45, LEDGER_TOL_MAE = 0.10, 0.10  # an account holds if |F_obs(45, lag) - F_k| <= 0.10 and its MAE <= 0.10
LEDGER_MARGIN, LEDGER_SHARE = 0.05, 0.95    # best: lowest MAE, at least 0.05 below the next, lowest in >= 95% of resamples
LEDGER_MIN_AVAILABLE = 12                   # the ledger is scored only if at least 12 of the 17 quantities are available
LEDGER_QUANTITIES = {   # observed counterpart of each scored quantity (docs/EXP70_OUTPUTS.md section 3), in the declared
    # order: name in results/exp70_ledger_forecast.json -> (reference, arm, clock), F = sum(ref - arm)/sum(ref - clock)
    **{f"F_{r}{d}": ("typ", f"{r}{d}", f"clock{d}") for r in ("lag", "mix") for d in (20, 45, 60)},
    **{f"F_mixw{w}d{d}": ("typ", f"mixw{w}d{d}", f"clock{d}") for d in (20, 45) for w in (25, 75)},
    "F_clockDM45": ("typ", "clockDM45", "clock45"),
    "chloride_share_off": ("typ", "dose45", "clock45"), "gate_share_off": ("typ", "splitDT45", "clock45"),
    "V4_F_lag45": ("V4_typ", "V4_lag45", "V4_clock45"), "V4_F_dose45": ("V4_typ", "V4_dose45", "V4_clock45"),
    "H_F_lag": ("H_typ", "H_lag", "H_clock"), "H_F_dose": ("H_typ", "H_dose", "H_clock")}
LEDGER_TRACKED = {"R": "the plasticity dose the closure rule failed to restore",
                  "C": "that dose counted by GABA maturity", "P": "plasticity before birth only"}
LEDGER_ABSTRACT = "The results matched an exposure account fixed before the run: the adult deficit tracked {}."
LEDGER_NONE = "None of the three exposure accounts fixed before the run matched the results"
LEDGER_NOT_SEPARATED = ("At least one exposure account fixed before the run matched the results, but the data did not "
                        "single out one account")
LEDGER_NOT_SCORED = "The exposure ledger was not scored: {} of {} quantities were available, fewer than the {} required"
VARIANTS = ("V1a", "V1b", "V2", "V3", "V4")                    # A6
ROBUSTNESS_VARIANTS = ("lagLR45", "lagKM45", "A4") + VARIANTS  # the eight declared variants of the robustness clause
PLAIN_NAMES = {"lagLR45": "the log-ratio lag", "lagKM45": "the KCC2-midpoint lag", "A4": "single-nucleus KCC2 timing",
               "V1a": "slower homeostats", "V1b": "faster homeostats", "V2": "more bouts at half gain",
               "V3": "a larger network", "V4": "a log-spaced age grid"}   # the names the clause uses (section 8)
CLAUSE_MAX_NAMED = 3   # more band changes than this are counted, not named, in the clause; the Results name each one
ADDITION_ARMS = {
    "A1": ("mixw25d20", "mixw75d20", "mixw25d45", "mixw75d45"),
    "A2": ("clock15", "lag15", "mix15", "clockDM45"),
    "A3": ("kcc2low",),
    "A4": ("H_typ", "H_clock", "H_lag", "H_dose"),
    **{v: tuple(f"{v}_{b}" for b in ("typ", "clock45", "lag45", "dose45")) for v in VARIANTS},
    "N3": ("typ_clK05", "clock45_clK05", "typ_clK2", "clock45_clK2"),
    "N4": ("clock45_cap", "lag45_cap", "dose45_cap")}
RUN4_ARMS = tuple(a for u in ("A3", "A4") + VARIANTS + ("N3", "N4") for a in ADDITION_ARMS[u])
N3_STRENGTHS = ("K05", "K2")               # floor(K*/2) and 2K* settling bouts; the counts come from exp70x's output
SATURATION_ARMS = ("typ", "clock45", "clockDM45")


# ----------------------------------------------------------------------------------------------------------------- #
# helpers
# ----------------------------------------------------------------------------------------------------------------- #
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stream_index(key: str, n: int):
    """The N_BOOT x n matrix of resampled seed indices of exp70_reading.boot's stream `key`
    (default_rng([BOOT_SEED, h(key)])). Used by the ledger, whose statistic (which account is lowest) is a share of
    resamples, not an interval."""
    rng = np.random.default_rng([BOOT_SEED, int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)])
    return rng.integers(0, n, size=(N_BOOT, n))


def na():
    """A quantity that cannot be computed because an arm it needs failed or is missing."""
    return {"point": None, "lo": None, "hi": None, "lo90": None, "hi90": None, "n_seeds": None, "not_available": True}


def have(V: dict, *arms) -> bool:
    return all(a in V for a in arms)


def rs(V, num, den, key):
    """Sum_s(V[num0] - V[num1]) / Sum_s(V[den0] - V[den1]) with its interval (stream `key`)."""
    if not have(V, *num, *den):
        return na()
    return boot(ratio_sums, V[num[0]] - V[num[1]], V[den[0]] - V[den[1]], key=key)


def F_of(V, ref, arm, clock, key):
    """Closure-type fraction F = Sum(ref - arm) / Sum(ref - clock)."""
    return rs(V, (ref, arm), (ref, clock), key)


def loss_of(V, arm, ref, key):
    """1 - mean(arm) / mean(ref)."""
    return boot(loss, V[arm], V[ref], key=key) if have(V, arm, ref) else na()


def ratio_of(V, arm, ref, key):
    """Sum(arm) / Sum(ref), for the adult rate and E/I ratios."""
    return boot(ratio_sums, V[arm], V[ref], key=key) if have(V, arm, ref) else na()


def point_F(ref, arm, clock) -> float:
    """The point of F exactly as exp70_reading.boot computes it (bit-identical to the core reading's points)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(ratio_sums((ref - arm)[None], (ref - clock)[None])[0])


def inside90(q) -> bool:
    """The 90% interval lies inside +/-SESOI (equivalence; the same rule as exp70_reading's 'no lasting deficit')."""
    return bool(q.get("lo90") is not None and q.get("hi90") is not None and q["lo90"] > -SESOI and q["hi90"] < SESOI)


def gated_band(deficit, F) -> str:
    """Section 4 band of F, given only if the matching clock deficit's lower 95% bound is >= SESOI (A4, A6)."""
    return band_of(F) if deficit.get("lo") is not None and deficit["lo"] >= SESOI else "uninformative"


def _and(names) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def saturation_share(W) -> float:
    """Share of the nonzero final W_ff entries that lie within SAT_TOL of the bound W_MAX_FF (A2)."""
    W = np.asarray(W, float)
    nz = W != 0
    return float(np.mean(np.abs(W[nz] - W_MAX_FF) <= SAT_TOL)) if nz.any() else float("nan")


def _adult_tail(traj, n_adult):
    tail = list(traj or [])[-n_adult:]
    if len(tail) < n_adult or any(x is None for x in tail):
        return None
    return float(np.mean(tail))


def readouts(records, seeds, arms, n_adult):
    """field -> arm -> adult values per seed in the declared seed order (S: sharpness; rateE; ei_ratio; w_sel: mean of
    the last n_adult entries of w_sel_traj). An arm is left out of a field if any seed's record is missing or failed or
    its value is not finite; every quantity that needs it then becomes not available. Also returns T[arm][seed]."""
    T = {}
    for r in records:
        T.setdefault(r.get("arm"), {})[r.get("seed")] = r
    get = {"S": lambda r: r["adult"].get("mean_selectivity"), "rateE": lambda r: r["adult"].get("rateE"),
           "ei_ratio": lambda r: r["adult"].get("ei_ratio"), "w_sel": lambda r: _adult_tail(r.get("w_sel_traj"), n_adult)}
    out = {f: {} for f in get}
    for a in arms:
        recs = [T.get(a, {}).get(s) for s in seeds]
        if not recs or any(r is None or "failed" in r or not isinstance(r.get("adult"), dict) for r in recs):
            continue
        for f, g in get.items():
            v = [g(r) for r in recs]
            if all(isinstance(x, (int, float)) and np.isfinite(x) for x in v):
                out[f][a] = np.array(v, float)
    return out, T


# ----------------------------------------------------------------------------------------------------------------- #
# A1: closure share
# ----------------------------------------------------------------------------------------------------------------- #
def wstar(F0, F25, F50, F75):
    """w*(45): the first w at which the straight lines joining (0, F0), (0.25, F25), (0.5, F50), (0.75, F75) and
    (1, 1) reach 1/3; 0 if F0 >= 1/3; never above 1. Scalars, or arrays with one value per resample."""
    f = [np.atleast_1d(np.asarray(x, float)) for x in (F0, F25, F50, F75)]
    f.append(np.ones_like(f[0]))
    done = f[0] >= F_MIN
    out = np.where(done, 0.0, np.nan)
    for i in range(len(W_LEVELS) - 1):
        hit = ~done & (f[i + 1] >= F_MIN)      # f[i] < 1/3 here, so the segment crosses 1/3 within (w_i, w_i+1]
        with np.errstate(invalid="ignore", divide="ignore"):
            cross = W_LEVELS[i] + (W_LEVELS[i + 1] - W_LEVELS[i]) * (F_MIN - f[i]) / (f[i + 1] - f[i])
        out = np.where(hit, cross, out)
        done = done | hit
    out = np.where(np.all([np.isfinite(x) for x in f], axis=0), np.minimum(out, 1.0), np.nan)
    return out if np.ndim(F0) else float(out[0])


def _wstar_stat(typ, clock, lag, w25, mix, w75):
    with np.errstate(invalid="ignore", divide="ignore"):
        den = (typ - clock).sum(1)
        return wstar(*[(typ - a).sum(1) / den for a in (lag, w25, mix, w75)])


def read_A1(V):
    S, arms45 = V["S"], ("typ", "clock45", "lag45", "mixw25d45", "mix45", "mixw75d45")
    o = {"status": "secondary", "available": have(S, *ADDITION_ARMS["A1"])}
    if have(S, *arms45):
        pts = [point_F(S["typ"], S[a], S["clock45"]) for a in arms45[2:]] + [1.0]
        o["F45_w_points"] = dict(zip(W_KEYS, pts))
        o["w_star45"] = boot(_wstar_stat, *[S[a] for a in arms45], key="w_star45")   # one index matrix for all arms
        rises = all(a < b for a, b in zip(pts, pts[1:]))
    else:
        o["F45_w_points"], o["w_star45"], rises = {**{k: None for k in W_KEYS}, "1": 1.0}, na(), None
    o["rises_strictly"] = bool(rises) if o["available"] and rises is not None else None
    o["F20_w"] = {"0.25": F_of(S, "typ", "mixw25d20", "clock20", "F_mixw25d20"),
                  "0.75": F_of(S, "typ", "mixw75d20", "clock20", "F_mixw75d20")}
    return o


def s2a_sentence(a1) -> str:
    """The declared S2a sentence; 'in proportion to' becomes 'depending on' unless A1 is available and its five point
    estimates rise strictly with w."""
    s = SENTENCES["S2a"]
    return s if a1.get("available") and a1.get("rises_strictly") is True else s.replace("in proportion to", "depending on")


# ----------------------------------------------------------------------------------------------------------------- #
# A2: a delay of measured size and a dose-matched clock
# ----------------------------------------------------------------------------------------------------------------- #
def dose_key(T_DM, F_DM):
    """A2's dose key, branches in the declaration's order."""
    if inside90(T_DM):
        return "dose_explains"
    if present(T_DM):
        most = F_DM["point"] is not None and F_DM["lo"] is not None and F_DM["point"] >= F_BAND_A and F_DM["lo"] > F_MIN
        return "timing_matters_most_remains" if most else "timing_matters"
    return "unresolved"


def read_A2(V, sat):
    S = V["S"]
    o = {"status": "secondary", "available": have(S, *ADDITION_ARMS["A2"]),
         "D15": loss_of(S, "clock15", "typ", "deficit_clock15"),           # core stream names: identical intervals
         "F15_lag": F_of(S, "typ", "lag15", "clock15", "F_lag15"),
         "F15_mix": F_of(S, "typ", "mix15", "clock15", "F_mix15"),
         "R15": loss_of(S, "lag15", "typ", "R15"),
         "T_DM": loss_of(S, "clockDM45", "typ", "deficit_clockDM45"),
         "F_DM": F_of(S, "typ", "clockDM45", "clock45", "F_clockDM45"),
         "saturation": {a: boot(mean_, sat[a], key=f"saturation_{a}") if a in sat else na() for a in SATURATION_ARMS}}
    if o["available"]:
        interp = o["D15"]["lo"] is not None and o["D15"]["lo"] >= SESOI
        o["F15_interpretable"] = bool(interp)
        o["band15_lag"] = band_of(o["F15_lag"]) if interp else "not interpreted"
        o["band15_mix"] = band_of(o["F15_mix"]) if interp else "not interpreted"
        o["no_lasting_deficit_15"] = inside90(o["R15"])
        o["dose_key"] = dose_key(o["T_DM"], o["F_DM"])
    else:
        o.update(F15_interpretable=None, band15_lag=None, band15_mix=None, no_lasting_deficit_15=None, dose_key=None)
    return o


# ----------------------------------------------------------------------------------------------------------------- #
# A3, A4, A6 and the two sensitivity lags
# ----------------------------------------------------------------------------------------------------------------- #
def read_A3(V):
    S = V["S"]
    o = {"status": "exploratory", "available": have(S, "kcc2low"), "L": loss_of(S, "kcc2low", "typ", "L_kcc2low"),
         "rateE_ratio": ratio_of(V["rateE"], "kcc2low", "typ", "rateE_ratio_kcc2low"),
         "ei_ratio_ratio": ratio_of(V["ei_ratio"], "kcc2low", "typ", "ei_ratio_ratio_kcc2low")}
    o["no_deficit"] = inside90(o["L"]) if o["available"] else None
    return o


def read_A4(V, d_m, primary_band):
    S = V["S"]
    o = {"status": "secondary", "label": "unclamped: not shown independent of prenatal dynamics",
         "available": have(S, *ADDITION_ARMS["A4"]), "d_m": d_m,
         "deficit_H": loss_of(S, "H_clock", "H_typ", "deficit_H"),
         "F_H": F_of(S, "H_typ", "H_lag", "H_clock", "F_H"),
         "D_M_H": loss_of(S, "H_dose", "H_typ", "D_M_H")}
    o["band_H"] = gated_band(o["deficit_H"], o["F_H"]) if o["available"] else None
    o["band_differs"] = bool(o["available"] and o["band_H"] != "uninformative" and o["band_H"] != primary_band)
    return o


def read_A6(V, primary_band):
    S, out = V["S"], {}
    for v in VARIANTS:
        typ, clk, lag, dose = ADDITION_ARMS[v]
        o = {"status": "secondary", "available": have(S, *ADDITION_ARMS[v]),
             "deficit": loss_of(S, clk, typ, f"deficit_{v}"), "F": F_of(S, typ, lag, clk, f"F_{v}"),
             "D_M": loss_of(S, dose, typ, f"D_M_{v}"),
             "rateE_ratio": ratio_of(V["rateE"], clk, typ, f"rateE_ratio_{v}"),
             "ei_ratio_ratio": ratio_of(V["ei_ratio"], clk, typ, f"ei_ratio_ratio_{v}")}
        o["band"] = gated_band(o["deficit"], o["F"]) if o["available"] else None
        o["band_differs"] = bool(o["available"] and o["band"] != "uninformative" and o["band"] != primary_band)
        out[v] = o
    return out


def read_sensitivity(V, primary_band):
    out = {}
    for m in ("lagLR45", "lagKM45"):
        F = F_of(V["S"], "typ", m, "clock45", f"F_{m}")      # the core reading's stream: the same band as its verdict
        band = None if F.get("not_available") else band_of(F)
        out[m] = {"F": F, "band": band, "band_differs": bool(band is not None and band != primary_band)}
    return out


def robustness(sens, a4, a6, n3_key, scenario, primary_band):
    """The abstract's single robustness clause (declaration section 8, 'Abstract, fixed now')."""
    st = {m: ("not available" if sens[m]["band"] is None else "changed" if sens[m]["band_differs"] else "held")
          for m in ("lagLR45", "lagKM45")}
    for name, u, k in [("A4", a4, "band_H")] + [(v, a6[v], "band") for v in VARIANTS]:
        st[name] = ("not available" if not u["available"] else "uninformative" if u[k] == "uninformative" else
                    "changed" if u["band_differs"] else "held")
    pick = lambda s: [n for n in ROBUSTNESS_VARIANTS if st[n] == s]
    changed, uninf, unav = pick("changed"), pick("uninformative"), pick("not available")
    depends = n3_key == "depends"
    words = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight")
    parts = []
    if changed:
        parts.append("The band changed under " + (_and(PLAIN_NAMES[n] for n in changed) if len(changed) <= CLAUSE_MAX_NAMED
                                                  else f"{words[len(changed)]} of the eight declared variants"))
        if "A4" in changed and scenario in ("S1", "S2a"):
            parts.append(f"Band {primary_band} held under the bulk-tissue schedule only")
    if depends:
        parts.append("the clamp result depends on clamp strength")
    if not parts:                       # declaration section 8: uninformative variants are reported in the Results only
        k = len(pick("held"))
        parts.append("The verdict held under all eight declared variants" if k == len(ROBUSTNESS_VARIANTS) else
                     f"The verdict held under the {words[k]} declared variants that could be read" if k else
                     "No declared variant could be read")
    clause = "; ".join(parts)
    note = (["uninformative under " + _and(uninf)] if uninf else []) + (["not available under " + _and(unav)] if unav else [])
    return {"status_by_variant": st, "changed": changed, "changed_plain": [PLAIN_NAMES[n] for n in changed],
            "uninformative": uninf, "not_available": unav,
            "depends_on_clamp_strength": depends, "clause": clause[0].upper() + clause[1:],
            "results_note": "; ".join(note) if note else None}


# ----------------------------------------------------------------------------------------------------------------- #
# N1: exposure ledger
# ----------------------------------------------------------------------------------------------------------------- #
def read_N1(V, forecasts, scored_names=None):
    """Scores the three exposure accounts against the observed values of the scored quantities (the forecast file's
    list, else the 17 declared ones). A quantity is available if its arms and its three forecasts exist."""
    S, forecasts = V["S"], forecasts or {}
    names = list(scored_names or LEDGER_QUANTITIES)
    obs, avail = {}, []
    for q in names:
        arms = LEDGER_QUANTITIES.get(q)
        obs[q] = point_F(*[S[a] for a in arms]) if arms and have(S, *arms) else None
        fc = forecasts.get(q)
        if (obs[q] is not None and np.isfinite(obs[q]) and isinstance(fc, dict) and
                all(isinstance(fc.get(k), (int, float)) for k in ACCOUNTS)):
            avail.append(q)
    m = len(avail)
    scored = m >= LEDGER_MIN_AVAILABLE
    accounts = {k: {"err45": None, "mae": None, "holds": False} for k in ACCOUNTS}
    lowest = margin = share = best = None
    n_nonfinite = 0
    if m:
        Fk = np.array([[forecasts[q][k] for q in avail] for k in ACCOUNTS], float)      # accounts x quantities
        mae = np.abs(np.array([obs[q] for q in avail])[None] - Fk).mean(1)
        for i, k in enumerate(ACCOUNTS):
            e45 = abs(obs["F_lag45"] - forecasts["F_lag45"][k]) if "F_lag45" in avail else None
            accounts[k] = {"err45": e45, "mae": float(mae[i]),
                           "holds": bool(scored and e45 is not None and e45 <= LEDGER_TOL_45 and mae[i] <= LEDGER_TOL_MAE)}
        order = np.argsort(mae, kind="stable")
        lo = int(order[0])
        lowest, margin = ACCOUNTS[lo], float(mae[order[1]] - mae[lo])
        idx = stream_index("ledger", len(S["typ"]))      # one matrix of seed indices for every arm of both runs
        with np.errstate(invalid="ignore", divide="ignore"):
            Fb = np.stack([ratio_sums((S[r] - S[a])[idx], (S[r] - S[c])[idx])
                           for r, a, c in (LEDGER_QUANTITIES[q] for q in avail)], axis=1)    # resamples x quantities
            maeb = np.abs(Fb[:, None, :] - Fk[None]).mean(2)                                  # resamples x accounts
        fin = np.all(np.isfinite(maeb), axis=1)
        n_nonfinite = int(np.sum(~fin))
        share = float(np.mean(fin & (np.argmin(np.where(fin[:, None], maeb, np.inf), axis=1) == lo)))
        if scored and margin >= LEDGER_MARGIN and share >= LEDGER_SHARE:
            best = lowest
    holding = [k for k in ACCOUNTS if accounts[k]["holds"]]
    abstract = LEDGER_ABSTRACT.format(LEDGER_TRACKED[best]) if best is not None and holding == [best] else None
    results = (LEDGER_NOT_SCORED.format(m, len(names), LEDGER_MIN_AVAILABLE) if not scored else
               abstract if abstract else LEDGER_NONE if not holding else LEDGER_NOT_SEPARATED)
    return {"status": "secondary", "scored": bool(scored), "n_available": m, "scored_quantities": names,
            "available_quantities": avail, "observed": obs, "forecasts": {q: forecasts.get(q) for q in names},
            "accounts": accounts, "lowest_error": lowest, "margin_to_next": margin, "best": best, "best_share": share,
            "n_resamples_nonfinite": n_nonfinite, "abstract_sentence": abstract, "results_sentence": results}


# ----------------------------------------------------------------------------------------------------------------- #
# N3, N4 and N5
# ----------------------------------------------------------------------------------------------------------------- #
def read_N3(V, T4, seeds, grid, D, settle, primary):
    """Clamp strength. settle: {"K05": bouts, "K2": bouts}; T4: run-4 records by arm and seed (None if absent)."""
    S = V["S"]
    o = {"status": "secondary", "applicable": primary.get("clamp_valid") is True,
         "check": {"rate_tolerance": CLAMP_TOL, "share_of_prenatal_seed_ages": CLAMP_SHARE,
                   "max_threshold_bound_fraction": THETA_CLIP_MAX}}
    for k in N3_STRENGTHS:
        t, c = f"typ_cl{k}", f"clock45_cl{k}"
        valid, chk = None, None
        if c in S and T4 is not None:
            try:                                # section 5's manipulation check, on this strength's clock45 arm
                chk, valid, _ = clamp_check(T4, seeds, grid, {**D, "clamp_check_arms": [c]})
            except Exception as e:              # reported, never a crash
                chk, valid = f"check failed: {type(e).__name__}: {e}", None
        o[k] = {"settle_bouts": settle.get(k), "clamp_valid": valid, "manipulation_check": chk,
                "F_clamp": rs(S, (t, c), ("typ", "clock45"), f"F_clamp_{k}")}
    o["available"] = bool(have(S, *ADDITION_ARMS["N3"]) and all(o[k]["clamp_valid"] is not None for k in N3_STRENGTHS))
    if not o["applicable"]:
        o["key"] = "not_applicable"
    elif not o["available"]:
        o["key"] = "not_available"
    else:
        Fd = primary.get("F_clamp_point")
        same_side = lambda x: x is not None and Fd is not None and (x < K4_F_MAX) == (Fd < K4_F_MAX)
        robust = all(o[k]["clamp_valid"] is True and same_side(o[k]["F_clamp"]["point"]) for k in N3_STRENGTHS)
        if primary.get("not_removed_by_clamp") is True:       # "not removed by the clamp" needs both lower bounds > 0.5
            robust = robust and all(o[k]["F_clamp"]["lo"] is not None and o[k]["F_clamp"]["lo"] > K4_F_MAX
                                    for k in N3_STRENGTHS)
        o["key"] = "robust" if robust else "depends"
    return o


def read_N4(V):
    S = V["S"]
    o = {"status": "secondary", "available": have(S, *ADDITION_ARMS["N4"]),
         "C_cap": rs(S, ("typ", "clock45_cap"), ("typ", "clock45"), "C_cap"),
         "F_cap": F_of(S, "typ", "lag45_cap", "clock45_cap", "F_cap"),
         "D_M_cap": loss_of(S, "dose45_cap", "typ", "D_M_cap")}
    c = o["C_cap"]
    o["key"] = (None if not o["available"] or c["lo"] is None or c["hi"] is None else
                "requires" if c["hi"] < K4_F_MAX else "not_explained" if c["lo"] > K4_F_MAX else "partly")
    return o


def read_N5(V, primary_band):
    W = V["w_sel"]
    o = {"status": "secondary",
         "deficit_w": loss_of(W, "clock45", "typ", "w_deficit_clock45"),
         "F_w": F_of(W, "typ", "lag45", "clock45", "w_F_lag45"),
         "F_w_cl": F_of(W, "typ_cl", "lag45_cl", "clock45_cl", "w_F_cl"),
         "D_M_w": loss_of(W, "dose45", "typ", "w_D_M45"),
         "F_clamp_w": rs(W, ("typ_cl", "clock45_cl"), ("typ", "clock45"), "w_F_clamp")}
    o["available"] = not o["F_w"].get("not_available", False)
    o["band_w"] = band_of(o["F_w"]) if o["available"] else None
    o["band_differs"] = bool(o["band_w"] is not None and o["band_w"] != primary_band)
    return o


# ----------------------------------------------------------------------------------------------------------------- #
# the whole secondary reading
# ----------------------------------------------------------------------------------------------------------------- #
def load_saturation(res_dir, seeds):
    """Per-seed saturation shares of typ, clock45 and clockDM45 from run 1's raw arrays, and the files' SHA-256."""
    vals, hashes = {a: [] for a in SATURATION_ARMS}, {}
    for s in seeds:
        p, got = os.path.join(res_dir, "exp70_raw", f"seed{s}.npz"), {}
        if os.path.exists(p):
            hashes[str(s)] = sha256_file(p)
            try:
                with np.load(p) as raw:
                    got = {a: saturation_share(raw[f"{a}__W_ff"]) for a in SATURATION_ARMS if f"{a}__W_ff" in raw.files}
            except Exception:                   # an unreadable file makes these values not available
                got = {}
        for a in SATURATION_ARMS:
            vals[a].append(got.get(a))
    return {a: np.array(v, float) for a, v in vals.items() if all(x is not None for x in v)}, hashes


def _all_true(x) -> bool:
    if isinstance(x, dict):
        return all(_all_true(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(_all_true(v) for v in x)
    return x is True


def secondary(res_dir: str, declared: bool = False) -> dict:
    P = {k: os.path.join(res_dir, f) for k, f in (("reading", "exp70_reading.json"), ("run1", "exp70_declared_tests.json"),
                                                   ("run4", "exp70x_additions.json"),
                                                   ("ledger", "exp70_ledger_forecast.json"))}
    for k in ("reading", "run1"):
        if not os.path.exists(P[k]):
            sys.exit(f"REFUSED: {P[k]} is missing")
    R, R1 = json.load(open(P["reading"])), json.load(open(P["run1"]))
    v = R.get("verdicts") or {}
    scenario = (v.get("combined") or {}).get("scenario")
    if scenario not in SCENARIOS:
        sys.exit("REFUSED: exp70_reading.json holds no scenario (S1, S2a, S2b, S3 or S4); the secondary reading runs "
                 "only after a declared verdict")
    seeds = list(R1["seeds"])
    if list(R.get("seeds") or []) != seeds:
        sys.exit("REFUSED: exp70_reading.json was made from a different seed list than exp70_declared_tests.json")
    R4 = json.load(open(P["run4"])) if os.path.exists(P["run4"]) else None
    if R4 is not None and list(R4.get("seeds") or []) != seeds:
        sys.exit("REFUSED: the additions run (exp70x) and the declared run (exp70) do not list the same seeds in the "
                 "same order")
    L = json.load(open(P["ledger"])) if os.path.exists(P["ledger"]) else None
    ledger_sha = sha256_file(P["ledger"]) if L is not None else None
    frozen = None
    if declared:                                # the forecast scored must be the one hashed at the freeze
        man = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {}
        frozen = (man.get("files") or {}).get("results/exp70_ledger_forecast.json")
        if frozen is None or frozen != ledger_sha:
            sys.exit("REFUSED: results/exp70_ledger_forecast.json is missing or differs from the forecast hashed in "
                     "FREEZE_MANIFEST_exp70.json")
    D = R1.get("declared") or {}
    # run 4 is used unless it records a failed check; exp70x stops on a K7x failure, so a real output has passed them
    run4_used = R4 is not None and R4.get("k7x_passed") is not False and R4.get("cross_run_identity") is not False \
        and (not isinstance(R4.get("cross_run_identity"), (dict, list)) or _all_true(R4["cross_run_identity"]))
    arms1 = list(R1.get("arms") or [])
    V, _ = readouts(R1.get("records") or [], seeds, arms1, D["n_adult"])
    T4 = None
    if run4_used:
        V4, T4 = readouts(R4.get("records") or [], seeds, [a for a in RUN4_ARMS if a not in arms1], D["n_adult"])
        V = {f: {**V4[f], **V[f]} for f in V}
    S = V["S"]
    # the core reading must have been computed from these records: its points equal the ones recomputed here
    core = {q: (R.get("test1" if q.startswith("F_") else "test2") or {}).get(q)
            for q in LEDGER_QUANTITIES if not q.startswith(("V4_", "H_"))}
    for q, c in core.items():
        ref, arm, clk = LEDGER_QUANTITIES[q]
        cp = c.get("point") if isinstance(c, dict) else None
        if cp is not None and have(S, ref, arm, clk) and point_F(S[ref], S[arm], S[clk]) != cp:
            sys.exit(f"REFUSED: exp70_reading.json was not computed from these records ({q} differs)")
    t2 = R.get("test2") or {}
    primary = {"scenario": scenario, "band": (v.get("test1") or {}).get("band"),
               "clamp_valid": (v.get("test2") or {}).get("clamp_valid"),
               "F_clamp_point": (t2.get("F_clamp") or {}).get("point"),
               "not_removed_by_clamp": (v.get("test2") or {}).get("not_removed_by_clamp"),
               "K4_fires": (v.get("test2") or {}).get("K4_fires")}
    sat, npz_sha = load_saturation(res_dir, seeds)
    K_star = R4.get("K_star") if R4 else None
    settle = dict((R4 or {}).get("n3_settle_bouts") or {})
    grid = ((R4 or {}).get("grids") or {}).get("declared") or R1.get("grid_pcw")
    sens, a1 = read_sensitivity(V, primary["band"]), read_A1(V)
    a4 = read_A4(V, R4.get("d_m") if R4 else None, primary["band"])
    a6 = read_A6(V, primary["band"])
    n3 = read_N3(V, T4, seeds, grid, D, settle, primary)
    run4_counts = {}
    for a in RUN4_ARMS:
        recs = [(T4 or {}).get(a, {}).get(s) for s in seeds]
        ok = [r for r in recs if r is not None and "failed" not in r and isinstance(r.get("adult"), dict)]
        run4_counts[a] = {"n_failed_or_missing": len(recs) - len(ok),
                          "n_zero": int(sum(r["adult"].get("mean_selectivity_n_zero") or 0 for r in ok)),
                          "n_nonfinite": int(sum(r["adult"].get("mean_selectivity_n_nonfinite") or 0 for r in ok))}
    out = {"inputs": {"exp70_reading_sha256": sha256_file(P["reading"]),
                      "exp70_declared_tests_sha256": sha256_file(P["run1"]),
                      "exp70x_sha256": sha256_file(P["run4"]) if R4 is not None else None,
                      "ledger_sha256": ledger_sha, "ledger_sha256_frozen": frozen,
                      "exp70_raw_npz_sha256": npz_sha, "beacon_value": R1.get("beacon_value"),
                      "exp70x_beacon_value": R4.get("beacon_value") if R4 else None,
                      "git_head": R1.get("git_head"), "freeze_manifest_sha256": R1.get("freeze_manifest_sha256")},
           "primary": primary, "seeds": seeds,
           "run4": {"present": R4 is not None, "used": bool(run4_used),
                    "k7x_passed": R4.get("k7x_passed") if R4 else None,
                    "cross_run_identity": R4.get("cross_run_identity") if R4 else None, "K_star": K_star,
                    "n_failed": R4.get("n_failed") if R4 else None, "counts": run4_counts},
           "arms_not_available": sorted(a for u in ADDITION_ARMS.values() for a in u if a not in S),
           "A1": a1, "A2": read_A2(V, sat), "A3": read_A3(V), "A4": a4, "A6": a6, "sensitivity": sens,
           "robustness": robustness(sens, a4, a6, n3["key"], scenario, primary["band"]),
           "N1": read_N1(V, (L or {}).get("forecasts"), (L or {}).get("scored")), "N3": n3, "N4": read_N4(V),
           "N5": read_N5(V, primary["band"]), "s2a_sentence": s2a_sentence(a1)}
    out["N1"]["forecast_file"] = {"present": L is not None, "appendix_b_reproduced": (L or {}).get("appendix_b_reproduced"),
                                  "kappa_reproduced": (L or {}).get("kappa_reproduced"),
                                  "scored_names_known": all(q in LEDGER_QUANTITIES for q in (L or {}).get("scored") or [])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--code-test", metavar="DIR", help="read DIR instead of results/ and print section names only")
    a = ap.parse_args()
    res_dir = a.code_test or RESULTS
    out = clean(secondary(res_dir, declared=not a.code_test))
    path = os.path.join(res_dir, OUT_NAME)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1, allow_nan=False)
    if a.code_test:             # names only: a code test never shows a value
        print(f"code test: wrote {path}; sections {sorted(out)}")
        return
    q = lambda x: f"{x['point']} [{x['lo']}, {x['hi']}]" if x.get("point") is not None else "not available"
    print(f"wrote {path}; verdict copied from exp70_reading.json: {out['primary']['scenario']}, "
          f"band {out['primary']['band']}")
    print("A1 w*(45):", q(out["A1"]["w_star45"]), "| rises strictly:", out["A1"]["rises_strictly"])
    print("A2 F_DM:", q(out["A2"]["F_DM"]), "| dose key:", out["A2"]["dose_key"], "| D15:", q(out["A2"]["D15"]))
    print("robustness clause:", out["robustness"]["clause"])
    print("N1:", out["N1"]["results_sentence"])
    print("N3:", out["N3"]["key"], "| N4:", out["N4"]["key"], "| N5 band differs:", out["N5"]["band_differs"])
    print("S2a sentence:", out["s2a_sentence"])


if __name__ == "__main__":
    main()
