"""Experiment 70, additions run: A3, A4, A6, N3 and N4 of DECLARATION_exp70.md section 8.

Runs after the declared run (exp70, exp70d, exp70f), from the same clone, on the same 40 declared seeds. Nothing here
can change a core arm: each job builds its network from (arm name, seed) alone, through the core harness's build(), and
new behaviour enters only through a replacement schedule object, a dev_fn wrapper, a NetworkConfig override, the number
of bouts, the age grid or the clamp's bout count. A failed addition arm makes only that addition "not available".

Arms (32 per seed)
  A3  kcc2low                         KCC2 x 2^-0.219 at every age, inside the grounding (conductance, chloride, E_GABA,
                                      gate and gain all follow); no delay; age-locked brake
  A4  H_typ, H_clock, H_lag, H_dose   single-nucleus KCC2 timing (the sibling paper's pooled fit, data/
                                      chloride_switch_pooled_timing.json) with NKCC1 flat at the BrainSpan fit's 500-pcw
                                      value; delay d_m reproduces the primary 22.7454-week onset shift
  A6  V1a, V1b, V2, V3, V4 x {typ, clock45, lag45, dose45}
                                      V1a/V1b homeostat rates; V2 10 bouts per age at half gain and half pruning; V3 800 E,
                                      200 I cells, epsilon 0.06; V4 25 log-uniform ages
  N3  typ_clK05, clock45_clK05, typ_clK2, clock45_clK2   the clamp at floor(K*/2) and 2K* settling bouts
  N4  clock45_cap, lag45_cap, dose45_cap   E_GABA capped at -50.5 mV (changes only 20, 23.8 and 28.3 pcw)
Each arm keeps the core record (adult sharpness over the last three ages of its own grid, rates, E/I, trajectories,
weight-space selectivity, threshold clipping) and the raw arrays W_ff and devprobe_adult. No standard probes,
re-developments or single trials.

Modes
  --checks   K7x on seeds 1-2, bit for bit over the whole trajectory, against the core harness: kcc2low at factor 1,
             A4 through a pass-through grounding, each A6 variant at its default values (typ and clock45), H_lag and
             H_dose at delay 0 (against H_typ), a cap at -40 mV (against clock45), the clamp machinery at K* (against
             typ_cl and clock45_cl); schedule constants (d_m, n0, onset shift); arm-code uniqueness. PASS/FAIL only.
  --smoke    seed 2**32-1 on three-age grids, every arm once; prints PASS/FAIL and timings, never a value.
  --run --beacon HEX [--first N --out DIR] [--workers K] [--declared-json PATH]
             the declared additions run. Refuses unless the freeze manifest verifies and the beacon equals the one in
             results/exp70_declared_tests.json (or PATH, used by the five-seed re-run); runs K7x first; checks that typ, clock45, typ_cl and clock45_cl recomputed
             for the first two declared seeds equal the declared records.
  --smoke-out DIR [--first N] [--workers K]
             code test of the pipeline on code-test seeds (the core harness's fixed test value), three-age grids.
Outputs of --run: results/exp70x_additions.json and results/exp70x_raw/seed<N>.npz (docs/EXP70_OUTPUTS.md).
"""
from __future__ import annotations

import argparse, functools, hashlib, json, math, multiprocessing as mp, os, sys, time, traceback
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.optimize import brentq

import exp70_declared_tests as H
from _common import grounding
from gabaswitch.developmental import DevelopmentalSchedule, PHENOTYPES
from gabaswitch.network import NetworkConfig

# ----------------------------------------------------------------------------------------------------------------- #
# declared constants (DECLARATION_exp70.md section 8 and Appendix A)
# ----------------------------------------------------------------------------------------------------------------- #
KCC2_LOW_FACTOR = 2.0 ** -0.219                 # A3: Gandal et al. 2022, log2 fold change -0.219
HUMAN_TIMING_FILE = os.path.join(ROOT, "data", "chloride_switch_pooled_timing.json")
_T = json.load(open(HUMAN_TIMING_FILE))["SLC12A5"]
HUMAN_MID = float(_T["midpoint_pcw"])           # 28.523425808907668 pcw
HUMAN_SLOPE = float(_T["fit"]["k"]) * math.log10(2.0)   # k per log10 day -> 3.35686 per log2 pcw
N0_PCW = 500.0                                  # A4: NKCC1 held flat at the BrainSpan fit's value at 500 pcw
DECLARED_D_M, DECLARED_N0, DECLARED_SHIFT = 35.712, 0.15169, 22.7454   # checked (K7x), not used in computation
CAP_MV = -50.5                                  # N4
V4_GRID = np.round(np.geomspace(20.0, 500.0, 25), 1)
VARIANTS = {                                    # A6: one factor at a time
    "V1a": dict(cfg=dict(theta_rate=0.06, homeo_rate=0.01)),
    "V1b": dict(cfg=dict(theta_rate=0.24, homeo_rate=0.04)),
    "V2": dict(cfg=dict(prune_base_fraction=0.002), n_bouts=10, gain=0.5),
    "V3": dict(cfg=dict(N_E=800, N_I=200, epsilon=0.06)),
    "V4": dict(grid="V4"),
}
VARIANT_BASES = ("typ", "clock45", "lag45", "dose45")
N3_LABELS = {"K05": lambda K: K // 2, "K2": lambda K: 2 * K}
ARMS = (["kcc2low", "H_typ", "H_clock", "H_lag", "H_dose"]
        + [f"{v}_{b}" for v in VARIANTS for b in VARIANT_BASES]
        + [f"{b}_cl{k}" for k in N3_LABELS for b in ("typ", "clock45")]
        + [f"{b}_cap" for b in ("clock45", "lag45", "dose45")])
RES_JSON = os.path.join(ROOT, "results", "exp70x_additions.json")
RAW_DIR = os.path.join(ROOT, "results", "exp70x_raw")
N_WORKERS = 10


# ----------------------------------------------------------------------------------------------------------------- #
# groundings (duck-typed like gabaswitch.brainspan.BrainSpanGrounding: kcc2, nkcc1, chloride_maturation, provenance)
# ----------------------------------------------------------------------------------------------------------------- #
class _Passthrough:
    """Delegates everything to a base grounding (K7x: must reproduce the base bit for bit)."""
    def __init__(self, base):
        self.base = base
        for a in ("provenance", "switch_pcw", "kcc2_midpoint_pcw", "kcc2_slope", "nkcc1_midpoint_pcw", "nkcc1_slope"):
            setattr(self, a, getattr(base, a))

    def kcc2(self, pcw, delay_weeks: float = 0.0):
        return self.base.kcc2(pcw, delay_weeks=delay_weeks)

    def nkcc1(self, pcw):
        return self.base.nkcc1(pcw)

    def chloride_maturation(self, pcw, delay_weeks: float = 0.0):
        return self.base.chloride_maturation(pcw, delay_weeks=delay_weeks)


class LowKCC2Grounding(_Passthrough):
    """A3: KCC2 x factor at every age; NKCC1 unchanged; chloride maturation recomputed as KCC2/(KCC2 + NKCC1)."""
    def __init__(self, base, factor: float):
        super().__init__(base)
        self.factor = float(factor)

    def kcc2(self, pcw, delay_weeks: float = 0.0):
        return self.factor * self.base.kcc2(pcw, delay_weeks=delay_weeks)

    def chloride_maturation(self, pcw, delay_weeks: float = 0.0):
        k = self.kcc2(pcw, delay_weeks=delay_weeks)
        n = self.nkcc1(pcw)
        return k / (k + n + 1e-9)


class HumanAnchoredGrounding:
    """A4: KCC2 logistic in log2(pcw) with the sibling paper's pooled midpoint and slope; NKCC1 flat at n0."""
    provenance = "human-anchored"

    def __init__(self, mid: float, slope: float, n0: float):
        self.kcc2_midpoint_pcw, self.kcc2_slope, self.n0 = float(mid), float(slope), float(n0)
        self.switch_pcw = self.kcc2_midpoint_pcw

    def kcc2(self, pcw, delay_weeks: float = 0.0):
        pcw = np.asarray(pcw, dtype=float)
        mid = np.log2(max(self.kcc2_midpoint_pcw + delay_weeks, 1e-3))
        z = np.clip(self.kcc2_slope * (np.log2(np.maximum(pcw, 1e-3)) - mid), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))

    def nkcc1(self, pcw):
        return np.full_like(np.asarray(pcw, dtype=float), self.n0)

    def chloride_maturation(self, pcw, delay_weeks: float = 0.0):
        k = self.kcc2(pcw, delay_weeks=delay_weeks)
        return k / (k + self.n0 + 1e-9)


def schedule_with(g, d: float) -> DevelopmentalSchedule:
    params = {k: v for k, v in PHENOTYPES["typical"].items() if k not in ("kcc2_delay_weeks", "label")}
    return DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=float(d), **params)


@functools.lru_cache(maxsize=None)
def human_grounding() -> HumanAnchoredGrounding:
    return HumanAnchoredGrounding(HUMAN_MID, HUMAN_SLOPE, float(grounding().nkcc1(N0_PCW)))


def schedule_H(d: float) -> DevelopmentalSchedule:
    return schedule_with(human_grounding(), d)


@functools.lru_cache(maxsize=None)
def primary_shift() -> float:
    return H.onset(H.schedule(45.0)) - H.onset(H.schedule(0.0))


@functools.lru_cache(maxsize=None)
def d_m() -> float:
    """A4 delay that reproduces the primary onset shift under the human-anchored schedule."""
    t0 = H.onset(schedule_H(0.0))
    return float(brentq(lambda d: H.onset(schedule_H(d)) - t0 - primary_shift(), 1.0, 200.0, xtol=1e-10))


# ----------------------------------------------------------------------------------------------------------------- #
# dev_fn constructions (mirror the core closure_fn and swap_fn for a schedule pair)
# ----------------------------------------------------------------------------------------------------------------- #
def lag_fn_pair(T: DevelopmentalSchedule, D: DevelopmentalSchedule):
    """Gate of D x the brake of D shifted by onset(D) - onset(T), as closure_fn(d, 0) does for BrainSpan."""
    shift = H.onset(D) - H.onset(T)
    w_age = 0.0
    def f(pcw):
        B = w_age * D.brake(pcw) + (1.0 - w_age) * D.brake(pcw - shift)
        return replace(D.state_at(pcw), plasticity_gain=float(D.eta_peak * D.open_gate(pcw) * B))
    return f


def dose_fn_pair(T: DevelopmentalSchedule, D: DevelopmentalSchedule,
                 fields=("E_gaba", "gaba_syn_scale", "inhib_maturation", "chloride_maturation")):
    """Gain of T with the chloride fields of D, as swap_fn(d, "T", "D") does for BrainSpan."""
    def f(pcw):
        base = T.state_at(pcw)
        src = D.state_at(pcw)
        st = replace(base, **{k: getattr(src, k) for k in fields})
        return replace(st, plasticity_gain=T.state_at(pcw).plasticity_gain)
    return f


def gain_scaled(f, sched, factor: float):
    def g(pcw):
        st = f(pcw) if f is not None else sched.state_at(pcw)
        return replace(st, plasticity_gain=float(factor * st.plasticity_gain))
    return g


def capped(f, sched, cap_mv: float):
    def g(pcw):
        st = f(pcw) if f is not None else sched.state_at(pcw)
        return replace(st, E_gaba=float(min(st.E_gaba, cap_mv)))
    return g


# ----------------------------------------------------------------------------------------------------------------- #
# arm construction
# ----------------------------------------------------------------------------------------------------------------- #
def _cfg_net(base: str, seed: int, cfg_over: dict):
    """The core build() with a NetworkConfig override (A6); no clamp, no re-development."""
    d, f, clamp, rd_tag = H.arm_spec(base)
    assert not clamp and not rd_tag
    params = dict(PHENOTYPES["typical"]); params.update(kcc2_delay_weeks=float(d), label=base)
    net = H.Exp70Network(config=NetworkConfig(**cfg_over), schedule=DevelopmentalSchedule(grounding=grounding(), **params),
                         seed=seed)
    net.extra = {"theta_at_clip": [], "w_sel": [], "dev_probe_resp": []}
    return net, f


def default_variant(v: str) -> dict:
    """The variant machinery at its default values (K7x): every changed setting set back to the core value."""
    c = NetworkConfig()
    spec = VARIANTS[v]
    out = {"cfg": {k: getattr(c, k) for k in spec.get("cfg", {})}}
    if "n_bouts" in spec:
        out["n_bouts"] = H.DECLARED["n_bouts"]
    if "gain" in spec:
        out["gain"] = 1.0
    if "grid" in spec:
        out["grid"] = "declared"
    return out


def build_x(name: str, seed: int, smoke: bool = False):
    """(net, dev_fn, grid, n_bouts) for an additions arm, or for a K7x null arm (names starting 'null:')."""
    grid, n_bouts = H.GRID, H.DECLARED["n_bouts"]
    K = H.DECLARED["clamp_settle_bouts"]
    if name in ("kcc2low", "null:kcc2low@1"):
        net, _ = H.build("typ", seed)
        net.schedule = schedule_with(LowKCC2Grounding(grounding(), 1.0 if name.startswith("null") else KCC2_LOW_FACTOR), 0.0)
        f = None
    elif name == "null:A4passthrough_typ":
        net, _ = H.build("typ", seed)
        net.schedule = schedule_with(_Passthrough(grounding()), 0.0)
        f = None
    elif name.startswith("H_") or name.startswith("null:H_"):
        rule = name.split("H_", 1)[1].split("@")[0]
        dd = 0.0 if name.endswith("@0") else d_m()
        T, D = schedule_H(0.0), schedule_H(dd)
        net, _ = H.build("typ", seed)
        net.schedule = T if rule == "typ" else D
        f = {"typ": None, "clock": None, "lag": lag_fn_pair(T, D), "dose": dose_fn_pair(T, D)}[rule]
    elif name.split("_")[0] in VARIANTS or name.startswith("null:V"):
        v, base = name.replace("null:", "").split("_", 1)
        spec = default_variant(v) if name.startswith("null:") else VARIANTS[v]
        net, f = _cfg_net(base, seed, spec.get("cfg", {}))
        if "gain" in spec:
            f = gain_scaled(f, net.schedule, spec["gain"])
        n_bouts = spec.get("n_bouts", n_bouts)
        if spec.get("grid") == "V4":
            grid = V4_GRID
    elif "_clK" in name or name.startswith("null:clK_"):
        if name.startswith("null:"):
            base, kk = name.split("_", 1)[1], K
        else:
            base, lab = name.split("_clK")
            kk = N3_LABELS["K" + lab](K)
        net, f = H.build(base + "_cl", seed)
        net.clamp_K = int(kk)
    elif name.endswith("_cap") or name.startswith("null:cap40_"):
        base = name.split("_", 1)[1] if name.startswith("null:") else name[:-4]
        net, f = H.build(base, seed)
        f = capped(f, net.schedule, -40.0 if name.startswith("null:") else CAP_MV)
    else:
        raise KeyError(name)
    if smoke:
        grid = np.array([grid[0], grid[6], grid[-1]])
    return net, f, np.asarray(grid, dtype=float), int(n_bouts)


# ----------------------------------------------------------------------------------------------------------------- #
# jobs (records in the core format)
# ----------------------------------------------------------------------------------------------------------------- #
def _fingerprint():
    g = grounding()
    return (g.kcc2_midpoint_pcw, g.kcc2_slope, g.nkcc1_midpoint_pcw, g.nkcc1_slope, g.provenance,
            H.GRID.tobytes(), json.dumps(H.DECLARED, sort_keys=True, default=str))


FINGERPRINT = _fingerprint()


def _jobx(name, seed, smoke, readouts):
    net, f, grid, n_bouts = build_x(name, seed, smoke)
    h = net.develop(grid, n_bouts=n_bouts, probe=True, dev_fn=f)
    n_ad = H.DECLARED["n_adult"]
    adult = {}
    for m in ("mean_selectivity", "ei_ratio", "rateE"):
        tail = np.asarray(h[m], float)[-n_ad:]
        adult[m] = H._finite(np.mean(tail))
        adult[m + "_n_nonfinite"] = int(np.sum(~np.isfinite(tail)))
        adult[m + "_n_zero"] = int(np.sum(tail == 0.0))
    rec = {"arm": name, "seed": seed, "adult": adult,
           "traj": {m: [H._finite(x) for x in h[m]] for m in ("pcw", "mean_selectivity", "rateE", "rateI", "ei_ratio",
                                                              "plasticity_gain", "E_gaba", "chloride_maturation")},
           "w_sel_traj": [H._finite(x) for x in net.extra["w_sel"]], "theta_at_clip_traj": net.extra["theta_at_clip"],
           "n_cells_E": int(net.cfg.N_E), "n_bouts": n_bouts}
    raw = {}
    if readouts:
        raw = {"W_ff": net.state["W_ff"].astype(np.float32), "devprobe_adult": np.stack(net.extra["dev_probe_resp"][-n_ad:])}
    if _fingerprint() != FINGERPRINT:
        raise RuntimeError("a shared constant (BrainSpan fit, GRID or DECLARED) changed during the job")
    return rec, raw


def jobx(args):
    name, seed, smoke, readouts = args
    t0 = time.time()
    try:
        if name.startswith("core:"):    # a core reference arm, through the core harness's own job
            rec, raw = H._job(name[5:], seed, H.GRID, readouts)
        else:
            rec, raw = _jobx(name, seed, smoke, readouts)
    except Exception:
        rec, raw = {"arm": name, "seed": seed, "failed": traceback.format_exc()}, {}
    rec["wall_s"] = time.time() - t0
    return rec, raw


def run_jobs(jobs):
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        return pool.map(jobx, jobs, chunksize=1)


def _same(a, b) -> bool:
    """Bit-identity of two records apart from name and wall time (after a JSON round trip, as archived)."""
    strip = lambda r: json.loads(json.dumps({k: v for k, v in r.items() if k not in ("arm", "wall_s", "n_cells_E",
                                                                                      "n_bouts")}))
    return "failed" not in a and "failed" not in b and strip(a) == strip(b)


# ----------------------------------------------------------------------------------------------------------------- #
# checks (K7x)
# ----------------------------------------------------------------------------------------------------------------- #
def checks() -> bool:
    ok = True
    # schedule constants
    n0 = float(grounding().nkcc1(N0_PCW)); sh = primary_shift(); dm = d_m()
    onset_H0 = H.onset(schedule_H(0.0))
    c1 = abs(dm - DECLARED_D_M) < 1e-3 and abs(n0 - DECLARED_N0) < 1e-5 and abs(sh - DECLARED_SHIFT) < 1e-3
    c1 &= abs(H.onset(schedule_H(dm)) - onset_H0 - sh) < 1e-6 and abs(onset_H0 - 18.17) < 0.01
    T0 = schedule_H(0.0)
    lag0, dose0 = lag_fn_pair(T0, schedule_H(0.0)), dose_fn_pair(T0, schedule_H(0.0))
    c1 &= all(lag0(a) == T0.state_at(a) == dose0(a) for a in H.GRID)
    print(f"(x1) A4 constants (d_m, n0, onset shift, typical onset) and delay-0 states: {'PASS' if c1 else 'FAIL'}")
    ok &= c1
    codes = [H.arm_code(a) for a in list(H.arms_per_seed()) + ARMS]
    c2 = len(set(codes)) == len(codes)
    print(f"(x2) arm codes unique across core and additions arms: {'PASS' if c2 else 'FAIL'}")
    ok &= c2
    pairs = [("null:kcc2low@1", "core:typ"), ("null:A4passthrough_typ", "core:typ"),
             ("null:H_lag@0", "H_typ"), ("null:H_dose@0", "H_typ"),
             ("null:cap40_clock45", "core:clock45"),
             ("null:clK_typ", "core:typ_cl"), ("null:clK_clock45", "core:clock45_cl")]
    pairs += [(f"null:{v}_{b}", f"core:{b}") for v in VARIANTS for b in ("typ", "clock45")]
    names = sorted({x for p in pairs for x in p})
    res = run_jobs([(n, s, False, False) for s in (1, 2) for n in names])
    R = {}
    for (n, s), (r, _) in zip([(n, s) for s in (1, 2) for n in names], res):
        R[(n, s)] = r
    fails = [(a, b, s) for a, b in pairs for s in (1, 2) if not _same(R[(a, s)], R[(b, s)])]
    c3 = not fails
    print(f"(x3) {len(pairs)} null identities x seeds 1-2, bit for bit over the whole trajectory: "
          f"{'PASS' if c3 else 'FAIL ' + str(fails[:4])}")
    for (n, s), r in R.items():
        if "failed" in r:
            print(f"   job failed: {n} seed {s}\n{r['failed'][-600:]}")
    return bool(ok and c3)


def smoke() -> bool:
    t0 = time.time()
    res = run_jobs([(n, 2 ** 32 - 1, True, True) for n in ARMS])
    failed = [r for r, _ in res if "failed" in r]
    ok = not failed
    for r, raw in res:
        if "failed" in r:
            continue
        nE = r["n_cells_E"]
        ok &= raw["W_ff"].shape[0] == nE and raw["devprobe_adult"].shape == (H.DECLARED["n_adult"], nE, 16)
    walls = [r["wall_s"] for r, _ in res]
    print(f"smoke: {len(res)} additions arms on seed 2**32-1 in {time.time() - t0:.0f} s; failed: "
          f"{[r['arm'] for r in failed] or 'none'}; {'PASS' if ok else 'FAIL'}; per-arm wall "
          f"{min(walls):.1f}-{max(walls):.1f} s. No values printed.")
    if failed:
        print(failed[0]["failed"][-1500:])
    return bool(ok)


def run(beacon=None, smoke_out=None, first=None, out=None, declared_json=None):
    global RES_JSON, RAW_DIR
    if smoke_out:
        man_hash, head, k7x = "code-test", "code-test", None
        RES_JSON, RAW_DIR = os.path.join(smoke_out, "exp70x_additions.json"), os.path.join(smoke_out, "exp70x_raw")
        beacon, seeds, smoke, cross = H.SMOKE_BEACON, H.seeds_from_beacon(H.SMOKE_BEACON, first or 3), True, None
    else:
        man_hash, head = H.verify_manifest()
        if not beacon:
            sys.exit("REFUSED: the additions run needs --beacon")
        dj = declared_json or os.path.join(ROOT, "results", "exp70_declared_tests.json")
        main = json.load(open(dj)) if os.path.exists(dj) else None
        if main is None or main["beacon_value"] != beacon:
            sys.exit("REFUSED: run the declared run first; the beacon must equal the one stamped in its results")
        seeds, smoke = H.seeds_from_beacon(beacon, H.DECLARED["n_seeds"]), False
        if first:
            seeds = seeds[:first]
            RES_JSON, RAW_DIR = os.path.join(out, "exp70x_additions.json"), os.path.join(out, "exp70x_raw")
        print("[exp70x] checks (K7x) first")
        k7x = checks()
        if not k7x:
            sys.exit("STOPPED (K7x): an additions check failed; no additions arm was run")
        ref = [(f"core:{a}", s, False, False) for s in seeds[:2] for a in ("typ", "clock45", "typ_cl", "clock45_cl")]
        got = {(r["arm"], r["seed"]): r for r, _ in run_jobs(ref)}
        decl = {(r["arm"], r["seed"]): r for r in main["records"]}
        cross = all(_same(got[(a, s)], decl[(a, s)]) for a, s in got)
        print(f"[exp70x] cross-run identity (typ, clock45, typ_cl, clock45_cl; first two declared seeds): "
              f"{'PASS' if cross else 'FAIL'}")
        if not cross:
            sys.exit("STOPPED: the core arms recomputed here differ from the declared records")
    os.makedirs(RAW_DIR, exist_ok=True)
    jobs = [(n, s, smoke, True) for s in seeds for n in ARMS]
    t0 = time.time()
    res = run_jobs(jobs)
    content = {}
    for s in seeds:
        items = {f"{r['arm']}__{k}": v for r, raw in res if r["seed"] == s for k, v in raw.items()}
        np.savez_compressed(os.path.join(RAW_DIR, f"seed{s}.npz"), **items)
        content[str(s)] = H.content_sha256(items)
    recs = [r for r, _ in res]
    failed = [[r["arm"], r["seed"]] for r in recs if "failed" in r]
    table = {a: {"family": ("A3" if a == "kcc2low" else "A4" if a.startswith("H_") else "N3" if "_clK" in a
                            else "N4" if a.endswith("_cap") else "A6")} for a in ARMS}
    json.dump({"experiment": "exp70x_additions", "arms": ARMS, "arm_table": table, "seeds": seeds,
               "beacon_value": beacon, "freeze_manifest_sha256": man_hash, "git_head": head, "k7x_passed": k7x,
               "cross_run_identity": cross, "d_m": d_m(), "primary_onset_shift": primary_shift(),
               "human_anchor": {"midpoint_pcw": HUMAN_MID, "slope_per_log2": HUMAN_SLOPE,
                                "n0": float(grounding().nkcc1(N0_PCW))},
               "K_star": H.DECLARED["clamp_settle_bouts"],
               "n3_settle_bouts": {k: fn(H.DECLARED["clamp_settle_bouts"]) for k, fn in N3_LABELS.items()},
               "grids": {"declared": [float(x) for x in H.GRID], "V4": [float(x) for x in V4_GRID]},
               "first_n": first, "n_workers": N_WORKERS, "raw_content_sha256": content, "n_failed": len(failed),
               "failed": failed, "wall_s": time.time() - t0, "records": recs},
              open(RES_JSON, "w"), indent=1, allow_nan=False)
    print(f"[exp70x] {len(jobs)} developments ({len(failed)} failed) in {time.time() - t0:.0f} s; wrote {RES_JSON}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--checks", action="store_true"); g.add_argument("--smoke", action="store_true")
    g.add_argument("--run", action="store_true"); g.add_argument("--smoke-out", metavar="DIR")
    ap.add_argument("--beacon", metavar="HEX")
    ap.add_argument("--first", type=int, metavar="N")
    ap.add_argument("--out", metavar="DIR")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--declared-json", metavar="PATH", help="declared-run results (default results/exp70_declared_tests.json)")
    a = ap.parse_args()
    if a.first is not None and (a.first < 1 or not (a.smoke_out or (a.run and a.out))):
        ap.error("--first N needs N >= 1 and either --smoke-out DIR or --run with --out DIR")
    if a.out and not (a.run and a.first):
        ap.error("--out is only for --run --first N")
    N_WORKERS = a.workers
    assert not any(k.startswith("GABASWITCH_") for k in os.environ), "GABASWITCH_* environment variables must be unset"
    assert grounding().provenance == "brainspan-genes", grounding().provenance
    if a.checks:
        sys.exit(0 if checks() else 1)
    if a.smoke:
        sys.exit(0 if smoke() else 1)
    run(beacon=a.beacon, smoke_out=a.smoke_out, first=a.first, out=a.out, declared_json=a.declared_json)
