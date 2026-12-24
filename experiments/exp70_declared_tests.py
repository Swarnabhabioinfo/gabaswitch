"""Experiment 70 -- the three tests declared in DECLARATION_exp70.md, simulation part.

Test 1  closure rule. The age-locked brake (clock) against closure at a fixed lag after window onset (lag) and their
        equal mixture (mix), at KCC2 delays 20, 45 and 60 weeks; a matched-dose arm (typical plasticity gain with the
        delayed chloride substrate); two other definitions of the lag at 45 weeks (log-ratio lag; onset at the KCC2
        midpoint); clamped versions of the 45-week arms.
Test 2  prenatal rate clamp crossed with a gate/chloride split at the 45-week delay.
Test 3  identity ceilings (re-probe; re-development of the typical and of the 45-week delayed network) and single-trial
        stimulus decoding at 500 pcw. The controllers are re-scored by experiments/exp70d_controller_rescoring.py and
        the Bono-Clopath ceiling by analysis/exp70f_foreign_ceilings.py.

Every choice that can move an outcome is a constant in the DECLARED block and is quoted in the declaration. This
script only simulates and saves raw read-outs; every decision quantity is computed by analysis/exp70_reading.py.

Modes
  --checks   reproduction and implementation checks (K7), PASS/FAIL only; they can only reproduce archived values:
             (a) seeds 1-10, typical and clock 20/45/60: adult values bit-identical to results/exp45_multiseed_bank.json;
             (b) seeds 1-2: lag, mix, dose, log-ratio-lag and KCC2-midpoint-lag arms at delay 0 bit-identical to
                 typical over the whole trajectory;
             (c) a settling bout at gain 0 leaves the feedforward weights unchanged;
             (d) schedules: every rule at delay 0 equals typical at every grid age; the KCC2-midpoint shift equals the
                 delay; the dose-matched clock arm has the typical summed gain; the seed rule is deterministic.
  --smoke    seed 2**32 - 1 (the largest possible declared seed) on a three-age grid: every arm, additions included,
             and every read-out runs once; prints PASS/FAIL and timings, no values.
  --run --beacon HEX
             the declared run on the 40 seeds derived from the beacon value. Refuses unless FREEZE_MANIFEST_exp70.json
             verifies, git is clean and the packages match; runs the checks first and stops if any fails (K7).
  --smoke-out DIR
             code test of the whole pipeline: three seeds from a fixed test value, three-age grid, additions included,
             output to DIR only.
  --first N  with --run: only the first N declared seeds, written to --out DIR (the independent re-run of the first
             five seeds, declaration section 10, item 10; tools/rerun_five_seeds.py calls it). With --smoke-out: N
             code-test seeds instead of three. All checks still run first; no declared quantity changes.
  --workers K
             worker processes (default 10). Every development has its own generators, so outputs do not depend on K.
Outputs of --run: results/exp70_declared_tests.json and results/exp70_raw/seed<N>.npz (with --first: in --out DIR).
"""
from __future__ import annotations

import argparse, copy, hashlib, json, multiprocessing as mp, os, subprocess, sys, time, traceback
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.optimize import brentq

from _common import GRID, N_BOUTS, grounding
from gabaswitch.developmental import DevelopmentalSchedule, PHENOTYPES
from gabaswitch.network import DevelopmentalNetwork, NetworkConfig
from gabaswitch.neuron import run_bout
from gabaswitch.plasticity import threshold_homeostasis

# ----------------------------------------------------------------------------------------------------------------- #
# DECLARED: every constant below is quoted in DECLARATION_exp70.md. Changing one after the freeze is a deviation.
# ----------------------------------------------------------------------------------------------------------------- #
DECLARED = dict(
    n_seeds=40,                         # confirmatory seeds, all derived from the public beacon value
    seed_rule=("s_i = int(sha256((P + ':' + str(i)).encode('ascii')).hexdigest()[:8], 16) for i = 1, 2, ..., where P "
               "is the beacon output value in lower-case hexadecimal; a value already taken or in 1-10 is skipped; "
               "the first 40 values are kept"),
    reproduction_seeds=list(range(1, 11)),   # only for the reproduction checks (K7); never in a decision quantity
    delays=[20, 45, 60],                # KCC2 delays (weeks); 45 is primary
    primary_delay=45,
    n_bouts=N_BOUTS,                    # 5 bouts of 1 s per age, as exp45
    n_adult=3,                          # adult value = mean of the last three grid ages (319.1, 399.5, 500 pcw)
    onset_gate_level=0.5,               # window onset = age at which the opening gate reaches one half
    onset_bracket_pcw=[5.0, 300.0],
    lag_metric="linear shift of the whole brake curve by onset(delayed) - onset(typical), in weeks",
    sensitivity_lag_metrics={           # secondary arms at the primary delay
        "lagLR": "log-ratio lag: brake evaluated at age x onset(typical) / onset(delayed)",
        "lagKM": "linear shift by KCC2 midpoint(delayed) - KCC2 midpoint(typical); midpoint = age at which KCC2 = 0.5"},
    mixture_weight_age=0.5,             # mix = 0.5 x clock brake + 0.5 x lag brake
    clamp_below_pcw=46.0,               # clamp at the seven grid ages below 46 pcw
    clamp_settle_bouts=10,              # gain-0 settling bouts before the plastic bouts of each clamped age
    clamp_rng_tag=2,                    # settling stimuli and bout seeds come from default_rng([seed, 2])
    clamp_targets_hz=[8.0, 15.0],       # the published homeostat's E and I targets (NetworkConfig); asserted at start
    clamp_check_arms=["clock45_cl", "lag45_cl", "mix45_cl", "dose45_cl"],   # clamped arms with delayed chloride
    readout_pcw=500.0,
    readout_repeats=9,                  # 16 stimuli x 9 repeats x 50 ms per standard probe
    n_standard_probes=2,                # two independent standard probes per adult network (re-probe ceiling)
    redevelop_rng_tag={"typ": 1000, "clock45": 2000},   # re-development k of arm a: default_rng([seed, tag[a] + k])
    n_redevelop=2,
    decode_trials_per_stim=60,          # 16 x 60 = 960 single 50-ms trials, shuffled, presented without gaps
    decode_long_trials_per_stim=30,     # secondary: 16 x 30 trials of 200 ms
    decode_arms=["typ", "clock45", "lag45", "mix45", "dose45", "typ_rd1", "typ_rd2"],
    long_decode_arms=["typ", "clock45"],
    additions_enabled=["A1", "A2"],     # decided before the freeze (declaration section 8); A3-A6, N3, N4 run in exp70x
    addition_arms={"A1": ["mixw25d20", "mixw75d20", "mixw25d45", "mixw75d45"],   # closure share w = age-locked weight
                   "A2": ["clock15", "lag15", "mix15", "clockDM45"]},             # 15-week delay; dose-matched clock
)
SMOKE_BEACON = hashlib.sha256(b"exp70 code test, not a beacon value").hexdigest()
RES_JSON = os.path.join(ROOT, "results", "exp70_declared_tests.json")
RAW_DIR = os.path.join(ROOT, "results", "exp70_raw")
MANIFEST = os.path.join(ROOT, "FREEZE_MANIFEST_exp70.json")
RULES = ("clockDM", "lagLR", "lagKM", "mixw25", "mixw75", "clock", "lag", "mix", "dose")   # longest prefixes first


def arms_per_seed(declared=None) -> list:
    D = declared or DECLARED
    a = ["typ"] + [f"{r}{d}" for d in D["delays"] for r in ("clock", "lag", "mix", "dose")]
    a += [f"{m}{D['primary_delay']}" for m in D["sensitivity_lag_metrics"]]
    a += ["splitDT45", "egaba45", "gcond45", "typ_cl", "clock45_cl", "lag45_cl", "mix45_cl", "dose45_cl", "splitDT45_cl"]
    a += [f"{b}_rd{k}" for b in D["redevelop_rng_tag"] for k in range(1, D["n_redevelop"] + 1)]
    for add in D["additions_enabled"]:
        a += D["addition_arms"][add]
    return a


def seeds_from_beacon(P: str, n: int) -> list:
    """The declared seed rule (DECLARED['seed_rule'])."""
    P = P.strip().lower()
    if len(P) < 64 or any(c not in "0123456789abcdef" for c in P):
        raise ValueError("the beacon value must be at least 64 hexadecimal digits")
    out, i = [], 0
    while len(out) < n:
        i += 1
        s = int(hashlib.sha256((P + ":" + str(i)).encode("ascii")).hexdigest()[:8], 16)
        if s not in out and s not in DECLARED["reproduction_seeds"]:
            out.append(s)
    return out


def arm_code(name: str) -> int:
    """A stable integer per arm name for its read-out random streams (no dependence on dict order)."""
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)


# ----------------------------------------------------------------------------------------------------------------- #
# schedules and dev_fn constructions (Test 1 and Test 2)
# ----------------------------------------------------------------------------------------------------------------- #
def schedule(d: float) -> DevelopmentalSchedule:
    return DevelopmentalSchedule(grounding=grounding(), kcc2_delay_weeks=float(d), **{
        k: v for k, v in PHENOTYPES["typical"].items() if k not in ("kcc2_delay_weeks", "label")})


def onset(s: DevelopmentalSchedule) -> float:
    lo, hi = DECLARED["onset_bracket_pcw"]; g = DECLARED["onset_gate_level"]
    f = lambda t: float(s.open_gate(t)) - g
    assert f(lo) < 0 < f(hi), "onset not bracketed"
    return float(brentq(f, lo, hi, xtol=1e-9))


def kcc2_midpoint(s: DevelopmentalSchedule) -> float:
    f = lambda t: float(s.grounding.kcc2(t, delay_weeks=s.kcc2_delay_weeks)) - 0.5
    assert f(1.0) < 0 < f(1000.0), "KCC2 midpoint not bracketed"
    return float(brentq(f, 1.0, 1000.0, xtol=1e-9))


def closure_fn(d: float, w_age: float, metric: str = "linear"):
    """Plasticity = eta_peak x gate(delayed chloride) x [w_age x brake(age) + (1 - w_age) x lagged brake(age)]."""
    T, D = schedule(0.0), schedule(d)
    if metric == "linear":
        shift = onset(D) - onset(T)
        lagged = lambda pcw: D.brake(pcw - shift)
    elif metric == "logratio":
        ratio = onset(T) / onset(D)
        lagged = lambda pcw: D.brake(pcw * ratio)
    elif metric == "kcc2mid":
        shift = kcc2_midpoint(D) - kcc2_midpoint(T)
        lagged = lambda pcw: D.brake(pcw - shift)
    else:
        raise ValueError(metric)

    def f(pcw):
        B = w_age * D.brake(pcw) + (1.0 - w_age) * lagged(pcw)
        return replace(D.state_at(pcw), plasticity_gain=float(D.eta_peak * D.open_gate(pcw) * B))
    return f


def swap_fn(d: float, gain_from: str, chloride_from: str, fields=("E_gaba", "gaba_syn_scale",
                                                                   "inhib_maturation", "chloride_maturation")):
    """State from one schedule with selected fields taken from the other ('T' typical, 'D' delayed)."""
    S = {"T": schedule(0.0), "D": schedule(d)}
    def f(pcw):
        base = S["T"].state_at(pcw)
        src = S[chloride_from].state_at(pcw)
        st = replace(base, **{k: getattr(src, k) for k in fields})
        return replace(st, plasticity_gain=S[gain_from].state_at(pcw).plasticity_gain)
    return f


def dose_matched_clock_fn(d: float):
    """Addition A2: clock closure with the delayed gain scaled so that its sum over the grid equals the typical sum."""
    T, D = schedule(0.0), schedule(d)
    kappa = float(np.sum([T.plasticity_gain(a) for a in GRID]) / np.sum([D.plasticity_gain(a) for a in GRID]))
    def f(pcw):
        st = D.state_at(pcw)
        return replace(st, plasticity_gain=float(st.plasticity_gain * kappa))
    return f


def arm_spec(name: str):
    """(construction delay, dev_fn or None, clamp?, re-development generator tag or 0) for an arm name."""
    clamp = name.endswith("_cl")
    base = name[:-3] if clamp else name
    rd_tag = 0
    if "_rd" in base:
        base, k = base.split("_rd")
        rd_tag = DECLARED["redevelop_rng_tag"][base] + int(k)
    if base == "typ":
        return 0.0, None, clamp, rd_tag
    if base == "splitDT45":
        return 0.0, swap_fn(45.0, "D", "T", fields=()), clamp, rd_tag            # delayed gain, typical chloride
    if base == "egaba45":
        return 0.0, swap_fn(45.0, "T", "D", fields=("E_gaba",)), clamp, rd_tag
    if base == "gcond45":
        return 0.0, swap_fn(45.0, "T", "D", fields=("gaba_syn_scale",)), clamp, rd_tag
    for r in RULES:
        rest = base[len(r):].lstrip("d") if base.startswith(r) else ""
        if not rest.isdigit():
            continue
        d = float(rest)
        make = {"clock": lambda: None,
                "lag": lambda: closure_fn(d, 0.0),
                "mix": lambda: closure_fn(d, DECLARED["mixture_weight_age"]),
                "dose": lambda: swap_fn(d, "T", "D"),                              # typical gain, delayed chloride
                "lagLR": lambda: closure_fn(d, 0.0, "logratio"),
                "lagKM": lambda: closure_fn(d, 0.0, "kcc2mid"),
                "mixw25": lambda: closure_fn(d, 0.25),
                "mixw75": lambda: closure_fn(d, 0.75),
                "clockDM": lambda: dose_matched_clock_fn(d)}[r]
        return d, make(), clamp, rd_tag
    raise KeyError(name)


# ----------------------------------------------------------------------------------------------------------------- #
# the network subclass: optional prenatal clamp; records weight-space selectivity and threshold clipping per age
# ----------------------------------------------------------------------------------------------------------------- #
class Exp70Network(DevelopmentalNetwork):
    clamp_K = 0
    clamp_rng = None
    _in_develop = False

    def develop(self, *args, **kwargs):
        self._in_develop = True          # the developmental probes' response matrices are kept (no extra random draws)
        try:
            return super().develop(*args, **kwargs)
        finally:
            self._in_develop = False

    def probe_map(self, *args, **kwargs):
        out = super().probe_map(*args, **kwargs)
        if self._in_develop:
            self.extra["dev_probe_resp"].append(np.asarray(out["resp"]).copy())
        return out

    def run_epoch(self, pcw, n_bouts=3, learn=True, dev_override=None):
        c = self.cfg
        if learn and self.clamp_K > 0 and pcw < DECLARED["clamp_below_pcw"]:
            dev0 = replace(dev_override or self.schedule.state_at(pcw), plasticity_gain=0.0)
            stdp = self._stdp_dict()
            for _ in range(self.clamp_K):
                stim = self.env.bout(pcw, c.dt, self.clamp_rng)
                res = run_bout(self.state, stim, dev0, self.bio, stdp, c.dt,
                               seed=int(self.clamp_rng.integers(2 ** 31 - 1)))
                threshold_homeostasis(self.state, res["spike_counts"], res["dur_s"], target_E=c.target_rate,
                                      target_I=c.target_rate_I, rate=c.theta_rate)
        out = super().run_epoch(pcw, n_bouts=n_bouts, learn=learn, dev_override=dev_override)
        if learn:
            th = self.state["theta"]
            self.extra["theta_at_clip"].append(float(np.mean((th <= -8.0 + 1e-9) | (th >= 30.0 - 1e-9))))
            self.extra["w_sel"].append(w_selectivity(self.state["W_ff"], self.state["ff_mask"], self.env.input_features))
        return out


def w_selectivity(W, mask, input_features) -> float:
    """Mean circular resultant length of each cell's feedforward weight profile (as exp50 weight_space_readouts)."""
    ang = 2.0 * np.deg2rad(input_features)
    tot = W.sum(1); nz = tot > 1e-9
    if not nz.any():
        return float("nan")
    return float(np.mean(np.abs(W[nz] @ np.exp(1j * ang)) / tot[nz]))


def build(name: str, seed: int):
    d, f, clamp, rd_tag = arm_spec(name)
    params = dict(PHENOTYPES["typical"]); params.update(kcc2_delay_weeks=float(d), label=name)
    net = Exp70Network(config=NetworkConfig(), schedule=DevelopmentalSchedule(grounding=grounding(), **params),
                       seed=seed)
    net.extra = {"theta_at_clip": [], "w_sel": [], "dev_probe_resp": []}
    if clamp:
        net.clamp_K = DECLARED["clamp_settle_bouts"]
        net.clamp_rng = np.random.default_rng([seed, DECLARED["clamp_rng_tag"]])
    if rd_tag:
        net.rng = np.random.default_rng([seed, rd_tag])    # wiring kept (drawn at construction); new developmental noise
    return net, f


# ----------------------------------------------------------------------------------------------------------------- #
# read-outs on copies (never on the live network, whose random stream must stay untouched)
# ----------------------------------------------------------------------------------------------------------------- #
def final_state(net, f):
    return f(DECLARED["readout_pcw"]) if f is not None else net.schedule.state_at(DECLARED["readout_pcw"])


def standard_probe(net, f, seed, name, k):
    n = copy.deepcopy(net); n.rng = np.random.default_rng([seed, arm_code(name), k])
    return n.probe_map(dev_override=final_state(net, f), repeats=DECLARED["readout_repeats"])["resp"]


def single_trials(net, f, seed, name, trials_per_stim, frame_ms, k):
    """Responses (cells x trials) to a shuffled sequence in which every 50-ms (or 200-ms) frame is its own trial."""
    n = copy.deepcopy(net); rng = np.random.default_rng([seed, arm_code(name), 100 + k])
    order = rng.permutation(np.repeat(np.arange(n.env.n_patterns), trials_per_stim))
    stim = {"stim_frames": np.stack([n.env._bump(n.env.pattern_centers[p], n.env.peak_rate) for p in order]),
            "frame_steps": int(round(frame_ms / n.cfg.dt)), "pattern_of_frame": np.arange(order.size),
            "n_patterns": int(order.size)}
    dev0 = replace(final_state(net, f), plasticity_gain=0.0)
    n.reset_state()
    res = run_bout(n.state, stim, dev0, n.bio, n._stdp_dict(), n.cfg.dt, seed=int(rng.integers(2 ** 31 - 1)))
    return res["resp"].astype(np.int16), order.astype(np.int16)


def _finite(x):
    x = float(x)
    return x if np.isfinite(x) else None


def _job(name, seed, grid, readouts):
    net, f = build(name, seed)
    h = net.develop(grid, n_bouts=DECLARED["n_bouts"], probe=True, dev_fn=f)
    n_ad = DECLARED["n_adult"]
    adult = {}
    for m in ("mean_selectivity", "ei_ratio", "rateE"):
        tail = np.asarray(h[m], float)[-n_ad:]
        adult[m] = _finite(np.mean(tail))           # a NaN is never dropped: the adult value becomes missing (null)
        adult[m + "_n_nonfinite"] = int(np.sum(~np.isfinite(tail)))
        adult[m + "_n_zero"] = int(np.sum(tail == 0.0))
    rec = {"arm": name, "seed": seed, "adult": adult,
           "traj": {m: [_finite(x) for x in h[m]] for m in ("pcw", "mean_selectivity", "rateE", "rateI", "ei_ratio",
                                                            "plasticity_gain", "E_gaba", "chloride_maturation")},
           "w_sel_traj": [_finite(x) for x in net.extra["w_sel"]], "theta_at_clip_traj": net.extra["theta_at_clip"]}
    if not readouts:                    # --checks: no read-out that the archive does not already hold is computed
        return rec, {}
    raw = {f"probe{k}": standard_probe(net, f, seed, name, k) for k in range(1, DECLARED["n_standard_probes"] + 1)}
    raw["W_ff"] = net.state["W_ff"].astype(np.float32)
    raw["devprobe_adult"] = np.stack(net.extra["dev_probe_resp"][-n_ad:])   # the matrices behind the primary read-out
    if name in DECLARED["decode_arms"]:
        raw["st50_resp"], raw["st50_order"] = single_trials(net, f, seed, name, DECLARED["decode_trials_per_stim"], 50.0, 1)
    if name in DECLARED["long_decode_arms"]:
        raw["st200_resp"], raw["st200_order"] = single_trials(net, f, seed, name,
                                                              DECLARED["decode_long_trials_per_stim"], 200.0, 2)
    return rec, raw


def job(args):
    name, seed, grid, readouts = args
    t0 = time.time()
    try:
        rec, raw = _job(name, seed, grid, readouts)
    except Exception:                   # a failure is recorded and reported, never silently dropped
        rec, raw = {"arm": name, "seed": seed, "failed": traceback.format_exc()}, {}
    rec["wall_s"] = time.time() - t0
    return rec, raw


def content_sha256(items: dict) -> str:
    """SHA-256 over array names, dtypes, shapes and bytes in sorted order: independent of the .npz container."""
    h = hashlib.sha256()
    for k in sorted(items):
        v = np.ascontiguousarray(items[k])
        h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(str(v.shape).encode()); h.update(v.tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------------- #
# freeze manifest
# ----------------------------------------------------------------------------------------------------------------- #
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_manifest():
    if not os.path.exists(MANIFEST):
        sys.exit("REFUSED: FREEZE_MANIFEST_exp70.json is missing (build it with tools/freeze_manifest_exp70.py).")
    man = json.load(open(MANIFEST))
    bad = [p for p, h in man["files"].items() if not os.path.exists(os.path.join(ROOT, p)) or sha256(os.path.join(ROOT, p)) != h]
    bad += [p for p, h in man.get("external_files", {}).items() if not os.path.exists(p) or sha256(p) != h]
    if bad:
        sys.exit(f"REFUSED: {len(bad)} frozen file(s) changed or missing, e.g. {bad[:3]}")
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip()
    if dirty:
        sys.exit("REFUSED: tracked files differ from the committed state:\n" + dirty)
    frozen_env = open(os.path.join(ROOT, "FREEZE_ENV_exp70.txt")).read().split("\n\n", 1)[1]
    now_env = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    if now_env != frozen_env:
        sys.exit("REFUSED: the installed packages differ from FREEZE_ENV_exp70.txt")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return sha256(MANIFEST), head


# ----------------------------------------------------------------------------------------------------------------- #
# modes
# ----------------------------------------------------------------------------------------------------------------- #
N_WORKERS = 10                          # set by --workers; outputs do not depend on it


def run_jobs(jobs, n_workers=None):
    with mp.get_context("fork").Pool(n_workers or N_WORKERS) as pool:
        return pool.map(job, jobs, chunksize=1)


def checks() -> bool:
    arch = json.load(open(os.path.join(ROOT, "results", "exp45_multiseed_bank.json")))["adult_per_seed"]
    rules0 = ("lag0", "mix0", "dose0", "lagLR0", "lagKM0")
    jobs = [(n, s, GRID, False) for s in DECLARED["reproduction_seeds"] for n in ("typ", "clock20", "clock45", "clock60")]
    jobs += [(n, s, GRID, False) for s in (1, 2) for n in rules0]
    out = {(r["arm"], r["seed"]): r for r, _ in run_jobs(jobs)}
    ok_a = True
    for s in DECLARED["reproduction_seeds"]:
        for n, d in (("typ", 0), ("clock20", 20), ("clock45", 45), ("clock60", 60)):
            r = out[(n, s)]
            same = "failed" not in r and all(r["adult"][m] == arch[str(s)][str(d)][m]
                                             for m in ("mean_selectivity", "ei_ratio", "rateE"))
            ok_a &= same
            if not same:
                print(f"FAIL (a) seed {s} {n}: not bit-identical to exp45" + (" (run failed)" if "failed" in r else ""))
    print(f"(a) seeds 1-10, typical and clock 20/45/60 bit-identical to exp45: {'PASS' if ok_a else 'FAIL'}")
    ok_b = True
    for s in (1, 2):
        for n in rules0:
            r, t = out[(n, s)], out[("typ", s)]
            same = "failed" not in r and "failed" not in t and r["traj"] == t["traj"] and r["adult"] == t["adult"]
            ok_b &= same
            if not same:
                print(f"FAIL (b) seed {s} {n}")
    print(f"(b) lag, mix, dose, log-ratio-lag and KCC2-midpoint-lag at delay 0 bit-identical to typical (seeds 1-2): "
          f"{'PASS' if ok_b else 'FAIL'}")
    net, f = build("typ_cl", 999)
    net.develop(GRID[:1], n_bouts=1, probe=False)
    W0 = net.state["W_ff"].copy()
    dev0 = replace(net.schedule.state_at(GRID[0]), plasticity_gain=0.0)
    stim = net.env.bout(GRID[0], net.cfg.dt, net.clamp_rng)
    run_bout(net.state, stim, dev0, net.bio, net._stdp_dict(), net.cfg.dt, seed=1)
    ok_c = bool(np.array_equal(W0, net.state["W_ff"]))
    print(f"(c) a settling bout at gain 0 leaves W_ff unchanged: {'PASS' if ok_c else 'FAIL'}")
    T = schedule(0.0)
    ok_d = True
    for r in RULES:
        _, f, _, _ = arm_spec(f"{r}d0" if r.startswith("mixw") else f"{r}0")
        if f is None:
            continue
        for a in GRID:
            st, tt = f(a), T.state_at(a)
            same = (abs(st.plasticity_gain - tt.plasticity_gain) <= 1e-15 and st.E_gaba == tt.E_gaba and
                    st.chloride_maturation == tt.chloride_maturation and st.gaba_syn_scale == tt.gaba_syn_scale)
            ok_d &= same
            if not same:
                print(f"FAIL (d) rule {r} at delay 0, age {a:.1f}")
    for d in DECLARED["delays"] + [15]:
        ok_d &= abs(kcc2_midpoint(schedule(d)) - kcc2_midpoint(T) - d) < 1e-6
    fDM = dose_matched_clock_fn(45.0)
    ok_d &= abs(sum(fDM(a).plasticity_gain for a in GRID) / sum(T.plasticity_gain(a) for a in GRID) - 1.0) < 1e-12
    sd = seeds_from_beacon(SMOKE_BEACON, DECLARED["n_seeds"])
    ok_d &= (sd == seeds_from_beacon(SMOKE_BEACON, DECLARED["n_seeds"]) and len(set(sd)) == DECLARED["n_seeds"] and
             not set(sd) & set(DECLARED["reproduction_seeds"]) and all(0 <= s < 2 ** 32 for s in sd))
    print(f"(d) schedule identities, KCC2-midpoint shift = delay, dose-matched sum, seed rule: {'PASS' if ok_d else 'FAIL'}")
    return bool(ok_a and ok_b and ok_c and ok_d)


def smoke() -> bool:
    DECLARED["additions_enabled"] = list(DECLARED["addition_arms"])          # exercise every code path
    grid, seed = np.array([GRID[0], GRID[6], GRID[-1]]), 2 ** 32 - 1
    t0 = time.time()
    res = run_jobs([(n, seed, grid, True) for n in arms_per_seed()])
    failed = [r for r, _ in res if "failed" in r]
    good = [(r, raw) for r, raw in res if "failed" not in r]
    ok = not failed
    ok &= all(raw["probe1"].shape == (400, 16) and raw["probe2"].shape == (400, 16) for _, raw in good)
    ok &= all(raw["devprobe_adult"].shape == (DECLARED["n_adult"], 400, 16) for _, raw in good)
    ok &= all(raw["st50_resp"].shape == (400, 960) for r, raw in good if r["arm"] in DECLARED["decode_arms"])
    ok &= all(raw["st200_resp"].shape == (400, 480) for r, raw in good if r["arm"] in DECLARED["long_decode_arms"])
    walls = [r["wall_s"] for r, _ in res]
    print(f"smoke: {len(res)} arms on seed 2**32-1 in {time.time() - t0:.0f} s; failed: "
          f"{[r['arm'] for r in failed] or 'none'}; {'PASS' if ok else 'FAIL'}; per-arm wall "
          f"{min(walls):.1f}-{max(walls):.1f} s. No values printed.")
    if failed:
        print(failed[0]["failed"])
    return bool(ok)


def run(beacon=None, smoke_out=None, first=None, out=None):
    """The declared run; with smoke_out, a code test on three seeds (or `first`) from a fixed test value, written to
    smoke_out; with first and out, the first `first` declared seeds only, written to out (independent re-run)."""
    global RES_JSON, RAW_DIR
    if smoke_out:
        man_hash, head, checks_ok = "code-test", "code-test", None
        RES_JSON, RAW_DIR = os.path.join(smoke_out, "exp70_declared_tests.json"), os.path.join(smoke_out, "exp70_raw")
        DECLARED["additions_enabled"] = list(DECLARED["addition_arms"])
        beacon, seeds, grid = SMOKE_BEACON, seeds_from_beacon(SMOKE_BEACON, first or 3), np.array([GRID[0], GRID[6], GRID[-1]])
    else:
        man_hash, head = verify_manifest()
        if not beacon:
            sys.exit("REFUSED: the declared run needs --beacon (the public beacon output value)")
        seeds, grid = seeds_from_beacon(beacon, DECLARED["n_seeds"]), GRID
        if first:                       # independent re-run: same seed list, truncated; never the main results path
            seeds = seeds[:first]
            RES_JSON, RAW_DIR = os.path.join(out, "exp70_declared_tests.json"), os.path.join(out, "exp70_raw")
        print("[exp70] reproduction checks (K7) first")
        checks_ok = checks()
        if not checks_ok:
            sys.exit("STOPPED (K7): a reproduction check failed; no declared seed was run")
    arms = arms_per_seed()
    os.makedirs(RAW_DIR, exist_ok=True)
    jobs = [(n, s, grid, True) for s in seeds for n in arms]
    t0 = time.time()
    res = run_jobs(jobs)
    content = {}
    for s in seeds:
        items = {f"{r['arm']}__{k}": v for r, raw in res if r["seed"] == s for k, v in raw.items()}
        np.savez_compressed(os.path.join(RAW_DIR, f"seed{s}.npz"), **items)
        content[str(s)] = content_sha256(items)
    recs = [r for r, _ in res]
    failed = [[r["arm"], r["seed"]] for r in recs if "failed" in r]
    json.dump({"experiment": "exp70_declared_tests", "declared": DECLARED, "arms": arms, "seeds": seeds,
               "beacon_value": beacon, "grid_pcw": [float(x) for x in grid], "freeze_manifest_sha256": man_hash,
               "git_head": head, "reproduction_checks_passed": checks_ok,
               "onsets_pcw": {str(d): onset(schedule(d)) for d in [0] + DECLARED["delays"]},
               "kcc2_midpoints_pcw": {str(d): kcc2_midpoint(schedule(d)) for d in [0] + DECLARED["delays"]},
               "first_n": first, "n_workers": N_WORKERS,
               "raw_content_sha256": content, "n_failed": len(failed), "failed": failed,
               "wall_s": time.time() - t0, "records": recs}, open(RES_JSON, "w"), indent=1, allow_nan=False)
    print(f"[exp70] {len(jobs)} developments ({len(failed)} failed) in {time.time() - t0:.0f} s; wrote {RES_JSON}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--checks", action="store_true"); g.add_argument("--smoke", action="store_true")
    g.add_argument("--run", action="store_true"); g.add_argument("--smoke-out", metavar="DIR")
    ap.add_argument("--beacon", metavar="HEX", help="the public beacon output value (declared run only)")
    ap.add_argument("--first", type=int, metavar="N", help="only the first N seeds (with --run needs --out)")
    ap.add_argument("--out", metavar="DIR", help="output folder for --run --first")
    ap.add_argument("--workers", type=int, default=10, metavar="K", help="worker processes (default 10)")
    a = ap.parse_args()
    if a.first is not None and (a.first < 1 or not (a.smoke_out or (a.run and a.out))):
        ap.error("--first N needs N >= 1 and either --smoke-out DIR or --run with --out DIR")
    if a.out and not (a.run and a.first):
        ap.error("--out is only for --run --first N; the full declared run writes to results/")
    N_WORKERS = a.workers
    assert not any(k.startswith("GABASWITCH_") for k in os.environ), "GABASWITCH_* environment variables must be unset"
    assert grounding().provenance == "brainspan-genes", grounding().provenance
    _c = NetworkConfig()
    assert [_c.target_rate, _c.target_rate_I] == DECLARED["clamp_targets_hz"] and _c.theta_rate == 0.12
    assert set(DECLARED["additions_enabled"]) <= set(DECLARED["addition_arms"])
    if a.checks:
        sys.exit(0 if checks() else 1)
    if a.smoke:
        sys.exit(0 if smoke() else 1)
    run(beacon=a.beacon, smoke_out=a.smoke_out, first=a.first, out=a.out)
