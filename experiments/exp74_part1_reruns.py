#!/usr/bin/env python3
"""Experiment 74 -- the repaired Part I reruns of experiments 71 to 73 (follow-up reruns of experiments 71 to 73).

Follows update_2026-12-02/PLAN.md, frozen at T_f = 2026-12-02T14:28:26Z (sections 3 to 6, 8.1 and 11.2). The script
refuses to run in result mode unless the SHA-256 of PLAN.md equals line 1 of update_2026-12-02/PLAN.sha256.

What it does
  * Builds every arm exactly as the archived job functions build it (E71._run_dev_job, E72A._run_dev_job,
    E73A._run_stp_ei_job, H.build, X.build_x), calling the authors' constructors, which are imported unchanged.
  * Adds only recording (a mixin that draws no random number and changes no array the model uses), whole-state
    checkpoints (repair R1), the settling step at the splice on its own generator (R2), the pruning scale on the
    60-age grids (R3), the tie guards (R4), per-seed records and stamps (R5), and the one-factor clamp (R6).
  * The model package gabaswitch/ and every existing script and results file are left unchanged.

Modes (python3 experiments/exp74_part1_reruns.py ...)
  --smoke --out DIR            code test: test seed 2**32-1, three-age grids, every spec once; PASS/FAIL and timings
  --mutation-tests --out DIR   the mutation tests of PLAN.md section 5 (test seed, three-age grids), PASS/FAIL only
  --run --set D20|F20          Phase 1 (D20, with dose15 on D40) or Phase 2 (F20): block 1 checks, then blocks 2-13
                               in priority order (PLAN.md 11.2 and 11.4), then the verification pass
  --verify --set D20|F20       the verification pass only (cross-job checks, archive comparison, summary file)
Outputs (never overwritten): results/exp74_raw_<set>/<spec>/seed<N>.json and .npz, results/exp74_raw_<set>/_checks/,
results/exp74_part1_reruns_<set>.json. Logs: update_2026-12-02/runs/exp74/.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS")
for _v in THREAD_VARS:
    os.environ.setdefault(_v, "1")

import numpy as np

from _common import GRID, N_BOUTS, grounding
from gabaswitch import metrics as M
from gabaswitch.network import NetworkConfig
from gabaswitch.neuron import BiophysConfig, run_bout
from gabaswitch.plasticity import threshold_homeostasis
from gabaswitch.stimuli import SensoryEnvironment
import exp70_declared_tests as H
import exp70x_additions as X
import exp50_observability as E50
import exp71_revision_controls as E71
import exp72a_biophysics_controls as E72A
import exp73a_biophysics_controls_r2 as E73A

# ----------------------------------------------------------------------------------------------------------------- #
# paths, plan gate, roles
# ----------------------------------------------------------------------------------------------------------------- #
ROLE = "exp74_part1_reruns"
UPD = os.path.join(ROOT, "update_2026-12-02")
PLAN_MD = os.path.join(UPD, "PLAN.md")
PLAN_SHA = os.path.join(UPD, "PLAN.sha256")
PLAN_AMD = os.path.join(UPD, "PLAN_AMENDMENTS.md")
LOCK = os.path.join(UPD, "runs", "ENV_LOCK.txt")
RUNS = os.path.join(UPD, "runs")
CLAIMS = os.path.join(RUNS, "claims")
NUMBA_CACHE = os.path.join(RUNS, "numba_cache")
RESULTS = os.path.join(ROOT, "results")
DECLARED_JSON = os.path.join(RESULTS, "exp70_declared_tests.json")
X_JSON = os.path.join(RESULTS, "exp70x_additions.json")
BANK_JSON = os.path.join(RESULTS, "exp45_multiseed_bank.json")
SEED_RECORD = os.path.join(RESULTS, "exp75_fresh_seeds.json")
FREEZE_VERSIONS = {"numpy": "2.3.4", "scipy": "1.15.3", "scikit-learn": "1.5.2", "llvmlite": "0.45.1"}
LOCKED_PACKAGES = ("numpy", "scipy", "numba", "llvmlite", "scikit-learn", "pandas")
TEST_SEED = 2 ** 32 - 1
CHECK_SEEDS = (1, 2)
TIME_LIMIT_H = 8.0
N_WORKERS = 3


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def plan_gate() -> dict:
    """PLAN.md section 4.5: refuse unless the plan hash (and the amendments file, if any) match PLAN.sha256."""
    if not os.path.exists(PLAN_SHA):
        sys.exit("REFUSED: update_2026-12-02/PLAN.sha256 is missing")
    lines = open(PLAN_SHA).read().splitlines()
    h_line = lines[0].split()
    if len(h_line) < 2 or h_line[1] != "PLAN.md" or sha256_file(PLAN_MD) != h_line[0]:
        sys.exit("REFUSED: the SHA-256 of PLAN.md differs from line 1 of PLAN.sha256")
    kv = {}
    for ln in lines[1:]:
        if ln.startswith("#") and "=" in ln:
            for part in ln[1:].split():
                if "=" in part:
                    k, v = part.split("=", 1)
                    kv.setdefault(k, []).append(v)
    tf = kv.get("frozen_utc", [None])[0]
    amd_lines = [ln for ln in lines if ln.startswith("# amendment=")]
    if os.path.exists(PLAN_AMD):
        if not amd_lines:
            sys.exit("REFUSED: PLAN_AMENDMENTS.md exists but PLAN.sha256 has no amendment line")
        want = amd_lines[-1].split("sha256(PLAN_AMENDMENTS.md)=")[-1].strip()
        if sha256_file(PLAN_AMD) != want:
            sys.exit("REFUSED: the SHA-256 of PLAN_AMENDMENTS.md differs from the last amendment line of PLAN.sha256")
        amd = sha256_file(PLAN_AMD)
    else:
        if amd_lines:
            sys.exit("REFUSED: PLAN.sha256 names an amendment but PLAN_AMENDMENTS.md is missing")
        amd = "none"
    return {"plan_sha256": h_line[0], "plan_frozen_utc": tf, "amendments_sha256": amd,
            "beacon_pulse_at_or_after_utc": kv.get("beacon_pulse_at_or_after_utc", [None])[0]}


def lib_versions() -> dict:
    import scipy, numba, llvmlite, sklearn, pandas
    return {"numpy": np.__version__, "scipy": scipy.__version__, "numba": numba.__version__,
            "llvmlite": llvmlite.__version__, "scikit-learn": sklearn.__version__, "pandas": pandas.__version__,
            "python": sys.version.split()[0], "interpreter": sys.executable}


def lock_gate() -> dict:
    """PLAN.md section 4.2: the six versions equal the lock file and the four frozen versions equal FREEZE_ENV."""
    if not os.path.exists(LOCK):
        sys.exit("REFUSED: update_2026-12-02/runs/ENV_LOCK.txt is missing")
    lk = {}
    for ln in open(LOCK).read().splitlines():
        if ln.strip() == "pip_freeze:":
            break
        if "=" in ln and not ln.startswith("#"):
            k, v = ln.split("=", 1)
            lk[k.strip()] = v.strip()
    v = lib_versions()
    bad = [p for p in LOCKED_PACKAGES if lk.get(p) != v[p]]
    bad += [f"{p} (FREEZE_ENV)" for p, want in FREEZE_VERSIONS.items() if v[p] != want]
    if lk.get("interpreter") != sys.executable:
        bad.append("interpreter")
    if bad:
        sys.exit(f"REFUSED: the environment differs from the lock file or FREEZE_ENV_exp70.txt: {bad}")
    return {"lock_sha256": sha256_file(LOCK), "libs": v}


def env_gate(result_mode: bool):
    assert not any(k.startswith("GABASWITCH_") for k in os.environ), "GABASWITCH_* environment variables must be unset"
    assert grounding().provenance == "brainspan-genes", grounding().provenance
    if result_mode:
        bad = [v for v in THREAD_VARS if os.environ.get(v) != "1"]
        if bad or not sys.dont_write_bytecode or os.environ.get("NUMBA_CACHE_DIR") != NUMBA_CACHE:
            sys.exit(f"REFUSED: thread variables {bad}, PYTHONDONTWRITEBYTECODE or NUMBA_CACHE_DIR not as PLAN.md 4.6")


def git_stamps() -> dict:
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    run = lambda *a: subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, env=env).stdout
    return {"git_head": run("rev-parse", "HEAD").decode().strip(),
            "git_diff_head_sha256": hashlib.sha256(run("diff", "HEAD")).hexdigest(),
            "git_status_sha256": hashlib.sha256(run("status", "--porcelain=v1", "--untracked-files=all")).hexdigest()}


def script_stamps() -> dict:
    """SHA-256 of every project .py file in sys.modules (PLAN.md 4.4)."""
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f or not f.endswith(".py"):
            continue
        f = os.path.abspath(f)
        if f.startswith(ROOT + os.sep) and os.sep + ".git" + os.sep not in f:
            out[os.path.relpath(f, ROOT)] = sha256_file(f)
    return dict(sorted(out.items()))


INPUT_FILES = ["data/brainspan_chloride/brainspan_chloride_genes.csv", "data/brainspan_chloride/brainspan_genes_matrix.zip",
               "data/chloride_switch_pooled_timing.json", "results/exp70_declared_tests.json",
               "results/exp70x_additions.json", "results/exp45_multiseed_bank.json",
               "results/exp71_revision_controls.json", "results/exp72a_biophysics_controls.json",
               "results/exp73a_biophysics_controls_r2.json", "results/exp70_reading.json"]


def input_stamps() -> dict:
    return {p: sha256_file(os.path.join(ROOT, p)) for p in INPUT_FILES if os.path.exists(os.path.join(ROOT, p))}


def guard_hashes() -> dict:
    """Every existing JSON file results/exp70* to results/exp73* (PLAN.md 4.6)."""
    fs = sorted(f for f in glob.glob(os.path.join(RESULTS, "exp7[0-3]*.json")))
    return {os.path.relpath(f, ROOT): sha256_file(f) for f in fs}


def fingerprint() -> str:
    g = grounding()
    return json.dumps([g.kcc2_midpoint_pcw, g.kcc2_slope, g.nkcc1_midpoint_pcw, g.nkcc1_slope, g.provenance,
                       g.switch_pcw, np.asarray(GRID).tolist(), np.asarray(E72A.GRID_UNIF).tolist(), H.DECLARED,
                       dataclasses.asdict(NetworkConfig()), E50.N_BOUTS, E50.REPAIR_PCW, E50.N_REPAIR_EPOCHS],
                      sort_keys=True, default=str)


# ----------------------------------------------------------------------------------------------------------------- #
# grids, constants copied from the archived functions (each line names its source)
# ----------------------------------------------------------------------------------------------------------------- #
G25 = np.asarray(GRID, float)
U60 = np.asarray(E72A.GRID_UNIF, float)                                   # exp72a GRID_UNIF
P60 = np.array([float(a) for a in GRID if a < 46.0] + list(np.arange(46.0, 246.0, 4.0)) + [319.1, 399.5, 500.0],
               float)                                                       # exp71 run_round2_control3_dissection
GRIDS = {"G25": G25, "U60": U60, "P60": P60}
POST_KW = dict(m_open=0.71, k_open=30.0, brake_close_pcw=135.0, k_brake=4.5)   # exp71 run_control3, round2, round3
FAST2X = {"theta_rate": 0.06, "homeo_rate": 0.01, "prune_base_fraction": 0.001}  # exp71 run_control1; exp72a run_r1c
SUB1X = {"theta_rate": 0.03, "homeo_rate": 0.005, "prune_base_fraction": 0.001}  # exp71 run_control1
STDP05 = {"A_plus": 0.0075, "A_minus": 0.00825}                            # exp71 run_round3
K_STDP_U60 = E72A.unif_stdp_norm()                                         # exp72a run_r1a / run_r1b
_C0 = NetworkConfig()
UNIF_CFG = {"A_plus": _C0.A_plus * K_STDP_U60, "A_minus": _C0.A_minus * K_STDP_U60}   # exp72a run_r1a
ISO_RATE = float(E72A.IsotropicPrenatalEnv().iso_rate_hz)                 # exp72a run_r1b
MEAN_FF_POST = float(np.mean(SensoryEnvironment()._bump(0.0, 55.0)))      # exp72a run_r1c; exp73a run_stp_inh
STP_CFGS = {                                                               # exp72a run_r1c; exp73a run_stp_inh
    "stp.eeff": {"U_rec": 0.35, "tau_rec": 300.0, "r_ref_E": 8.0, "U_ff": 0.35, "tau_ff": 300.0,
                 "r_ref_ff": MEAN_FF_POST, "depress_ei": False},
    "stp.ee": {"U_rec": 0.45, "tau_rec": 400.0, "r_ref_E": 8.0, "U_ff": 0.0, "tau_ff": 300.0,
               "r_ref_ff": MEAN_FF_POST, "depress_ei": False},
    "stp.eeie": {"U_rec": 0.45, "tau_rec": 400.0, "r_ref_E": 8.0, "U_ff": 0.0, "tau_ff": 300.0,
                 "r_ref_ff": MEAN_FF_POST, "U_inh": 0.35, "tau_inh": 300.0, "r_ref_I": 15.0, "depress_ei": False},
    "stp.eeffie": {"U_rec": 0.35, "tau_rec": 300.0, "r_ref_E": 8.0, "U_ff": 0.35, "tau_ff": 300.0,
                   "r_ref_ff": MEAN_FF_POST, "U_inh": 0.35, "tau_inh": 300.0, "r_ref_I": 15.0, "depress_ei": False},
}
SETTLE_K = 40                    # R2: the top rung of the declared clamp ladder (10, 20, 40)
SETTLE_TAG = 7401                # R2: default_rng([seed, 7401])
SPLICE_PCW = 46.0


def kappa_prune(grid: np.ndarray, sched_kw: dict | None = None) -> float:
    """R3: summed typical pruning rate on the standard grid over that on the given grid."""
    T = E71._make_sched(0.0, **(sched_kw or {}))
    return float(np.sum([T.pruning_rate(a) for a in G25]) / np.sum([T.pruning_rate(a) for a in grid]))


KAPPA = {"U60": kappa_prune(U60), "P60": kappa_prune(P60, POST_KW)}


def splice_age(grid) -> float:
    g = np.asarray(grid, float)
    return float(g[g >= SPLICE_PCW][0])


def last_pre_age(grid) -> float:
    g = np.asarray(grid, float)
    return float(g[g < SPLICE_PCW][-1])


# ----------------------------------------------------------------------------------------------------------------- #
# the recording mixin (no random draw; no change to any array the model reads)
# ----------------------------------------------------------------------------------------------------------------- #
R_KEYS = ("thr_mean", "thr_p10", "thr_p50", "thr_p90", "thr_below_505", "thr_at_floor", "theta_at_clip", "w_sel",
          "dev_probe_resp", "probe_ei", "probe_rateE", "probe_rateI")


class _Rec:
    r_settle_K = None            # None: no settling step (as coded); an int: settling bouts at the splice (R2)
    r_settle_age = None
    r_settle_seed = None
    r_settle_mut = None          # mutation tests only: "N5" (gain 0.01) or "N6" (stimuli from net.rng)
    r_ckpt_age = None            # R1: whole-state checkpoint after this age's developmental probe

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._r_init()

    def _r_init(self):
        self.r = {k: [] for k in R_KEYS}
        self.r_in_dev = False
        self.r_age = None
        self.r_ckpt = None
        self.r_settle = None

    def develop(self, *a, **k):
        self.r_in_dev = True
        try:
            return super().develop(*a, **k)
        finally:
            self.r_in_dev = False

    def run_epoch(self, pcw, n_bouts=3, learn=True, dev_override=None):
        if (learn and self.r_in_dev and self.r_settle_K is not None and self.r_settle_age is not None
                and float(pcw) == self.r_settle_age):
            self._r_do_settle(float(pcw), dev_override)
        out = super().run_epoch(pcw, n_bouts=n_bouts, learn=learn, dev_override=dev_override)
        if learn and self.r_in_dev:
            self.r_age = float(pcw)
            th = self.state["theta"]
            NE = int(self.state["N_E"])
            thr = float(self.bio.V_th) + th[:NE]
            p10, p50, p90 = np.percentile(thr, [10.0, 50.0, 90.0])
            self.r["thr_mean"].append(float(np.mean(thr)))
            self.r["thr_p10"].append(float(p10))
            self.r["thr_p50"].append(float(p50))
            self.r["thr_p90"].append(float(p90))
            self.r["thr_below_505"].append(float(np.mean(thr < -50.5)))
            self.r["thr_at_floor"].append(float(np.mean(th[:NE] <= -8.0 + 1e-9)))
            self.r["theta_at_clip"].append(float(np.mean((th <= -8.0 + 1e-9) | (th >= 30.0 - 1e-9))))
            self.r["w_sel"].append(H.w_selectivity(self.state["W_ff"], self.state["ff_mask"], self.env.input_features))
        return out

    def probe_map(self, *a, **k):
        out = super().probe_map(*a, **k)
        if self.r_in_dev:
            self.r["dev_probe_resp"].append(np.asarray(out["resp"]).copy())
            self.r["probe_ei"].append(float(out["ei_ratio"]))
            self.r["probe_rateE"].append(float(out["rateE"]))
            self.r["probe_rateI"].append(float(out["rateI"]))
            if self.r_ckpt_age is not None and self.r_age == self.r_ckpt_age and self.r_ckpt is None:
                self.r_ckpt = take_checkpoint(self)
        return out

    def _r_do_settle(self, pcw, dev_override):
        """R2: SETTLE_K gain-0 bouts at the splice age, threshold homeostat only, on default_rng([seed, 7401])."""
        c = self.cfg
        srng = np.random.default_rng([int(self.r_settle_seed), SETTLE_TAG])
        if self.r_settle_mut == "N6":
            srng = self.rng                                   # mutation: stimuli from the main stream
        dev0 = replace(dev_override or self.schedule.state_at(pcw), plasticity_gain=0.0)
        if self.r_settle_mut == "N5":
            dev0 = replace(dev0, plasticity_gain=0.01)        # mutation: plastic settling bouts
        stdp = self._stdp_dict()
        W0 = self.state["W_ff"].copy()
        rng0 = copy.deepcopy(self.rng.bit_generator.state)
        execb = getattr(self, "_exec_bout", None)
        rates = []
        for _ in range(int(self.r_settle_K)):
            stim = self.env.bout(pcw, c.dt, srng)
            s = int(srng.integers(2 ** 31 - 1))
            res = (execb(stim, dev0, stdp, seed=s) if execb is not None
                   else run_bout(self.state, stim, dev0, self.bio, stdp, c.dt, seed=s))
            threshold_homeostasis(self.state, res["spike_counts"], res["dur_s"], target_E=c.target_rate,
                                  target_I=c.target_rate_I, rate=c.theta_rate)
            rates.append([float(res["rateE"]), float(res["rateI"])])
        self.r_settle = {"age_pcw": pcw, "K": int(self.r_settle_K), "rates_EI": rates,
                         "N5_W_ff_unchanged": bool(np.array_equal(W0, self.state["W_ff"])),
                         "N6_rng_unchanged": bool(rng0 == self.rng.bit_generator.state),
                         "theta_rate": float(c.theta_rate)}


_REC_CLASSES = {}


def rec_class(cls):
    if cls not in _REC_CLASSES:
        _REC_CLASSES[cls] = type("Rec" + cls.__name__, (_Rec, cls), {})
    return _REC_CLASSES[cls]


def as_rec(net):
    """Give an already-built network (H.build, X.build_x) the recording mixin; its construction is untouched."""
    net.__class__ = rec_class(type(net))
    net._r_init()
    return net


def take_checkpoint(net) -> dict:
    st = {k: (v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v)) for k, v in net.state.items()}
    return {"state": st, "rng": copy.deepcopy(net.rng.bit_generator.state), "age": net.r_age}


def restore_checkpoint(net, ck: dict, keep_own=()):
    own = {k: net.state[k] for k in keep_own}
    net.state = {k: (v.copy() if isinstance(v, np.ndarray) else copy.deepcopy(v)) for k, v in ck["state"].items()}
    for k, v in own.items():
        net.state[k] = v
    net.rng.bit_generator.state = copy.deepcopy(ck["rng"])


# ----------------------------------------------------------------------------------------------------------------- #
# arm builders: each mirrors one archived job function's construction (the code-path gate tests the equality)
# ----------------------------------------------------------------------------------------------------------------- #
def build_e71(sd: dict, seed: int):
    """Mirror of E71._run_dev_job (exp71_revision_controls.py lines 201-288)."""
    kind = sd["kind"]
    base = sd["base"]
    delay = float(sd["delay"]) if "delay" in sd else {"typ": 0.0, "clock45": 45.0, "lag45": 45.0, "lagLR45": 45.0,
                                                      "dose45": 45.0, "splitDT45": 0.0, "dose15": 15.0}.get(base, 0.0)
    cfg = NetworkConfig(**sd.get("cfg", {}))
    env = SensoryEnvironment(N_in=cfg.N_in, n_patterns=cfg.n_patterns, **sd.get("env", {}))
    sched_kw = sd.get("sched", {})
    T = E71._make_sched(0.0, **sched_kw)
    D = E71._make_sched(45.0 if base == "splitDT45" else delay, **sched_kw)
    sched = T if base in ("typ", "splitDT45") else D
    if kind == "standard":
        net = rec_class(E71.Exp71Network)(config=cfg, schedule=sched, env=env, seed=seed)
        net.extra = {"theta_at_clip": [], "w_sel": [], "dev_probe_resp": []}
        if base == "typ":
            f = None
        elif base == "clock45":
            f = None
        elif base == "lag45":
            f = E71._lag_fn_for_sched(T, D)
        elif base == "lagLR45":
            f = E71._lagLR_fn_for_sched(T, D)
        elif base in ("dose45", "dose15"):
            f = E71._dose_fn_for_sched(T, D)
        elif base == "splitDT45":
            f = lambda pcw, _T=T, _D=D: replace(_T.state_at(pcw), plasticity_gain=_D.plasticity_gain(pcw))
        else:
            raise KeyError(base)
    elif kind == "cap":
        net, f = H.build(base, seed)
        as_rec(net)
        cap_mv = float(sd["cap_mv"])
        f_prev = f
        f = lambda pcw, _s=net.schedule, _fp=f_prev, _c=cap_mv: (
            lambda st: replace(st, E_gaba=float(min(st.E_gaba, _c)))
        )(_fp(pcw) if _fp is not None else _s.state_at(pcw))
    elif kind == "pre_cap":
        net, f = H.build(base, seed)
        as_rec(net)
        cap_mv = float(sd["cap_mv"])
        max_pcw = float(sd.get("max_pcw", 46.0))
        f_prev = f
        f = lambda pcw, _s=net.schedule, _fp=f_prev, _c=cap_mv, _m=max_pcw: (
            lambda st: replace(st, E_gaba=float(min(st.E_gaba, _c)) if pcw < _m else float(st.E_gaba))
        )(_fp(pcw) if _fp is not None else _s.state_at(pcw))
    elif kind == "temporal_split":
        net = rec_class(E71.Exp71Network)(config=cfg, schedule=T, env=env, seed=seed)
        net.extra = {"theta_at_clip": [], "w_sel": [], "dev_probe_resp": []}
        split_mode = sd["split_mode"]
        if split_mode == "pre_only_clock":
            f = lambda pcw, _T=T, _D=D: _D.state_at(pcw) if pcw < 46.0 else _T.state_at(pcw)
        elif split_mode == "post_only_clock":
            f = lambda pcw, _T=T, _D=D: _T.state_at(pcw) if pcw < 46.0 else _D.state_at(pcw)
        elif split_mode == "pre_only_dose":
            f = lambda pcw, _T=T, _D=D: (
                replace(_D.state_at(pcw), plasticity_gain=_T.plasticity_gain(pcw)) if pcw < 46.0 else _T.state_at(pcw)
            )
        elif split_mode == "post_only_dose":
            f = lambda pcw, _T=T, _D=D: (
                _T.state_at(pcw) if pcw < 46.0 else replace(_D.state_at(pcw), plasticity_gain=_T.plasticity_gain(pcw))
            )
        elif split_mode == "post_only_lag":
            lagf = E71._lag_fn_for_sched(T, D)
            f = lambda pcw, _T=T, _L=lagf: _T.state_at(pcw) if pcw < 46.0 else _L(pcw)
        else:
            raise KeyError(split_mode)
    elif kind == "damped_clamp":
        d_base, f_base, _, _ = H.arm_spec(base)
        sched_c = E71._make_sched(d_base)
        net = rec_class(E71.Exp71Network)(config=cfg, schedule=sched_c, env=env, seed=seed)
        net.extra = {"theta_at_clip": [], "w_sel": [], "dev_probe_resp": []}
        net.damped_clamp = True
        net.damped_theta_rate = float(sd.get("damped_theta_rate", 0.04))
        net.damped_settle_bouts = int(sd.get("damped_settle_bouts", 40))
        net.clamp_rng = np.random.default_rng([seed, H.DECLARED["clamp_rng_tag"]])
        if "cap_mv" in sd and sd["cap_mv"] is not None:
            cap_mv = float(sd["cap_mv"])
            f = lambda pcw, _s=sched_c, _fb=f_base, _c=cap_mv: (
                lambda st: replace(st, E_gaba=float(min(st.E_gaba, _c)))
            )(_fb(pcw) if _fb is not None else _s.state_at(pcw))
        else:
            f = f_base
    else:
        raise KeyError(kind)
    if "gain_mult" in sd:
        f = E71._gain_scale_fn(f, net.schedule, float(sd["gain_mult"]))
    grid = np.asarray(sd.get("grid", GRID), float)
    n_bouts = int(sd.get("n_bouts", N_BOUTS))
    return net, f, grid, n_bouts


def build_e72a(sd: dict, seed: int):
    """Mirror of E72A._run_dev_job (exp72a_biophysics_controls.py lines 682-704)."""
    grid = np.asarray(sd["grid"], dtype=float)
    arm = sd["arm"]
    cfg = NetworkConfig(**sd.get("cfg", {}))
    env_cls = E72A.IsotropicPrenatalEnv if sd.get("isotropic_prenatal", False) else SensoryEnvironment
    env = env_cls(N_in=cfg.N_in, n_patterns=cfg.n_patterns, **sd.get("env", {}))
    cg = None
    if sd.get("flat_nkcc1_n0") is not None:
        cg = E72A.FlatNKCC1Grounding(grounding(), float(sd["flat_nkcc1_n0"]))
    sched, dev_fn = E72A.build_arm_schedule(arm, grid, custom_grounding=cg, sched_kw=sd.get("sched"))
    if sd.get("gain_mult") is not None:
        dev_fn = E72A.scale_gain_fn(dev_fn, sched, float(sd["gain_mult"]))
    net = rec_class(E72A.BiophysicalNetwork)(config=cfg, schedule=sched, env=env, seed=seed, stp_cfg=sd.get("stp_cfg"))
    n_bouts = int(sd.get("n_bouts", N_BOUTS))
    return net, dev_fn, grid, n_bouts


def build_e73a_stp(sd: dict, seed: int):
    """Mirror of E73A._run_stp_ei_job (exp73a_biophysics_controls_r2.py lines 660-673)."""
    grid = np.asarray(sd["grid"], dtype=float)
    arm = sd["arm"]
    cfg = NetworkConfig(**sd.get("cfg", {}))
    env = SensoryEnvironment(N_in=cfg.N_in, n_patterns=cfg.n_patterns)
    sched, dev_fn = E72A.build_arm_schedule(arm, grid)
    dev_fn = E72A.scale_gain_fn(dev_fn, sched, float(sd["gain_mult"]))
    net = rec_class(E73A.BiophysicalNetworkEI)(config=cfg, schedule=sched, env=env, seed=seed,
                                               stp_cfg=sd.get("stp_cfg"))
    n_bouts = int(sd["n_bouts"])
    return net, dev_fn, grid, n_bouts


def build_core(arm: str, seed: int):
    """The declared harness (H.build and develop, as H._job does)."""
    net, f = H.build(arm, seed)
    as_rec(net)
    return net, f, np.asarray(H.GRID, float), int(H.DECLARED["n_bouts"])


def build_xcap(arm: str, seed: int):
    """exp70x N4 arms (X.build_x), E_GABA capped at -50.5 mV."""
    net, f, grid, n_bouts = X.build_x(arm, seed)
    as_rec(net)
    return net, f, np.asarray(grid, float), int(n_bouts)


FAMILY_BUILDERS = {"e71": build_e71, "e72a": build_e72a, "e73a_stp": build_e73a_stp}


# ----------------------------------------------------------------------------------------------------------------- #
# the specifications (PLAN.md section 6.1); settings copied from the archived functions named in each comment
# ----------------------------------------------------------------------------------------------------------------- #
def _e71(kind, base, **kw):
    return dict(kind=kind, base=base, **kw)


def _e72a(arm, grid, cfg=None, iso=False, **kw):
    d = {"arm": arm, "grid": np.asarray(grid, float).tolist(), "cfg": dict(cfg or {}), "n_bouts": kw.pop("n_bouts", N_BOUTS)}
    if iso:
        d["isotropic_prenatal"] = True
        d["env"] = {"iso_rate_hz": ISO_RATE}
    d.update(kw)
    return d


def _scaled(cfg: dict, grid_name: str) -> dict:
    """R3: prune_base_fraction = (the spec's base fraction) x kappa_prune."""
    c = dict(cfg)
    c["prune_base_fraction"] = float(c.get("prune_base_fraction", _C0.prune_base_fraction)) * KAPPA[grid_name]
    return c


ISO8 = ("typ", "clock45", "lag45", "dose45", "pre_only_clock", "pre_only_dose", "post_only_clock", "post_only_dose")
SPLIT4 = ("pre_only_clock", "pre_only_dose", "post_only_clock", "post_only_dose")
SPLIT5 = ("pre_only_clock", "post_only_clock", "pre_only_dose", "post_only_dose", "post_only_lag")
B4 = ("typ", "clock45", "lag45", "dose45")
R1A_ARMS = tuple(E72A.R1A_ARMS)
CORE_ARMS = ("typ", "clock45", "lag45", "mix45", "dose45", "splitDT45", "clock15", "lag15", "clockDM45", "lagLR45")


def _arms(spec_id: str) -> list:
    """[(arm label, family, spec dict or arm name, settle?)] for one spec, in a fixed order."""
    out = []
    if spec_id == "core":
        return [(a, "core", a, False) for a in CORE_ARMS]
    if spec_id == "n4.cap505":
        return [(a, "xcap", a, False) for a in ("clock45_cap", "lag45_cap", "dose45_cap")]
    if spec_id in ("caps.m585", "caps.m650"):                 # exp71 run_control2
        cap = -58.5 if spec_id == "caps.m585" else -65.0
        return [(b, "e71", _e71("cap", b, cap_mv=cap), False) for b in B4]
    if spec_id == "caps.pre60":                               # exp71 run_round2_control1_decomp (+ lag45 added)
        return [(b, "e71", _e71("pre_cap", b, cap_mv=-60.0, max_pcw=46.0, n_bouts=N_BOUTS), False)
                for b in ("typ", "clock45", "dose45", "lag45")]
    if spec_id == "caps.all60":
        return [(b, "e71", _e71("cap", b, cap_mv=-60.0, n_bouts=N_BOUTS), False)
                for b in ("typ", "clock45", "dose45", "lag45")]
    if spec_id == "split.g25":                                # exp71 run_control2
        return [(m, "e71", _e71("temporal_split", "typ", delay=45.0, split_mode=m), False) for m in SPLIT5]
    if spec_id == "split.g25.settled":
        out = [(m + "_settled", "e71", _e71("temporal_split", "typ", delay=45.0, split_mode=m), True) for m in SPLIT5]
        return out + [("typ_settled", "e71", _e71("standard", "typ"), True)]
    if spec_id == "iso.g25":                                  # exp72a run_r1b GRID
        return [(a, "e72a", _e72a(a, G25, {}, iso=True), False) for a in ISO8]
    if spec_id == "iso.g25.settled":
        out = [(a + "_settled", "e72a", _e72a(a, G25, {}, iso=True), True) for a in SPLIT4]
        return out + [("typ_settled", "e72a", _e72a("typ", G25, {}, iso=True), True),
                      ("dose45_settled", "e72a", _e72a("dose45", G25, {}, iso=True), True)]
    if spec_id == "iso.u60":                                  # exp72a run_r1b GRID_UNIF_norm, pruning scaled (R3)
        return [(a, "e72a", _e72a(a, U60, _scaled(UNIF_CFG, "U60"), iso=True), False) for a in ISO8]
    if spec_id == "iso.u60.settled":
        out = [(a + "_settled", "e72a", _e72a(a, U60, _scaled(UNIF_CFG, "U60"), iso=True), True) for a in SPLIT4]
        return out + [("typ_settled", "e72a", _e72a("typ", U60, _scaled(UNIF_CFG, "U60"), iso=True), True)]
    if spec_id == "unif":                                     # exp72a run_r1a, pruning scaled (R3)
        return [(a, "e72a", _e72a(a, U60, _scaled(UNIF_CFG, "U60")), False) for a in R1A_ARMS]
    if spec_id == "unif.settled":
        out = [(a + "_settled", "e72a", _e72a(a, U60, _scaled(UNIF_CFG, "U60")), True)
               for a in ("pre_only_dose", "post_only_clock", "post_only_dose")]
        return out + [("typ_settled", "e72a", _e72a("typ", U60, _scaled(UNIF_CFG, "U60")), True)]
    if spec_id == "unif.unscaled":                            # exp72a run_r1a as coded
        return [(a, "e72a", _e72a(a, U60, UNIF_CFG), False) for a in B4]
    if spec_id == "homeo.theta2x":                            # exp71 run_control1
        return [(b, "e71", _e71("standard", b, cfg={"theta_rate": 0.24, "homeo_rate": 0.02}), False) for b in B4]
    if spec_id == "homeo.homeo2x":
        return [(b, "e71", _e71("standard", b, cfg={"theta_rate": 0.12, "homeo_rate": 0.04}), False) for b in B4]
    if spec_id == "homeo.sub1x":
        return [(b, "e71", _e71("standard", b, cfg=dict(SUB1X), n_bouts=20, gain_mult=0.25), False) for b in B4]
    if spec_id == "homeo.fast2x":
        return [(b, "e71", _e71("standard", b, cfg=dict(FAST2X), n_bouts=20, gain_mult=0.25), False) for b in B4]
    if spec_id == "homeo.fast2x.e72a":                        # exp72a run_r1c noSTP_fast2x (second version, if needed)
        return [(b, "e72a", _e72a(b, G25, dict(FAST2X), n_bouts=20, gain_mult=0.25, stp_cfg=None), False) for b in B4]
    if spec_id == "homeo.fast2x.e73a":                        # exp73a run_stp_inh noSTP_20bout_fast2x (if needed)
        return [(b, "e73a_stp", _e72a(b, G25, dict(FAST2X), n_bouts=20, gain_mult=0.25, stp_cfg=None), False)
                for b in B4]
    if spec_id in ("clamp.cap60", "clamp.nocap.r02", "clamp.nocap.r03"):   # exp71 run_control1; round2; R6
        rate, cap = {"clamp.cap60": (0.03, -60.0), "clamp.nocap.r02": (0.02, None), "clamp.nocap.r03": (0.03, None)}[spec_id]
        return [(b, "e71", _e71("damped_clamp", b, damped_theta_rate=rate, damped_settle_bouts=80, cap_mv=cap,
                                n_bouts=N_BOUTS), False) for b in ("typ", "clock45", "lag45", "dose45", "splitDT45")]
    if spec_id in ("stp.eeff", "stp.ee"):                     # exp72a run_r1c
        return [(b, "e72a", _e72a(b, G25, dict(FAST2X), n_bouts=20, gain_mult=0.25, stp_cfg=STP_CFGS[spec_id]), False)
                for b in B4]
    if spec_id in ("stp.eeie", "stp.eeffie"):                 # exp73a run_stp_inh
        return [(b, "e73a_stp", _e72a(b, G25, dict(FAST2X), n_bouts=20, gain_mult=0.25, stp_cfg=STP_CFGS[spec_id]),
                 False) for b in B4]
    if spec_id == "pcp.g25":                                  # exp71 run_control3 and round2 (standard grid)
        return [(b, "e71", _e71("standard", b, sched=dict(POST_KW), n_bouts=N_BOUTS), False)
                for b in ("typ", "clock45", "lag45", "lagLR45", "dose45")]
    if spec_id in ("pcp.p60", "pcp.p60.stdp05"):              # exp71 round2 / round3 dense grid, pruning scaled (R3)
        cfg = dict(STDP05) if spec_id.endswith("stdp05") else {}
        return [(b, "e71", _e71("standard", b, sched=dict(POST_KW), cfg=_scaled(cfg, "P60"), grid=P60.tolist(),
                                n_bouts=N_BOUTS), False) for b in ("typ", "clock45", "lag45", "lagLR45", "dose45")]
    if spec_id == "early24":                                  # exp71 run_control3
        return [(b, "e71", _e71("standard", b, env={"sensory_onset_pcw": 24.0}), False) for b in B4]
    if spec_id == "dose15":                                   # exp71 run_control3
        return [("dose15", "e71", _e71("standard", "dose15", delay=15.0), False)]
    raise KeyError(spec_id)


SWAP_SPECS = {"swap.g25": ("G25", {}), "swap.u60": ("U60", None)}
SWAP_MODES = ("none", "Wff", "theta", "all")

# blocks of PLAN.md section 11.2 (Phase 1, D20) and 11.4 (Phase 2, F20)
BLOCKS = [
    (2, ["iso.g25", "iso.g25.settled"]),
    (3, ["caps.pre60", "caps.all60", "caps.m585", "caps.m650", "n4.cap505"]),
    (4, ["split.g25", "split.g25.settled"]),
    (5, ["swap.g25"]),
    (6, ["dose15"]),
    (7, ["pcp.g25", "early24"]),
    (8, ["homeo.theta2x", "homeo.homeo2x", "homeo.sub1x", "homeo.fast2x"]),
    (9, ["clamp.cap60", "clamp.nocap.r02", "clamp.nocap.r03", "clamp.bistab"]),
    (10, ["stp.eeff", "stp.ee", "stp.eeie", "stp.eeffie"]),
    (11, ["iso.u60", "iso.u60.settled", "swap.u60"]),
    (12, ["unif", "unif.settled", "unif.unscaled"]),
    (13, ["pcp.p60", "pcp.p60.stdp05"]),
]
ALL_SPECS = ["core"] + [s for _, ss in BLOCKS for s in ss] + ["homeo.fast2x.e72a", "homeo.fast2x.e73a"]
AS_CODED = ["caps.m585", "caps.m650", "caps.pre60", "caps.all60", "split.g25", "iso.g25", "unif.unscaled",
            "homeo.theta2x", "homeo.homeo2x", "homeo.sub1x", "homeo.fast2x", "clamp.cap60", "clamp.nocap.r02",
            "clamp.nocap.r03", "stp.eeff", "stp.ee", "stp.eeie", "stp.eeffie", "pcp.g25", "early24", "dose15"]
UNITS = {"G25": 1.0, "U60": 2.4, "P60": 2.4}


def spec_grid_name(spec_id: str) -> str:
    if spec_id in SWAP_SPECS:
        return SWAP_SPECS[spec_id][0]
    if spec_id == "clamp.bistab":
        return "G25"
    sd = _arms(spec_id)[0][2]
    g = np.asarray(sd["grid"], float) if isinstance(sd, dict) and "grid" in sd else G25
    return "U60" if np.array_equal(g, U60) else "P60" if np.array_equal(g, P60) else "G25"


def spec_units(spec_id: str) -> float:
    if spec_id == "clamp.bistab":
        return 4.5
    if spec_id in SWAP_SPECS:
        return 2 * UNITS[spec_grid_name(spec_id)] + 4 * (0.72 if spec_id == "swap.g25" else 2.1)
    u = 0.0
    for label, fam, sd, settle in _arms(spec_id):
        base = UNITS[spec_grid_name(spec_id)]
        if isinstance(sd, dict):
            nb = int(sd.get("n_bouts", N_BOUTS))
            if nb == 20:
                base *= 3.0                                     # 20 bouts at 0.25 gain: 3 u (PLAN.md 11.1)
            if sd.get("stp_cfg"):
                base *= 1.2
            if sd.get("kind") == "damped_clamp":
                base = 4.0
        u += base + (0.2 if settle else 0.0)
    return u


# ----------------------------------------------------------------------------------------------------------------- #
# the TIE guard (R4; PLAN.md section 4.3)
# ----------------------------------------------------------------------------------------------------------------- #
def predicted_prune_sequence(m0: int, grid, n_bouts: int, base: float, rate_fn) -> tuple[list, int]:
    m, ms = int(m0), []
    for a in grid:
        r = float(rate_fn(float(a)))
        for _ in range(n_bouts):
            if r <= 0.0 or m == 0:
                continue
            n = int(np.floor(base * r * m))
            if n < 1:
                continue
            ms.append(m)
            m -= n
    return ms, m


def tie_pre(net, grid, n_bouts) -> dict:
    alive0 = int(net.state["rec_alive"][net.state["ee_edges"]].sum())
    ms, final = predicted_prune_sequence(alive0, grid, n_bouts, float(net.cfg.prune_base_fraction),
                                         net.schedule.pruning_rate)
    ok = all(np.array_equal(np.argsort(np.full(m, 0.1)), np.arange(m)) for m in sorted(set(ms)))
    return {"pre_ok": bool(ok), "n_prune_steps": len(ms), "n_distinct_m": len(set(ms)), "alive_start": alive0,
            "predicted_final_alive": int(final)}


def tie_post(net, tp: dict) -> dict:
    st = net.state
    ee = st["ee_edges"]
    alive = st["rec_alive"][ee]
    K = int(ee.size - alive.sum())
    first_k = bool(not alive[:K].any() and alive[K:].all())
    w_ok = bool(np.all(st["rec_w"][ee[alive]] == net.cfg.J_EE)) and bool(np.all(st["rec_w"][ee[~alive]] == 0.0))
    count_ok = int(alive.sum()) == tp["predicted_final_alive"]
    return {"post_ok": bool(first_k and w_ok and count_ok), "dead_are_first_K": first_k, "alive_weights_ok": w_ok,
            "count_matches_prediction": bool(count_ok), "K_dead": K, "final_alive": int(alive.sum())}


# ----------------------------------------------------------------------------------------------------------------- #
# one development and its record (PLAN.md section 4.7)
# ----------------------------------------------------------------------------------------------------------------- #
def _f(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _san(o):
    if isinstance(o, dict):
        return {str(k): _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_san(v) for v in o]
    if isinstance(o, np.ndarray):
        return _san(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return _f(o)
    return o


def probe_array(stack) -> np.ndarray:
    a = np.asarray(stack, float)
    if np.all(a == np.round(a)) and a.min() >= 0 and a.max() < 65535:
        return a.astype(np.uint16)
    return a


def sharp_from_probes(arr, feat) -> float:
    return float(np.mean(np.asarray([M.mean_selectivity(np.asarray(R, float), feat) for R in arr], float)))


def make_record(net, h, grid, n_bouts, label, seed, meta) -> tuple[dict, dict]:
    n_ad = int(H.DECLARED["n_adult"])
    adult = {}
    for m in ("mean_selectivity", "ei_ratio", "rateE"):
        tail = np.asarray(h[m], float)[-n_ad:]
        adult[m] = H._finite(np.mean(tail))
        adult[m + "_n_nonfinite"] = int(np.sum(~np.isfinite(tail)))
        adult[m + "_n_zero"] = int(np.sum(tail == 0.0))
    rec = {"arm": label, "seed": int(seed), "adult": adult,
           "traj": {m: [H._finite(x) for x in h[m]] for m in ("pcw", "mean_selectivity", "rateE", "rateI", "ei_ratio",
                                                              "plasticity_gain", "E_gaba", "chloride_maturation")},
           "w_sel_traj": [H._finite(x) for x in net.r["w_sel"]], "theta_at_clip_traj": list(net.r["theta_at_clip"])}
    g = np.asarray(grid, float)
    pre = [i for i, a in enumerate(g) if a < SPLICE_PCW]
    rE = np.asarray(h["rateE"], float)
    x = {"grid_pcw": g.tolist(), "n_bouts": int(n_bouts),
         "adult_rateI": H._finite(np.mean(np.asarray(h["rateI"], float)[-n_ad:])),
         "traj_extra": {m: [H._finite(v) for v in h[m]] for m in ("inhib_maturation", "pruning_rate",
                                                                   "responsive_fraction", "map_smoothness")},
         "ee_alive": [int(v) for v in h["ee_alive"]], "ee_initial": int(h["ee_initial"]),
         "thr": {k: list(net.r[k]) for k in ("thr_mean", "thr_p10", "thr_p50", "thr_p90", "thr_below_505",
                                             "thr_at_floor")},
         "probe": {"ei_ratio": list(net.r["probe_ei"]), "rateE": list(net.r["probe_rateE"]),
                   "rateI": list(net.r["probe_rateI"])},
         "prenatal": {"ages": [float(g[i]) for i in pre], "rateE": [float(rE[i]) for i in pre],
                      "rateI": [float(h["rateI"][i]) for i in pre],
                      "max_rateE": float(max(rE[i] for i in pre)) if pre else None,
                      "n_silent": int(sum(1 for i in pre if rE[i] < 0.1))},
         "provenance": str(h.get("provenance")), "switch_pcw": _f(h.get("switch_pcw")),
         "cfg": dataclasses.asdict(net.cfg), "meta": meta}
    if hasattr(net, "diag"):
        x["diag"] = {k: [list(map(float, b)) for b in v] for k, v in net.diag.items()}
    if net.r_settle is not None:
        x["settle"] = net.r_settle
    rec["x"] = x
    feat = net.env.pattern_centers
    dp = probe_array(np.stack(net.r["dev_probe_resp"][-n_ad:]))
    arrays = {"W_ff": net.state["W_ff"].astype(np.float32), "devprobe_adult": dp}
    s_re = sharp_from_probes(dp, feat)
    rec["x"]["N8"] = {"ok": bool(adult["mean_selectivity"] is not None and s_re == adult["mean_selectivity"]),
                      "recomputed": _f(s_re)}
    return rec, arrays


def develop_one(label, fam, sd, settle, seed, smoke=False, mutation=None):
    """Build one arm, run the TIE pre-check, develop, record, run the TIE post-check."""
    t0 = time.time()
    if fam == "core":
        net, f, grid, n_bouts = build_core(sd, seed)
    elif fam == "xcap":
        net, f, grid, n_bouts = build_xcap(sd, seed)
    else:
        net, f, grid, n_bouts = FAMILY_BUILDERS[fam](sd, seed)
    if smoke:
        grid = smoke_grid(grid)
    if settle is not None and settle is not False:
        net.r_settle_K = SETTLE_K if settle is True else int(settle)
        net.r_settle_age = splice_age(grid)
        net.r_settle_seed = int(seed)
        if mutation in ("N5", "N6"):
            net.r_settle_mut = mutation
    tp = tie_pre(net, grid, n_bouts)
    if mutation == "TIE":
        ee = net.state["ee_edges"]
        net.state["rec_w"][ee[ee.size // 2]] = 0.09
    h = net.develop(grid, n_bouts=n_bouts, probe=True, dev_fn=f)
    meta = {"family": fam, "construction": sd if isinstance(sd, dict) else {"arm": sd},
            "settle": (net.r_settle_K if net.r_settle_K is not None else None), "grid_name": grid_name_of(grid)}
    rec, arrays = make_record(net, h, grid, n_bouts, label, seed, _san(meta))
    rec["x"]["TIE"] = dict(tp, **tie_post(net, tp))
    rec["wall_s"] = time.time() - t0
    return rec, arrays, net


def grid_name_of(grid) -> str:
    g = np.asarray(grid, float)
    for k, v in GRIDS.items():
        if g.shape == v.shape and np.array_equal(g, v):
            return k
    return "custom"


def smoke_grid(grid) -> np.ndarray:
    g = np.asarray(grid, float)
    return np.array([g[0], last_pre_age(g), splice_age(g)], float)


# ----------------------------------------------------------------------------------------------------------------- #
# the swap (R1): whole-state checkpoints after the last prenatal age, continuations on the donor's schedule
# ----------------------------------------------------------------------------------------------------------------- #
def swap_job(spec_id, seed, smoke=False, mutation=None):
    gname, cfg = SWAP_SPECS[spec_id]
    grid = GRIDS[gname]
    cfg = {} if gname == "G25" else _scaled(UNIF_CFG, "U60")
    if smoke:
        grid = smoke_grid(grid)
    ck_age = last_pre_age(grid)
    recs, arrays, ckpts = {}, {}, {}
    for role, arm in (("source", "post_only_dose"), ("donor", "dose45")):
        sd = _e72a(arm, grid, cfg, iso=True)
        net, f, g, nb = build_e72a(sd, seed)
        net.r_ckpt_age = ck_age
        tp = tie_pre(net, g, nb)
        h = net.develop(g, n_bouts=nb, probe=True, dev_fn=f)
        rec, arr = make_record(net, h, g, nb, arm, seed, _san({"family": "e72a", "construction": sd, "role": role,
                                                               "grid_name": gname}))
        rec["x"]["TIE"] = dict(tp, **tie_post(net, tp))
        recs[arm] = rec
        arrays.update({f"{arm}__{k}": v for k, v in arr.items()})
        ckpts[role] = net.r_ckpt
        if net.r_ckpt is None:
            raise RuntimeError("no checkpoint was taken")
    src, don = ckpts["source"], ckpts["donor"]
    n3_same = bool(np.array_equal(src["state"]["rec_w"], don["state"]["rec_w"])
                   and np.array_equal(src["state"]["rec_alive"], don["state"]["rec_alive"]))
    modes = list(SWAP_MODES) + ([] if n3_same else ["rec", "Wff_rec"])
    post = np.asarray(grid, float)[np.asarray(grid, float) > ck_age]
    sd_c = _e72a("dose45", grid, cfg, iso=True)
    for mode in modes:
        net, f, g, nb = build_e72a(sd_c, seed)               # identical postnatal schedule (as exp73a)
        if mode == "all":
            restore_checkpoint(net, don)                      # the donor's whole state, its generator included
        else:
            keep = ("rec_alive",) if mutation == "N1" else ()
            restore_checkpoint(net, src, keep_own=keep)
            if mode in ("Wff", "Wff_rec"):
                net.state["W_ff"] = don["state"]["W_ff"].copy()
            if mode == "theta":
                net.state["theta"] = don["state"]["theta"].copy()
            if mode in ("rec", "Wff_rec"):
                net.state["rec_w"] = don["state"]["rec_w"].copy()
                net.state["rec_alive"] = don["state"]["rec_alive"].copy()
        tp = tie_pre(net, post, nb)
        h = net.develop(post, n_bouts=nb, probe=True, dev_fn=f)
        rec, arr = make_record(net, h, post, nb, f"swap_{mode}", seed,
                               _san({"family": "swap", "mode": mode, "checkpoint_age_pcw": ck_age, "grid_name": gname}))
        rec["x"]["TIE"] = dict(tp, **tie_post(net, tp))
        recs[f"swap_{mode}"] = rec
        arrays.update({f"swap_{mode}__{k}": v for k, v in arr.items()})
    # N1 and N2: the continuation equals its source (none) or donor (all) from the checkpoint on, exactly
    i0 = int(np.where(np.asarray(grid, float) > ck_age)[0][0])
    n1 = same_from(recs["post_only_dose"], arrays, "post_only_dose", recs["swap_none"], "swap_none", i0)
    n2 = same_from(recs["dose45"], arrays, "dose45", recs["swap_all"], "swap_all", i0)
    at_ck = {}
    for role, ck in ckpts.items():
        thr = float(BiophysConfig().V_th) + ck["state"]["theta"][:int(ck["state"]["N_E"])]
        at_ck[role] = {"thr_mean": float(np.mean(thr)), "thr_p90_minus_p10": float(np.percentile(thr, 90) -
                                                                                     np.percentile(thr, 10)),
                       "thr_sd": float(np.std(thr, ddof=1)),
                       "alive_ee": int(ck["state"]["rec_alive"][ck["state"]["ee_edges"]].sum())}
    extra = {"N1": n1, "N2": n2, "N3_rec_identical": n3_same, "checkpoint_age_pcw": ck_age, "modes_run": modes,
             "at_checkpoint": at_ck, "rateE_at_checkpoint": {r: recs[a]["traj"]["rateE"][i0 - 1] for r, a in
                                                              (("source", "post_only_dose"), ("donor", "dose45"))}}
    return recs, arrays, extra


def same_from(ra, arrays, ka, rb, kb, i0) -> dict:
    """Every recorded value of rb equals ra's from index i0 on, and the final arrays are equal (exact)."""
    diffs = []
    for k in ("mean_selectivity", "rateE", "rateI", "ei_ratio", "plasticity_gain", "E_gaba", "chloride_maturation",
              "pcw"):
        if ra["traj"][k][i0:] != rb["traj"][k]:
            diffs.append(f"traj.{k}")
    n_post = len(rb["traj"]["pcw"])
    k_ad = min(int(H.DECLARED["n_adult"]), n_post)
    if n_post >= int(H.DECLARED["n_adult"]) and ra["adult"] != rb["adult"]:
        diffs.append("adult")
    if ra["w_sel_traj"][i0:] != rb["w_sel_traj"] or ra["theta_at_clip_traj"][i0:] != rb["theta_at_clip_traj"]:
        diffs.append("w_sel/theta_at_clip")
    if ra["x"]["ee_alive"][i0:] != rb["x"]["ee_alive"]:
        diffs.append("ee_alive")
    for k in ra["x"]["thr"]:
        if ra["x"]["thr"][k][i0:] != rb["x"]["thr"][k]:
            diffs.append(f"thr.{k}")
    for k in ra["x"]["probe"]:
        if ra["x"]["probe"][k][i0:] != rb["x"]["probe"][k]:
            diffs.append(f"probe.{k}")
    if not np.array_equal(arrays[f"{ka}__W_ff"], arrays[f"{kb}__W_ff"]):
        diffs.append("W_ff")
    if not np.array_equal(arrays[f"{ka}__devprobe_adult"][-k_ad:], arrays[f"{kb}__devprobe_adult"][-k_ad:]):
        diffs.append("devprobe_adult")
    return {"ok": not diffs, "differs_in": diffs}


# ----------------------------------------------------------------------------------------------------------------- #
# converters to the archived record formats (for the code-path gates and the archive comparison)
# ----------------------------------------------------------------------------------------------------------------- #
def _pre_idx(rec):
    return [i for i, a in enumerate(rec["x"]["grid_pcw"]) if a < 46.0]


def to_e71(rec, tag) -> dict:
    """Fields of E71._run_dev_job's record, computed with its formulas."""
    n_ad = H.DECLARED["n_adult"]
    t = rec["traj"]
    pre = _pre_idx(rec)
    pre_rE = [float(t["rateE"][i]) for i in pre]
    pre_rI = [float(t["rateI"][i]) for i in pre]
    return {"tag": tag, "seed": rec["seed"],
            "adult": {"mean_selectivity": float(np.mean(np.asarray(t["mean_selectivity"], float)[-n_ad:])),
                      "ei_ratio": float(np.mean(np.asarray(t["ei_ratio"], float)[-n_ad:])),
                      "rateE": float(np.mean(np.asarray(t["rateE"], float)[-n_ad:]))},
            "pre_rateE": pre_rE, "pre_rateI": pre_rI,
            "pre_max_rateE": float(max(pre_rE)) if pre_rE else 0.0,
            "pre_min_rateE": float(min(pre_rE)) if pre_rE else 0.0,
            "n_silent_pre_ages": int(sum(1 for x in pre_rE if x < 0.1)),
            "theta_at_clip_pre": [float(rec["theta_at_clip_traj"][i]) for i in pre],
            "traj_sel": [float(x) for x in t["mean_selectivity"]], "traj_rateE": [float(x) for x in t["rateE"]]}


def _e72a_core(rec):
    t = rec["traj"]
    pre = _pre_idx(rec)
    pre_rE = [float(t["rateE"][i]) for i in pre]
    pre_rI = [float(t["rateI"][i]) for i in pre]
    pre_sel = [float(t["mean_selectivity"][i]) for i in pre]
    dg = rec["x"]["diag"]
    pre_bouts = [dg["bout_rates_E"][i] for i in pre]
    pre_20max = [dg["bout_20ms_max_E"][i] for i in pre]
    pre_20amp = [dg["bout_20ms_amp_E"][i] for i in pre]
    within_amps = [float(max(b) - min(b)) for b in pre_bouts] if pre_bouts else [0.0]
    return pre_rE, pre_rI, pre_sel, pre_bouts, pre_20max, pre_20amp, within_amps


def to_e72a(rec, tag, arm) -> dict:
    """Fields of E72A._run_dev_job's record, computed with its formulas."""
    n_ad = H.DECLARED["n_adult"]
    t = rec["traj"]
    pre_rE, pre_rI, pre_sel, pre_bouts, pre_20max, pre_20amp, within_amps = _e72a_core(rec)
    return {"tag": tag, "arm": arm, "seed": rec["seed"],
            "adult": {"mean_selectivity": float(np.mean(np.asarray(t["mean_selectivity"], float)[-n_ad:])),
                      "ei_ratio": float(np.mean(np.asarray(t["ei_ratio"], float)[-n_ad:])),
                      "rateE": float(np.mean(np.asarray(t["rateE"], float)[-n_ad:]))},
            "pre_rateE": pre_rE, "pre_rateI": pre_rI, "pre_sel": pre_sel,
            "pre_sel_last": float(pre_sel[-1]) if pre_sel else 0.0,
            "pre_min_rateE": float(min(pre_rE)) if pre_rE else 0.0,
            "pre_max_rateE": float(max(pre_rE)) if pre_rE else 0.0,
            "n_silent_pre_ages": int(sum(1 for x in pre_rE if x < 0.1)),
            "pre_age_osc_amp": float(max(pre_rE) - min(pre_rE)) if pre_rE else 0.0,
            "pre_bout_min_rateE": float(min(x for b in pre_bouts for x in b)) if pre_bouts else 0.0,
            "pre_bout_max_rateE": float(max(x for b in pre_bouts for x in b)) if pre_bouts else 0.0,
            "pre_within_osc_amp_mean": float(np.mean(within_amps)),
            "pre_within_osc_amp_max": float(max(within_amps)),
            "pre_20ms_max_rateE": float(max(x for b in pre_20max for x in b)) if pre_20max else 0.0,
            "pre_20ms_amp_mean": float(np.mean([x for b in pre_20amp for x in b])) if pre_20amp else 0.0,
            "traj_sel": [float(x) for x in t["mean_selectivity"]], "traj_rateE": [float(x) for x in t["rateE"]]}


def to_e73a_stp(rec, tag, arm) -> dict:
    """Fields of E73A._run_stp_ei_job's record, computed with its formulas."""
    n_ad = H.DECLARED["n_adult"]
    t = rec["traj"]
    pre_rE, pre_rI, pre_sel, pre_bouts, pre_20max, pre_20amp, within_amps = _e72a_core(rec)
    return {"tag": tag, "arm": arm, "seed": rec["seed"],
            "adult": {"mean_selectivity": float(np.mean(np.asarray(t["mean_selectivity"], float)[-n_ad:])),
                      "ei_ratio": float(np.mean(np.asarray(t["ei_ratio"], float)[-n_ad:])),
                      "rateE": float(np.mean(np.asarray(t["rateE"], float)[-n_ad:])),
                      "rateI": float(np.mean(np.asarray(t["rateI"], float)[-n_ad:]))},
            "pre_rateE": pre_rE, "pre_rateI": pre_rI, "pre_sel": pre_sel,
            "pre_sel_last": float(pre_sel[-1]) if pre_sel else 0.0,
            "pre_min_rateE": float(min(pre_rE)) if pre_rE else 0.0,
            "pre_max_rateE": float(max(pre_rE)) if pre_rE else 0.0,
            "pre_min_rateI": float(min(pre_rI)) if pre_rI else 0.0,
            "pre_max_rateI": float(max(pre_rI)) if pre_rI else 0.0,
            "n_silent_pre_ages": int(sum(1 for x in pre_rE if x < 0.1)),
            "pre_age_osc_amp": float(max(pre_rE) - min(pre_rE)) if pre_rE else 0.0,
            "pre_bout_min_rateE": float(min(x for b in pre_bouts for x in b)) if pre_bouts else 0.0,
            "pre_bout_max_rateE": float(max(x for b in pre_bouts for x in b)) if pre_bouts else 0.0,
            "pre_within_osc_amp_mean": float(np.mean(within_amps)),
            "pre_within_osc_amp_max": float(max(within_amps)),
            "pre_20ms_max_rateE": float(max(x for b in pre_20max for x in b)) if pre_20max else 0.0,
            "pre_20ms_amp_mean": float(np.mean([x for b in pre_20amp for x in b])) if pre_20amp else 0.0}


def to_e73a_iso(rec) -> dict:
    """Per-arm fields of E73A._iso_diag_job (ei is the probe's E/I there), computed with its formulas."""
    g = np.asarray(rec["x"]["grid_pcw"], float)
    n_ad = min(H.DECLARED["n_adult"], len(g))
    last_pre = int(np.where(g < 46.0)[0][-1])
    ts = [float(x) for x in rec["traj"]["mean_selectivity"]]
    tr = [float(x) for x in rec["traj"]["rateE"]]
    te = [float(x) for x in rec["x"]["probe"]["ei_ratio"]]
    return {"adult_selectivity": float(np.mean(ts[-n_ad:])), "adult_rateE": float(np.mean(tr[-n_ad:])),
            "adult_ei_ratio": float(np.mean(te[-n_ad:])), "pre_mean_rateE": float(np.mean(tr[:last_pre + 1])),
            "pre_max_rateE": float(np.max(tr[:last_pre + 1])), "pre_mean_ei": float(np.mean(te[:last_pre + 1])),
            "traj_sel": ts, "traj_rateE": tr}


def jround(x):
    return json.loads(json.dumps(_san(x)))


def same_fields(a: dict, b: dict, skip=("tag", "wall_s")) -> tuple[bool, list]:
    a, b = jround(a), jround(b)
    keys = sorted((set(a) | set(b)) - set(skip))
    diff = [k for k in keys if a.get(k) != b.get(k)]
    return not diff, diff


# ----------------------------------------------------------------------------------------------------------------- #
# per-(spec, seed) job: files, stamps, content check
# ----------------------------------------------------------------------------------------------------------------- #
N9_FIELDS = ("arm", "seed", "adult", "traj", "w_sel_traj", "theta_at_clip_traj", "x")
N9_X_FIELDS = ("grid_pcw", "n_bouts", "adult_rateI", "ee_alive", "ee_initial", "thr", "probe", "prenatal", "cfg",
               "meta", "N8", "TIE")
STAMP_KEYS_REUSE = ("plan_sha256", "amendments_sha256", "lock_sha256", "scripts")
_CTX = {}          # set in the parent before the pool is created (fork); read by the workers


def out_dir(set_name: str) -> str:
    return os.path.join(_CTX["out_root"], f"exp74_raw_{set_name}")


def job_paths(set_name, spec_id, seed):
    d = os.path.join(out_dir(set_name), spec_id)
    return d, os.path.join(d, f"seed{seed}.json"), os.path.join(d, f"seed{seed}.npz")


def write_new(path: str, data: bytes) -> str:
    """Write without ever overwriting: a link from a temporary file; on a clash, a time-stamped name beside it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    target = path
    for i in range(100):
        try:
            os.link(tmp, target)
            break
        except FileExistsError:
            stem, ext = os.path.splitext(path)
            target = f"{stem}.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{i}{ext}"
    os.unlink(tmp)
    return target


def npz_bytes(arrays: dict) -> bytes:
    import io
    bio = io.BytesIO()
    np.savez_compressed(bio, **arrays)
    return bio.getvalue()


def _valid_job_file(js_path: str, current_scripts: bool = True):
    """The parsed job file if it passes the content check (N9 fields, stamps, array hash), else None. For reuse in a
    run every stamp must equal the current one; for reading, the code stamp may differ (it is then checked for
    equality across the seeds of each quantity, PLAN.md 4.6)."""
    try:
        d = json.load(open(js_path))
        st = d["stamps"]
        keys = STAMP_KEYS_REUSE if current_scripts else tuple(k for k in STAMP_KEYS_REUSE if k != "scripts")
        if any(st.get(k) != _CTX["stamps"].get(k) for k in keys):
            return None
        if d.get("failed") or not d.get("records"):
            return None
        for r in d["records"].values():
            if "bistab" in r:
                continue
            if any(k not in r for k in N9_FIELDS) or any(k not in r["x"] for k in N9_X_FIELDS):
                return None
        if d.get("arrays_content_sha256"):
            zp = os.path.join(os.path.dirname(js_path), d["npz_file"])
            z = np.load(zp)
            if H.content_sha256({k: z[k] for k in z.files}) != d["arrays_content_sha256"]:
                return None
        d["_file"] = os.path.relpath(js_path, _CTX["out_root"])
        return d
    except Exception:
        return None


def reusable(js_path: str, npz_path: str) -> bool:
    d = os.path.dirname(js_path)
    stem = os.path.basename(js_path)[:-5]
    return any(_valid_job_file(c) is not None for c in glob.glob(os.path.join(d, stem + "*.json"))
               if os.path.basename(c)[len(stem):len(stem) + 1] in (".", ""))


def run_spec_seed(args) -> dict:
    """One (spec, seed) job. Returns a short status; the records go to the job files."""
    spec_id, seed, set_name, attempt = args
    smoke = _CTX.get("smoke", False)
    d, js, nz = job_paths(set_name, spec_id, seed)
    if not smoke and reusable(js, nz):
        return {"spec": spec_id, "seed": seed, "status": "reused", "wall_s": 0.0}
    t0 = time.time()
    start = utc()
    fp0 = fingerprint()
    out = {"spec": spec_id, "seed": int(seed), "set": set_name, "role": ROLE, "attempt": attempt}
    try:
        if spec_id in SWAP_SPECS:
            recs, arrays, extra = swap_job(spec_id, seed, smoke=smoke)
            out["swap"] = extra
        elif spec_id == "clamp.bistab":
            recs, arrays = {"clock45": {"arm": "clock45", "seed": int(seed),
                                        "bistab": E71._bistability_diag(seed)}}, {}
        else:
            recs, arrays = {}, {}
            for label, fam, sd, settle in _arms(spec_id):
                rec, arr, _ = develop_one(label, fam, sd, settle, seed, smoke=smoke)
                recs[label] = rec
                arrays.update({f"{label}__{k}": v for k, v in arr.items()})
            if spec_id == "n4.cap505" and set_name in ("D20", "D40"):
                out["n4_gate"] = n4_gate(recs, arrays, seed)
        if fingerprint() != fp0:
            raise RuntimeError("shared state changed during the job (fingerprint)")
        out["records"] = recs
    except Exception:
        out["failed"] = traceback.format_exc()
        recs, arrays = {}, {}
    out["start_utc"], out["end_utc"], out["wall_s"] = start, utc(), time.time() - t0
    out["stamps"] = dict(_CTX["stamps"], scripts=script_stamps())
    out["arrays_content_sha256"] = H.content_sha256(arrays) if arrays else None
    status = "failed" if "failed" in out else "ok"
    if smoke:
        out["smoke"] = True
    if arrays:
        nz_written = write_new(nz, npz_bytes(arrays))
        out["npz_file"] = os.path.basename(nz_written)
    js_written = write_new(js, json.dumps(_san(out), allow_nan=False).encode())
    return {"spec": spec_id, "seed": seed, "status": status, "wall_s": out["wall_s"],
            "file": os.path.relpath(js_written, _CTX["out_root"]),
            "error": out.get("failed", "")[-400:] if status == "failed" else ""}


def n4_gate(recs, arrays, seed) -> dict:
    """n4.cap505 on declared seeds: each arm equals its exp70x record (as X._same) and raw arrays, exactly."""
    xr = {(r["arm"], r["seed"]): r for r in _CTX["x_records"]}
    res = {}
    zpath = os.path.join(RESULTS, "exp70x_raw", f"seed{seed}.npz")
    z = np.load(zpath) if os.path.exists(zpath) else None
    res["_input_sha256"] = sha256_file(zpath) if z is not None else None
    for arm, rec in recs.items():
        ref = xr.get((arm, int(seed)))
        if ref is None:
            res[arm] = {"ok": False, "why": "no exp70x record"}
            continue
        mine = {k: rec[k] for k in ("seed", "adult", "traj", "w_sel_traj", "theta_at_clip_traj")}
        theirs = {k: ref[k] for k in ("seed", "adult", "traj", "w_sel_traj", "theta_at_clip_traj")}
        ok, diff = same_fields(mine, theirs, skip=())
        raw_ok = None
        if z is not None and f"{arm}__W_ff" in z.files:
            raw_ok = bool(np.array_equal(z[f"{arm}__W_ff"], arrays[f"{arm}__W_ff"]) and
                          np.array_equal(np.asarray(z[f"{arm}__devprobe_adult"], float),
                                         np.asarray(arrays[f"{arm}__devprobe_adult"], float)))
        res[arm] = {"ok": bool(ok and raw_ok is not False), "record_diff": diff, "raw_equal": raw_ok}
    return res


# ----------------------------------------------------------------------------------------------------------------- #
# block 1: gates and null checks (PLAN.md sections 4.3 and 5)
# ----------------------------------------------------------------------------------------------------------------- #
def check_job(args) -> dict:
    """One check task, run in a worker. Writes nothing; the parent writes the check files."""
    name, payload = args
    t0 = time.time()
    try:
        out = CHECK_TASKS[name](**payload)
    except Exception:
        out = {"ok": False, "failed": traceback.format_exc()}
    out["wall_s"] = time.time() - t0
    out["name"] = name
    out["payload"] = _san(payload)
    return _san(out)


def ct_repro(seed):
    """REPRO: typ, clock20, clock45, clock60 equal exp45's adult values bit for bit (as the declared K7(a))."""
    arch = json.load(open(BANK_JSON))["adult_per_seed"]
    res = {}
    for n, d in (("typ", 0), ("clock20", 20), ("clock45", 45), ("clock60", 60)):
        rec, arr, net = develop_one(n, "core", n, False, seed)
        res[n] = {"ok": all(rec["adult"][m] == arch[str(seed)][str(d)][m] for m in
                            ("mean_selectivity", "ei_ratio", "rateE")) and rec["x"]["TIE"]["pre_ok"]
                  and rec["x"]["TIE"]["post_ok"], "TIE": rec["x"]["TIE"]}
    return {"ok": all(v["ok"] for v in res.values()), "arms": res}


def ct_n10(seed):
    """N10: typ, clock45, lag45, dose45 equal the declared records and raw arrays exactly."""
    decl = {(r["arm"], r["seed"]): r for r in _CTX["declared_records"]}
    zp = os.path.join(RESULTS, "exp70_raw", f"seed{seed}.npz")
    z = np.load(zp)
    res = {"_input": {os.path.relpath(zp, ROOT): sha256_file(zp)}}
    for n in ("typ", "clock45", "lag45", "dose45"):
        rec, arr, net = develop_one(n, "core", n, False, seed)
        mine = {k: rec[k] for k in ("seed", "adult", "traj", "w_sel_traj", "theta_at_clip_traj")}
        theirs = {k: decl[(n, seed)][k] for k in ("seed", "adult", "traj", "w_sel_traj", "theta_at_clip_traj")}
        ok, diff = same_fields(mine, theirs, skip=())
        raw = bool(np.array_equal(z[f"{n}__W_ff"], arr["W_ff"]) and
                   np.array_equal(np.asarray(z[f"{n}__devprobe_adult"], float), np.asarray(arr["devprobe_adult"], float)))
        res[n] = {"ok": bool(ok and raw and rec["x"]["TIE"]["pre_ok"] and rec["x"]["TIE"]["post_ok"]),
                  "record_diff": diff, "raw_equal": raw}
    return {"ok": all(v["ok"] for k, v in res.items() if k != "_input"), "arms": res}


def ct_authors(spec_id, label, seed):
    """The authors' own job function for one arm of an as-coded spec (code-path gate and duplicate check)."""
    for lab, fam, sd, settle in _arms(spec_id):
        if lab != label:
            continue
        tag = f"{spec_id}:{label}"
        if fam == "e71":
            r = E71._run_dev_job((tag, seed, sd))
        elif fam == "e72a":
            r = E72A._run_dev_job((tag, seed, sd))
        elif fam == "e73a_stp":
            r = E73A._run_stp_ei_job((tag, seed, sd))
        else:
            raise KeyError(fam)
        return {"ok": "failed" not in r, "family": fam, "record": r}
    raise KeyError(label)


def ct_iso73(seed, grid_name):
    """E73A._iso_diag_job without swaps (the exp73a code path of the unstructured-input arms)."""
    g = GRIDS[grid_name]
    cfg = {} if grid_name == "G25" else dict(UNIF_CFG)
    r = E73A._iso_diag_job((grid_name, g.tolist(), cfg, seed, False, N_BOUTS))
    return {"ok": "failed" not in r, "record": r}


def ct_null_settle(seed, spec_id, label):
    """N4: the settling path with 0 bouts equals the arm as coded, bit for bit, over the whole trajectory."""
    for lab, fam, sd, settle in _arms(spec_id):
        if lab != label:
            continue
        r0, a0, _ = develop_one(label, fam, sd, 0, seed)
        r1, a1, _ = develop_one(label, fam, sd, False, seed)
        r0x = {k: r0[k] for k in ("adult", "traj", "w_sel_traj", "theta_at_clip_traj")}
        r1x = {k: r1[k] for k in ("adult", "traj", "w_sel_traj", "theta_at_clip_traj")}
        same = jround(r0x) == jround(r1x) and all(np.array_equal(a0[k], a1[k]) for k in a0)
        same &= jround(r0["x"]["thr"]) == jround(r1["x"]["thr"]) and r0["x"]["ee_alive"] == r1["x"]["ee_alive"]
        st = r0["x"].get("settle", {})
        return {"ok": bool(same and st.get("N5_W_ff_unchanged") and st.get("N6_rng_unchanged")), "settle_K": st.get("K")}
    raise KeyError(label)


def ct_null_scale(seed, spec_id, label):
    """N7: with kappa_prune = 1 the scaled code path equals the unscaled job of the authors' function, bit for bit."""
    for lab, fam, sd, settle in _arms(spec_id):
        if lab != label:
            continue
        sd1 = copy.deepcopy(sd)
        base = NetworkConfig(**{k: v for k, v in sd.get("cfg", {}).items() if k != "prune_base_fraction"})
        cfg_unscaled = {k: v for k, v in sd["cfg"].items() if k != "prune_base_fraction"}
        sd1["cfg"] = dict(cfg_unscaled, prune_base_fraction=float(base.prune_base_fraction) * 1.0)
        sd0 = copy.deepcopy(sd)
        sd0["cfg"] = cfg_unscaled
        r1, a1, _ = develop_one(label, fam, sd1, False, seed)
        if fam == "e71":
            ra = E71._run_dev_job(("n7", seed, sd0))
            ok, diff = same_fields(to_e71(r1, "n7"), ra)
        else:
            ra = E72A._run_dev_job(("n7", seed, sd0))
            ok, diff = same_fields(to_e72a(r1, "n7", sd["arm"]), ra)
        return {"ok": bool(ok), "diff": diff, "kappa_used": 1.0,
                "alive_share_typ_scaled_note": "see the spec's typ records"}
    raise KeyError(label)


CHECK_TASKS = {"repro": ct_repro, "n10": ct_n10, "authors": ct_authors, "iso73": ct_iso73,
               "n4": ct_null_settle, "n7": ct_null_scale}


def block1_tasks(seeds20) -> list:
    s0, s1 = int(seeds20[0]), int(seeds20[1])
    t = [("repro", {"seed": s}) for s in CHECK_SEEDS]
    t += [("n10", {"seed": s}) for s in (s0, s1)]
    for spec in AS_CODED:
        for lab, fam, sd, settle in _arms(spec):
            t.append(("authors", {"spec_id": spec, "label": lab, "seed": s0}))
    # duplicate checks on the second D20 seed (the first is covered above)
    for spec in ("homeo.fast2x", "homeo.fast2x.e72a", "homeo.fast2x.e73a", "iso.g25"):
        for lab, fam, sd, settle in _arms(spec):
            if spec == "homeo.fast2x.e72a" or spec == "homeo.fast2x.e73a":
                t.append(("authors", {"spec_id": spec, "label": lab, "seed": s0}))
            t.append(("authors", {"spec_id": spec, "label": lab, "seed": s1}))
    t += [("iso73", {"seed": s, "grid_name": "G25"}) for s in (s0, s1)]
    for spec, labs in (("iso.g25.settled", None), ("split.g25.settled", None),
                       ("unif.settled", ("typ_settled", "post_only_dose_settled")),
                       ("iso.u60.settled", ("post_only_dose_settled",))):
        for lab, fam, sd, settle in _arms(spec):
            if labs is None or lab in labs:
                t.append(("n4", {"seed": CHECK_SEEDS[0], "spec_id": spec, "label": lab}))
    for spec, labs in (("unif", ("typ", "clock45")), ("iso.u60", ("typ", "post_only_dose")),
                       ("pcp.p60", ("typ", "lag45")), ("pcp.p60.stdp05", ("typ",))):
        for lab in labs:
            t.append(("n7", {"seed": CHECK_SEEDS[0], "spec_id": spec, "label": lab}))
    # de-duplicate, keep order
    seen, out = set(), []
    for name, p in t:
        k = (name, json.dumps(p, sort_keys=True))
        if k not in seen:
            seen.add(k)
            out.append((name, p))
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# driver
# ----------------------------------------------------------------------------------------------------------------- #
def log(msg: str):
    print(f"[exp74 {utc()}] {msg}", flush=True)


def claim(block: str, set_name: str) -> bool:
    os.makedirs(CLAIMS, exist_ok=True)
    p = os.path.join(CLAIMS, f"{block}.{set_name}")
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o664)
    except FileExistsError:
        return open(p).read().startswith(f"claimed by {ROLE} ")
    with os.fdopen(fd, "w") as fh:
        fh.write(f"claimed by {ROLE} at {utc()}\n")
    return True


def set_seeds(set_name: str) -> list:
    decl = [int(s) for s in json.load(open(DECLARED_JSON))["seeds"]]
    if set_name == "D20":
        return decl[:20]
    if set_name == "D40":
        return decl
    if set_name == "F20":
        import exp74_fresh_seeds as FS
        if not os.path.exists(SEED_RECORD):
            sys.exit("REFUSED: results/exp75_fresh_seeds.json (the Phase 2 seed record) is missing")
        ok, mine, P = FS.check_record(SEED_RECORD)
        if not ok or not FS.self_test(verbose=False):
            sys.exit("REFUSED: the F20 seeds in the record do not equal the seeds derived from its beacon value")
        return mine
    raise KeyError(set_name)


def prepare_context(out_root: str, smoke: bool, result_mode: bool):
    _CTX["out_root"] = out_root
    _CTX["smoke"] = smoke
    st = {"role": ROLE}
    if result_mode:
        st.update(plan_gate())
        st.update(lock_gate())
        st.update(git_stamps())
        st["inputs"] = input_stamps()
    else:
        st.update({"plan_sha256": "code-test", "amendments_sha256": "code-test", "lock_sha256": "code-test",
                   "libs": lib_versions()})
    st["scripts"] = script_stamps()
    st["n_workers"] = N_WORKERS
    st["kappa_prune"] = KAPPA
    st["kappa_stdp_U60"] = K_STDP_U60
    st["iso_rate_hz"] = ISO_RATE
    _CTX["stamps"] = st
    _CTX["declared_records"] = json.load(open(DECLARED_JSON))["records"]
    _CTX["x_records"] = json.load(open(X_JSON))["records"]
    _CTX["fingerprint"] = fingerprint()
    # compile the kernels once in the parent so that the workers inherit them
    net, f, g, nb = build_core("typ", TEST_SEED)
    net.run_epoch(20.0, n_bouts=1, learn=False)


def pool_map_ordered(fn, tasks, n_workers, on_done=None, deadline=None):
    """Submit tasks in order, at most n_workers + 1 in flight; stop submitting after the deadline."""
    results, pending, it = [], [], iter(tasks)
    not_run = []
    with mp.get_context("fork").Pool(n_workers) as pool:
        done_all = False
        while not done_all or pending:
            while not done_all and len(pending) < n_workers + 1:
                try:
                    t = next(it)
                except StopIteration:
                    done_all = True
                    break
                if deadline is not None and time.time() > deadline:
                    not_run.append(t)
                    continue
                pending.append((t, pool.apply_async(fn, (t,))))
            still = []
            for t, ar in pending:
                if ar.ready():
                    r = ar.get()
                    results.append((t, r))
                    if on_done:
                        on_done(t, r)
                else:
                    still.append((t, ar))
            pending = still
            if pending:
                time.sleep(0.5)
    return results, not_run


def write_check_file(set_name, name, obj) -> str:
    d = os.path.join(out_dir(set_name), "_checks")
    return write_new(os.path.join(d, f"{name}.json"), json.dumps(_san(obj), allow_nan=False).encode())


def block1_dispatch(t):
    """Block 1 runs check tasks and first-seed exp74 jobs through one ordered pool."""
    if t[0] == "check":
        return check_job((t[1], t[2]))
    return run_spec_seed(t[1:])


def run_block1(set_name, seeds20, deadline) -> dict:
    """Gates and null checks; also the first-seed exp74 jobs of every as-coded spec (reused later)."""
    t0 = time.time()
    start = utc()
    s0 = int(seeds20[0])
    tasks = [("check", n, p) for n, p in block1_tasks(seeds20)]
    tasks += [("job", spec, s0, "D40" if spec == "dose15" else set_name, 1) for spec in AS_CODED]
    log(f"block 1: {len(tasks)} tasks (checks, authors' job functions, first-seed exp74 jobs)")
    res, _ = pool_map_ordered(block1_dispatch, tasks, N_WORKERS)
    checks = [r for t, r in res if t[0] == "check"]
    jres = [r for t, r in res if t[0] == "job"]
    raw = {"start_utc": start, "end_utc": utc(), "checks": checks, "first_seed_jobs": jres,
           "stamps_scripts": script_stamps(), "stamps": _CTX["stamps"], "wall_s": time.time() - t0}
    write_check_file(set_name, "block1_raw", raw)
    gates = evaluate_block1(set_name, seeds20, checks)
    out = dict(raw, gates=gates, wall_s=time.time() - t0, end_utc=utc())
    write_check_file(set_name, "block1", out)
    log(f"block 1 done in {time.time() - t0:.0f} s; gates: " + json.dumps(_san(gates["summary"])))
    return gates


def job_candidates(set_name, spec_id, seed) -> list:
    d, js, nz = job_paths(set_name, spec_id, seed)
    stem = f"seed{seed}"
    return sorted((c for c in glob.glob(os.path.join(d, stem + "*.json"))
                   if os.path.basename(c)[len(stem):len(stem) + 1] == "."), key=os.path.getmtime)


def load_job(set_name, spec_id, seed, current_scripts: bool = False):
    """The newest job file of (spec, seed) that passes the content check, and its arrays."""
    good = [dd for dd in (_valid_job_file(c, current_scripts) for c in job_candidates(set_name, spec_id, seed))
            if dd is not None]
    if not good:
        return None, None
    dd = good[-1]
    znm = os.path.join(out_dir(set_name), spec_id, dd.get("npz_file", "")) if dd.get("npz_file") else None
    z = np.load(znm) if znm and os.path.exists(znm) else None
    return dd, z


def evaluate_block1(set_name, seeds20, checks) -> dict:
    s0, s1 = int(seeds20[0]), int(seeds20[1])
    by = {}
    for c in checks:
        by.setdefault(c["name"], []).append(c)
    g = {"REPRO": all(c.get("ok") for c in by.get("repro", [])) and len(by.get("repro", [])) == 2,
         "N10": all(c.get("ok") for c in by.get("n10", [])) and len(by.get("n10", [])) == 2,
         "N4": {f"{c['payload']['spec_id']}:{c['payload']['label']}": bool(c.get("ok")) for c in by.get("n4", [])},
         "N7": {f"{c['payload']['spec_id']}:{c['payload']['label']}": bool(c.get("ok")) for c in by.get("n7", [])}}
    # code-path gates (first D20 seed)
    auth = {(c["payload"]["spec_id"], c["payload"]["label"], c["payload"]["seed"]): c for c in by.get("authors", [])}
    cp = {}
    for spec in AS_CODED:
        set_j = "D40" if spec == "dose15" else set_name
        dd, z = load_job(set_j, spec, s0, current_scripts=True)
        res = {}
        for lab, fam, sd, settle in _arms(spec):
            a = auth.get((spec, lab, s0))
            if dd is None or a is None or not a.get("ok"):
                res[lab] = {"ok": False, "why": "missing or failed job"}
                continue
            mine = dd["records"][lab]
            ar = a["record"]
            if fam == "e71":
                ok, diff = same_fields(to_e71(mine, ar["tag"]), ar)
            elif fam == "e72a":
                ok, diff = same_fields(to_e72a(mine, ar["tag"], sd["arm"]), ar)
            else:
                ok, diff = same_fields(to_e73a_stp(mine, ar["tag"], sd["arm"]), ar)
            res[lab] = {"ok": bool(ok), "diff": diff}
        cp[spec] = {"ok": all(v["ok"] for v in res.values()), "arms": res}
    g["code_path"] = cp
    # duplicates (the archived code paths of the 20-bout baseline and of the unstructured-input arms)
    dup = {}
    for s in (s0, s1):
        for b in B4:
            r71 = auth.get(("homeo.fast2x", b, s), {}).get("record")
            r72 = auth.get(("homeo.fast2x.e72a", b, s), {}).get("record")
            r73 = auth.get(("homeo.fast2x.e73a", b, s), {}).get("record")
            if not (r71 and r72 and r73):
                dup[f"fast2x:{b}:{s}"] = {"ok": False, "why": "missing"}
                continue
            common = lambda r: jround({"adult": {k: r["adult"][k] for k in ("mean_selectivity", "ei_ratio", "rateE")},
                                       "pre_rateE": r["pre_rateE"], "pre_rateI": r["pre_rateI"]})
            t71 = jround({"traj_sel": r71["traj_sel"], "traj_rateE": r71["traj_rateE"]})
            t72 = jround({"traj_sel": r72["traj_sel"], "traj_rateE": r72["traj_rateE"]})
            dup[f"fast2x:{b}:{s}"] = {"e71_eq_e72a": common(r71) == common(r72) and t71 == t72,
                                      "e72a_eq_e73a": common(r72) == common(r73),
                                      "max_abs_adult_diff_e71_e72a": max(abs(r71["adult"][k] - r72["adult"][k]) for k in
                                                                         ("mean_selectivity", "ei_ratio", "rateE"))}
    isoc = {c["payload"]["seed"]: c for c in by.get("iso73", [])}
    for s in (s0, s1):
        c73 = isoc.get(s)
        for a in E73A.ISO_ARMS:
            r72 = auth.get(("iso.g25", a, s), {}).get("record")
            if not (c73 and c73.get("ok") and r72):
                dup[f"iso:{a}:{s}"] = {"ok": False, "why": "missing"}
                continue
            r73 = c73["record"]["arms"][a]
            same = (r73["adult_selectivity"] == r72["adult"]["mean_selectivity"] and
                    r73["adult_rateE"] == r72["adult"]["rateE"] and
                    jround(r73["traj_sel"]) == jround(r72["traj_sel"]) and
                    jround(r73["traj_rateE"]) == jround(r72["traj_rateE"]))
            dup[f"iso:{a}:{s}"] = {"e72a_eq_e73a": bool(same)}
            if s == s0:
                dd, z = load_job(set_name, "iso.g25", s0, current_scripts=True)
                if dd is not None:
                    mine = to_e73a_iso(dd["records"][a])
                    keys = ("adult_selectivity", "adult_rateE", "adult_ei_ratio", "pre_mean_rateE", "pre_max_rateE",
                            "pre_mean_ei", "traj_sel", "traj_rateE")
                    dup[f"iso:{a}:{s}"]["exp74_eq_e73a"] = jround({k: mine[k] for k in keys}) == jround(
                        {k: r73[k] for k in keys})
    g["duplicates"] = dup
    fast_differs = any(not v.get("e71_eq_e72a", False) for k, v in dup.items() if k.startswith("fast2x"))
    f7273_differs = any(not v.get("e72a_eq_e73a", False) for k, v in dup.items() if k.startswith("fast2x"))
    iso_differs = any(not v.get("e72a_eq_e73a", False) for k, v in dup.items() if k.startswith("iso"))
    g["extra_versions"] = (["homeo.fast2x.e72a"] if fast_differs else []) + (["homeo.fast2x.e73a"] if f7273_differs else [])
    g["iso_versions_differ"] = iso_differs
    g["summary"] = {"REPRO": g["REPRO"], "N10": g["N10"], "N4_all": all(g["N4"].values()),
                    "N7_all": all(g["N7"].values()),
                    "code_path_failed": [k for k, v in cp.items() if not v["ok"]],
                    "extra_versions": g["extra_versions"], "iso_versions_differ": iso_differs}
    return g


def blocked_specs(gates) -> set:
    """Specs that a failed gate stops (PLAN.md section 5, 'After a failed gate')."""
    out = set(gates["summary"]["code_path_failed"])
    for k, ok in gates["N4"].items():
        if not ok:
            out.add(k.split(":")[0])
    for k, ok in gates["N7"].items():
        if not ok:
            sp = k.split(":")[0]
            out |= {sp, sp + ".settled"} | ({"swap.u60", "iso.u60.settled"} if sp == "iso.u60" else set())
    return out


def run_set(set_name: str):
    if set_name not in ("D20", "F20"):
        sys.exit("--set must be D20 or F20")
    seeds = set_seeds(set_name)
    seeds40 = set_seeds("D40")
    t_start = time.time()
    deadline = t_start + TIME_LIMIT_H * 3600.0
    guard0 = guard_hashes()
    log(f"set {set_name}: {len(seeds)} seeds; plan {_CTX['stamps']['plan_sha256'][:12]}...; workers {N_WORKERS}")
    write_check_file(set_name, "run_start", {"utc": utc(), "seeds": seeds, "stamps": _CTX["stamps"],
                                             "guard": guard0, "fingerprint_sha256":
                                             hashlib.sha256(_CTX["fingerprint"].encode()).hexdigest()})
    if set_name == "D20":
        g1 = os.path.join(out_dir(set_name), "_checks")
        prev = sorted(glob.glob(os.path.join(g1, "block1.json")) + glob.glob(os.path.join(g1, "block1.*.json")),
                      key=os.path.getmtime)
        gates = None
        for p in reversed(prev):
            d = json.load(open(p))
            if d.get("gates") and d["checks"] and all(
                    c.get("payload") is not None for c in d["checks"]) and d.get("stamps_scripts") == script_stamps():
                gates = d["gates"]
                break
        if gates is None:
            if not claim("exp74_b01", set_name):
                log("block 1 is claimed by another run; it is not run here")
                return
            gates = run_block1(set_name, seeds, deadline)
        if not (gates["REPRO"] and gates["N10"]):
            log("STOPPED: REPRO or N10 failed; no block runs (PLAN.md section 5, R7)")
            return
        if _CTX.get("block1_only"):
            log("block 1 only: stopping here")
            return
        blocked = blocked_specs(gates)
        extra = gates["extra_versions"]
    else:
        log("F20: checks REPRO (seeds 1 and 2), N4 and N7 (check seed 1); then core")
        ft = [(n, p) for n, p in block1_tasks([TEST_SEED, TEST_SEED - 1]) if n in ("repro", "n4", "n7")]
        res, _ = pool_map_ordered(check_job, ft, N_WORKERS)
        write_check_file(set_name, "checks_F20", {"utc": utc(), "checks": [r for _, r in res],
                                                  "stamps_scripts": script_stamps()})
        if not all(r.get("ok") for t, r in res if t[0] == "repro"):
            log("STOPPED: REPRO failed on F20")
            return
        blocked = set()
        for t, r in res:
            if t[0] in ("n4", "n7") and not r.get("ok"):
                blocked |= blocked_specs({"summary": {"code_path_failed": []},
                                          "N4": {f"{t[1]['spec_id']}:{t[1]['label']}": False} if t[0] == "n4" else {},
                                          "N7": {f"{t[1]['spec_id']}:{t[1]['label']}": False} if t[0] == "n7" else {}})
        extra = [s for s in ("homeo.fast2x.e72a", "homeo.fast2x.e73a") if d20_has(s)]
    blocks = [(1.5, ["core"])] if set_name == "F20" else []
    for b, specs in BLOCKS:
        sp = [s for s in specs if not (set_name == "F20" and s == "unif.unscaled")]
        if b == 8:
            sp = sp + extra
        blocks.append((b, sp))
    measured = {"units": 0.0, "secs": 0.0}
    not_run_all = []
    for b, specs in blocks:
        bname = f"exp74_b{int(b):02d}" if b != 1.5 else "exp74_core"
        if time.time() > deadline:
            not_run_all.append({"block": bname, "specs": specs, "why": "computing time (8-hour limit)"})
            continue
        if not claim(bname, set_name):
            log(f"{bname}: claimed by another run; skipped here")
            not_run_all.append({"block": bname, "specs": specs, "why": "claimed by another run"})
            continue
        tb = time.time()
        tasks = []
        for s in specs:
            if s in blocked:
                log(f"{bname}: {s} not run: a gate failed (PLAN.md section 5)")
                not_run_all.append({"block": bname, "specs": [s], "why": "gate failed"})
                continue
            if s == "dose15":
                ss = seeds40 if set_name == "D20" else seeds
                tasks += [(s, x, "D40" if set_name == "D20" else set_name, 1) for x in ss]
            elif s == "clamp.bistab":
                tasks += [(s, x, set_name, 1) for x in seeds[:4]]
            else:
                tasks += [(s, x, set_name, 1) for x in seeds]
        tasks.sort(key=lambda t: -spec_units(t[0]))           # longest jobs first (shorter tail); order of blocks kept
        units = sum(spec_units(t[0]) for t in tasks)
        tb_utc = utc()
        log(f"{bname}: {len(tasks)} jobs, about {units:.0f} u")
        res, not_run = pool_map_ordered(run_spec_seed, tasks, N_WORKERS, deadline=deadline)
        failed = [t for t, r in res if r["status"] == "failed"]
        if failed:                                   # one rerun from identical inputs (declaration section 11)
            log(f"{bname}: {len(failed)} failed jobs; rerun once")
            res2, nr2 = pool_map_ordered(run_spec_seed, [(t[0], t[1], t[2], 2) for t in failed], N_WORKERS)
            res += res2
            not_run += nr2
        dt = time.time() - tb
        ran_units = sum(spec_units(t[0]) for t, r in res if r["status"] != "reused")
        measured["units"] += ran_units
        measured["secs"] += dt
        summary = {"block": bname, "specs": specs, "n_jobs": len(tasks), "units_est": units,
                   "status_counts": {k: sum(1 for _, r in res if r["status"] == k) for k in ("ok", "reused", "failed")},
                   "failed_after_rerun": [[t[0], t[1]] for t, r in res if r["status"] == "failed" and t[3] == 2],
                   "not_run": [[t[0], t[1]] for t in not_run], "wall_s": dt, "start_utc": tb_utc, "end_utc": utc(),
                   "n_workers": N_WORKERS, "role": ROLE}
        write_check_file(set_name, f"{bname}_summary", summary)
        if not_run:
            not_run_all.append({"block": bname, "specs": sorted({t[0] for t in not_run}), "why": "computing time"})
        s_per_u = measured["secs"] * N_WORKERS / max(measured["units"], 1e-9)
        remaining = sum(spec_units(s) * (len(seeds40) if s == "dose15" and set_name == "D20" else
                                         4 if s == "clamp.bistab" else len(seeds))
                        for bb, ss in blocks if bb > b for s in ss)
        log(f"{bname}: done in {dt:.0f} s; measured {s_per_u:.1f} s per u per worker; remaining about "
            f"{remaining:.0f} u, projected end {time.strftime('%H:%M UTC', time.gmtime(time.time() + remaining * s_per_u / N_WORKERS))}")
        if guard_hashes() != guard0:
            log("STOPPED: a results file exp70* to exp73* changed during the run (PLAN.md 4.6)")
            break
    write_check_file(set_name, "run_end", {"utc": utc(), "not_run": not_run_all, "wall_s": time.time() - t_start,
                                           "guard_unchanged": guard_hashes() == guard0})
    log("verification pass")
    verify(set_name)


def d20_has(spec_id) -> bool:
    d = os.path.join(_CTX["out_root"], "exp74_raw_D20", spec_id)
    return os.path.isdir(d) and bool(glob.glob(os.path.join(d, "seed*.json")))


# ----------------------------------------------------------------------------------------------------------------- #
# verification pass: cross-job checks, archive comparison, summary file
# ----------------------------------------------------------------------------------------------------------------- #
def numeric_leaves(o, prefix=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from numeric_leaves(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from numeric_leaves(v, f"{prefix}[{i}]")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield prefix, float(o)


def compare_nested(mine, arch) -> dict:
    a = dict(numeric_leaves(jround(mine)))
    b = dict(numeric_leaves(jround(arch)))
    common = sorted(set(a) & set(b))
    diffs = [abs(a[k] - b[k]) for k in common]
    worst = max(common, key=lambda k: abs(a[k] - b[k])) if common else None
    return {"n_compared": len(common), "n_leaves_archive": len(b), "n_leaves_rerun": len(a),
            "max_abs_diff": max(diffs) if diffs else None, "worst_key": worst,
            "n_nonzero": int(sum(1 for d in diffs if d != 0.0))}


def collect(set_name, spec_id, seeds):
    recs, files, stamps = {}, {}, set()
    for s in seeds:
        dd, z = load_job(set_name, spec_id, s)
        if dd is None:
            return None
        recs[s] = dd
        stamps.add(json.dumps(dd["stamps"]["scripts"], sort_keys=True))
    return recs if len(stamps) == 1 else None


def archive_compare(set_name, seeds) -> dict:
    """PLAN.md section 5 'Archive comparison, D20': each as-coded spec against its archived 20-seed values, each
    computed with the archived script's own summary function; a gate for exp71 control 2 and rounds 2 and 3."""
    out = {}
    if set_name != "D20":
        return out
    e71 = json.load(open(os.path.join(RESULTS, "exp71_revision_controls.json")))
    e72 = json.load(open(os.path.join(RESULTS, "exp72a_biophysics_controls.json")))
    e73 = json.load(open(os.path.join(RESULTS, "exp73a_biophysics_controls_r2.json")))
    decl = {(r["arm"], r["seed"]): r for r in _CTX["declared_records"]}
    sd = lambda a: np.array([decl[(a, s)]["adult"]["mean_selectivity"] for s in seeds], float)

    def bytag(spec, prefix, conv, labels=None, sset=None):
        J = collect(sset or set_name, spec, seeds)
        if J is None:
            return None
        bt = {}
        for lab, fam, sdict, settle in _arms(spec):
            if labels is not None and lab not in labels:
                continue
            for s in seeds:
                r = J[s]["records"][lab]
                tag = f"{prefix}{lab}"
                bt.setdefault(tag, {})[s] = conv(r, tag, sdict)
        return bt

    c71 = lambda r, tag, sdict: to_e71(r, tag)
    c72 = lambda r, tag, sdict: to_e72a(r, tag, sdict["arm"])
    c73 = lambda r, tag, sdict: to_e73a_stp(r, tag, sdict["arm"])
    # exp71 control 2: caps (gate)
    for spec, pref in (("caps.m585", "C2_cap585_"), ("caps.m650", "C2_cap650_")):
        bt = bytag(spec, pref, c71)
        if bt is None:
            out[spec] = {"status": "not available"}
            continue
        mine = E71.summarize_dev_group(bt, seeds, pref)
        c_clk = np.array([bt[f"{pref}clock45"][s]["adult"]["mean_selectivity"] for s in seeds])
        c_typ = np.array([bt[f"{pref}typ"][s]["adult"]["mean_selectivity"] for s in seeds])
        k = pref.rstrip("_")
        mine["C_cap_matched_typ"] = E71.boot(E71.ratio_sums_, c_typ - c_clk, sd("typ") - sd("clock45"), key=f"{k}_Ccap_matched")
        mine["C_cap_unmatched_typ"] = E71.boot(E71.ratio_sums_, sd("typ") - c_clk, sd("typ") - sd("clock45"), key=f"{k}_Ccap_raw")
        cmp = compare_nested(mine, e71["control2"]["caps"][k])
        out[spec] = dict(cmp, archive="exp71 control2.caps." + k, gate=True, passed=cmp["max_abs_diff"] == 0.0)
    # exp71 control 2: temporal splits (gate)
    bt = bytag("split.g25", "C2_split_", c71)
    if bt is not None:
        mine = {}
        s_typ, s_clk, s_dos = sd("typ"), sd("clock45"), sd("dose45")
        for sm in SPLIT5:
            t = f"C2_split_{sm}"
            arr_s = np.array([bt[t][s]["adult"]["mean_selectivity"] for s in seeds])
            arr_ei = np.array([bt[t][s]["adult"]["ei_ratio"] for s in seeds])
            mine[sm] = {"selectivity": E71.boot(E71.mean_, arr_s, key=f"{t}_sel"),
                        "ei_ratio": E71.boot(E71.mean_, arr_ei, key=f"{t}_ei"),
                        "deficit_vs_typ": E71.boot(E71.loss_, arr_s, s_typ, key=f"{t}_def"),
                        "share_of_full_clock45": E71.boot(E71.ratio_sums_, s_typ - arr_s, s_typ - s_clk, key=f"{t}_sh_clk"),
                        "share_of_full_dose45": E71.boot(E71.ratio_sums_, s_typ - arr_s, s_typ - s_dos, key=f"{t}_sh_dos"),
                        "pre_rateE_mean": np.mean([bt[t][s]["pre_rateE"] for s in seeds], axis=0).tolist(),
                        "pre_max_rateE_mean": float(np.mean([bt[t][s]["pre_max_rateE"] for s in seeds]))}
        cmp = compare_nested(mine, e71["control2"]["temporal_splits"])
        out["split.g25"] = dict(cmp, archive="exp71 control2.temporal_splits", gate=True, passed=cmp["max_abs_diff"] == 0.0)
    # exp71 round 2: caps at -60 mV and the uncapped clamp (gate)
    for spec, pref, ktag, akey in (("caps.pre60", "C1_pre_cap60_only_", "R2_pre60", "C1_pre_cap60_only"),
                                   ("caps.all60", "C1_all_cap60_only_", "R2_all60", "C1_all_cap60_only")):
        bt = bytag(spec, pref, c71, labels=("typ", "clock45", "dose45"))
        if bt is None:
            out[spec] = {"status": "not available"}
            continue
        mine = E71.summarize_dev_group(bt, seeds, pref)
        c_typ = np.array([bt[f"{pref}typ"][s]["adult"]["mean_selectivity"] for s in seeds])
        c_clk = np.array([bt[f"{pref}clock45"][s]["adult"]["mean_selectivity"] for s in seeds])
        c_dos = np.array([bt[f"{pref}dose45"][s]["adult"]["mean_selectivity"] for s in seeds])
        mine["C_cap_matched_typ"] = E71.boot(E71.ratio_sums_, c_typ - c_clk, sd("typ") - sd("clock45"), key=f"{ktag}_Ccap_m")
        mine["C_cap_unmatched_typ"] = E71.boot(E71.ratio_sums_, sd("typ") - c_clk, sd("typ") - sd("clock45"), key=f"{ktag}_Ccap_u")
        mine["D_M45_unclamped_ref"] = E71.boot(E71.loss_, sd("dose45"), sd("typ"), key=f"{ktag}_DM_ref")
        mine["D_M45_reduction_vs_unclamped"] = E71.boot(
            lambda du, tu, dc, tc: (1.0 - du.mean(1) / tu.mean(1)) - (1.0 - dc.mean(1) / tc.mean(1)),
            sd("dose45"), sd("typ"), c_dos, c_typ, key=f"{ktag}_DM_red")
        arch = {k: v for k, v in e71["round2"]["control1_decomp"][akey].items()
                if k not in ("control1b_D_M45_ref", "reduction_share_of_control1b")}
        cmp = compare_nested(mine, arch)
        out[spec] = dict(cmp, archive=f"exp71 round2.control1_decomp.{akey}", gate=True, passed=cmp["max_abs_diff"] == 0.0)
    bt = bytag("clamp.nocap.r02", "C1_clamp_nocap_", lambda r, tag, sdict: to_e71(r, tag))
    if bt is not None:
        mine = E71.summarize_dev_group(bt, seeds, "C1_clamp_nocap_")
        a = np.array([bt["C1_clamp_nocap_typ"][s]["adult"]["mean_selectivity"] for s in seeds])
        c = np.array([bt["C1_clamp_nocap_clock45"][s]["adult"]["mean_selectivity"] for s in seeds])
        mine["F_clamp"] = E71.boot(E71.ratio_sums_, a - c, sd("typ") - sd("clock45"), key="R2_C1_nocap_F_clamp")
        mine["clamp_check"] = E71._clamp_compliance_check(bt, seeds, "C1_clamp_nocap_",
                                                           ("typ", "clock45", "lag45", "dose45", "splitDT45"))
        cmp = compare_nested(mine, e71["round2"]["control1_decomp"]["C1_clamp_nocap"])
        out["clamp.nocap.r02"] = dict(cmp, archive="exp71 round2.control1_decomp.C1_clamp_nocap", gate=True,
                                      passed=cmp["max_abs_diff"] == 0.0)
    # exp71 round 2: the post-natal critical period with the log-ratio lag, standard grid (gate)
    bt = bytag("pcp.g25", "C3_postCP_", c71)
    if bt is not None:
        bt4 = {k: v for k, v in bt.items() if not k.endswith("dose45")}
        mine = E71.summarize_dev_group(bt4, seeds, "C3_postCP_")
        arch = {k: v for k, v in e71["round2"]["control3_dissection"]["C3_postCP_lagLR45_std_grid"].items()
                if k not in ("schedule_diagnostics", "max_abs_diff_vs_control3", "per_seed_adult_selectivity")}
        cmp = compare_nested(mine, arch)
        out["pcp.g25(round2)"] = dict(cmp, archive="exp71 round2.control3_dissection.C3_postCP_lagLR45_std_grid",
                                      gate=True, passed=cmp["max_abs_diff"] == 0.0)
        per_seed = e71["round2"]["control3_dissection"]["C3_postCP_lagLR45_std_grid"]["per_seed_adult_selectivity"]
        ps = {b: [bt[f"C3_postCP_{b}"][s]["adult"]["mean_selectivity"] for s in seeds] for b in per_seed}
        cps = compare_nested(ps, per_seed)
        out["pcp.g25(round2 per seed)"] = dict(cps, gate=True, passed=cps["max_abs_diff"] == 0.0)
        bt3 = {k: v for k, v in bt.items() if not k.endswith("lagLR45")}
        mine3 = E71.summarize_dev_group(bt3, seeds, "C3_postCP_")
        arch3 = {k: v for k, v in e71["control3"]["C3_postnatal_CP"].items() if k != "schedule_landmarks"}
        out["pcp.g25(control3)"] = dict(compare_nested(mine3, arch3), archive="exp71 control3.C3_postnatal_CP", gate=False)
    # reported (not gates): exp71 control 1, control 3
    for spec, pref, key in (("homeo.theta2x", "C1_theta2x_", "C1_theta2x"), ("homeo.homeo2x", "C1_homeo2x_", "C1_homeo2x"),
                            ("homeo.sub1x", "C1_sub1x_", "C1_sub1x"), ("homeo.fast2x", "C1_fast2x_", "C1_fast2x")):
        bt = bytag(spec, pref, c71)
        if bt is not None:
            out[spec] = dict(compare_nested(E71.summarize_dev_group(bt, seeds, pref), e71["control1"]["control_1a"][key]),
                             archive=f"exp71 control1.control_1a.{key}", gate=False)
    bt = bytag("clamp.cap60", "C1_clamp_", c71)
    if bt is not None:
        mine = E71.summarize_dev_group(bt, seeds, "C1_clamp_")
        a = np.array([bt["C1_clamp_typ"][s]["adult"]["mean_selectivity"] for s in seeds])
        c = np.array([bt["C1_clamp_clock45"][s]["adult"]["mean_selectivity"] for s in seeds])
        mine["F_clamp"] = E71.boot(E71.ratio_sums_, a - c, sd("typ") - sd("clock45"), key="C1_F_clamp")
        mine["clamp_check"] = E71._clamp_compliance_check(bt, seeds, "C1_clamp_",
                                                           ("typ", "clock45", "lag45", "dose45", "splitDT45"))
        arch = {k: v for k, v in e71["control1"]["control_1b"].items() if k != "uncapped_bistability_slow_theta"}
        out["clamp.cap60"] = dict(compare_nested(mine, arch), archive="exp71 control1.control_1b", gate=False)
    J = collect(set_name, "clamp.bistab", seeds[:4])
    if J is not None:
        raw = [J[s]["records"]["clock45"]["bistab"] for s in seeds[:4]]
        ages = list(raw[0].keys())
        mine = {a: {"E_gaba": float(raw[0][a]["E_gaba"]),
                    "mean_tail_min_hz": float(np.mean([r[a]["tail_min"] for r in raw])),
                    "mean_tail_max_hz": float(np.mean([r[a]["tail_max"] for r in raw])),
                    "mean_share_within_25pct": float(np.mean([r[a]["share_within_25pct"] for r in raw]))} for a in ages}
        out["clamp.bistab"] = dict(compare_nested(mine, e71["control1"]["control_1b"]["uncapped_bistability_slow_theta"]),
                                   archive="exp71 control1.control_1b.uncapped_bistability_slow_theta", gate=False)
    bt = bytag("early24", "C3_earlyS_", c71)
    if bt is not None:
        out["early24"] = dict(compare_nested(E71.summarize_dev_group(bt, seeds, "C3_earlyS_"),
                                             e71["control3"]["C3_early_sensory"]), archive="exp71 control3.C3_early_sensory",
                              gate=False)
    seeds40 = set_seeds("D40")
    J = collect("D40", "dose15", seeds40)
    if J is not None:
        d15 = np.array([J[s]["records"]["dose15"]["adult"]["mean_selectivity"] for s in seeds40])
        d40 = lambda a: np.array([decl[(a, s)]["adult"]["mean_selectivity"] for s in seeds40], float)
        mine = {"selectivity_typ": E71.boot(E71.mean_, d40("typ"), key="d15_typ"),
                "selectivity_clock15": E71.boot(E71.mean_, d40("clock15"), key="d15_clk"),
                "selectivity_lag15": E71.boot(E71.mean_, d40("lag15"), key="d15_lag"),
                "selectivity_dose15": E71.boot(E71.mean_, d15, key="d15_dos"),
                "deficit_clock15": E71.boot(E71.loss_, d40("clock15"), d40("typ"), key="d15_D"),
                "D_M15": E71.boot(E71.loss_, d15, d40("typ"), key="d15_DM"),
                "F15_lag": E71.boot(E71.ratio_sums_, d40("typ") - d40("lag15"), d40("typ") - d40("clock15"), key="d15_F"),
                "chloride_share_15": E71.boot(E71.ratio_sums_, d40("typ") - d15, d40("typ") - d40("clock15"), key="d15_ch")}
        out["dose15"] = dict(compare_nested(mine, e71["control3"]["dose15_40seeds"]),
                             archive="exp71 control3.dose15_40seeds", gate=False)
    # reported: exp72a R1-B, R1-A (4 arms), R1-C; exp73a iso, stp_inh
    bt = bytag("iso.g25", "R1B_grid_", c72)
    if bt is not None:
        out["iso.g25(exp72a)"] = dict(compare_nested(E72A.summarize_group(bt, seeds, "R1B_grid_", E72A.R1B_ARMS),
                                                     e72["control_r1b"]["GRID"]["summary"]),
                                      archive="exp72a control_r1b.GRID.summary", gate=False)
        J = collect(set_name, "iso.g25", seeds)
        typ_ad = np.array([to_e73a_iso(J[s]["records"]["typ"])["adult_selectivity"] for s in seeds])
        mine = {}
        for a in E73A.ISO_ARMS:
            ad = np.array([to_e73a_iso(J[s]["records"][a])["adult_selectivity"] for s in seeds])
            mine[a] = {"adult_selectivity": E73A.boot(E72A.mean_, ad, key=f"iso_{a}_sel"),
                       "deficit_vs_typ": E73A.boot(E72A.loss_, ad, typ_ad, key=f"iso_{a}_def")}
        arch = {a: {k: e73["r2_iso_diagnostic"]["GRID"]["arms"][a][k] for k in ("adult_selectivity", "deficit_vs_typ")}
                for a in E73A.ISO_ARMS}
        out["iso.g25(exp73a)"] = dict(compare_nested(mine, arch), archive="exp73a r2_iso_diagnostic.GRID.arms", gate=False)
    bt = bytag("unif.unscaled", "R1A_", c72)
    if bt is not None:
        mine = E72A.summarize_group(bt, seeds, "R1A_", B4)
        arch = {"arms": {a: e72["control_r1a"]["summary"]["arms"][a] for a in B4}}
        for k in ("deficit_clock45", "F_lag45", "R_lag45", "D_M45"):
            arch[k] = e72["control_r1a"]["summary"][k]
        out["unif.unscaled"] = dict(compare_nested(mine, arch), archive="exp72a control_r1a.summary (4 of 14 arms)",
                                    gate=False, note="the archived arm-level ratios used all 14 arms; only common "
                                                     "fields are compared")
    for spec, v in (("stp.eeff", "STP_ee_ff_fast2x"), ("stp.ee", "STP_ee_only_fast2x")):
        bt = bytag(spec, f"{v}_", c72)
        if bt is not None:
            arch = {k: x for k, x in e72["control_r1c"]["variants"][v].items() if k not in ("stp_cfg", "scale_rec", "scale_ff")}
            out[spec] = dict(compare_nested(E72A.summarize_group(bt, seeds, f"{v}_", B4), arch),
                             archive=f"exp72a control_r1c.variants.{v}", gate=False)
    for spec, v in (("stp.eeie", "STP_ee_ie_fast2x"), ("stp.eeffie", "STP_ee_ff_ie_fast2x")):
        bt = bytag(spec, f"{v}_", c73)
        if bt is not None:
            arch = {k: x for k, x in e73["r2_stp_inh"]["variants"][v].items()
                    if k not in ("stp_cfg", "scale_rec", "scale_ff", "scale_inh")}
            out[spec] = dict(compare_nested(E73A._summarize_group(bt, seeds, f"{v}_", B4), arch),
                             archive=f"exp73a r2_stp_inh.variants.{v}", gate=False)
    # the 20-bout baseline against exp72a's 5-seed benchmark and exp73a's 20-seed baseline
    for spec, conv, arch, sub, nseed in (
            ("homeo.fast2x.e72a", c72, e72["control_r1c"]["noSTP_fast2x_osc_bench"], "noSTP_fast2x_", 5),
            ("homeo.fast2x.e73a", c73, e73["r2_stp_inh"]["variants"]["noSTP_20bout_fast2x"], "noSTP_20bout_fast2x_", 20)):
        if not d20_has(spec):
            continue
        bt = bytag(spec, sub, conv)
        if bt is None:
            continue
        sseeds = seeds[:nseed]
        try:
            summ = (E72A.summarize_group(bt, sseeds, sub, B4) if nseed == 5 else E73A._summarize_group(bt, sseeds, sub, B4))
            arch2 = {k: x for k, x in arch.items() if k not in ("stp_cfg",)}
            out[f"{spec}(vs {sub.rstrip('_')})"] = dict(compare_nested(summ, arch2), gate=False)
        except Exception:
            out[f"{spec}(vs {sub.rstrip('_')})"] = {"status": "comparison failed", "error": traceback.format_exc()[-300:]}
    return out


def verify(set_name: str) -> dict:
    seeds = set_seeds(set_name)
    t0 = time.time()
    specs = [s for _, ss in BLOCKS for s in ss] + [s for s in ("homeo.fast2x.e72a", "homeo.fast2x.e73a")
                                                   if d20_has(s)]
    if set_name == "F20":
        specs = ["core"] + [s for s in specs if s != "unif.unscaled"]
    jobs, checks = {}, {"N1": {}, "N2": {}, "N2b": {}, "N3": {}, "N4N5N6_in_job": {}, "N8": {}, "N9": {}, "TIE": {},
                        "n4_gate": {}, "failed_jobs": [], "missing": {}}
    iso_ref = {"swap.g25": "iso.g25", "swap.u60": "iso.u60"}
    for spec in specs:
        sset = "D40" if (spec == "dose15" and set_name == "D20") else set_name
        ss = set_seeds("D40") if sset == "D40" else (seeds[:4] if spec == "clamp.bistab" else seeds)
        got, miss = {}, []
        for s in ss:
            for c in job_candidates(sset, spec, s):
                try:
                    if json.load(open(c)).get("failed"):
                        checks["failed_jobs"].append(os.path.relpath(c, _CTX["out_root"]))
                except Exception:
                    checks["failed_jobs"].append(os.path.relpath(c, _CTX["out_root"]) + " (unreadable)")
            dd, z = load_job(sset, spec, s)
            if dd is None:
                miss.append(s)
                continue
            got[s] = dd
            for lab, r in dd["records"].items():
                if "x" not in r:
                    continue
                key = f"{spec}:{lab}:{s}"
                if not r["x"]["N8"]["ok"]:
                    checks["N8"][key] = False
                tie = r["x"]["TIE"]
                if not (tie["pre_ok"] and tie["post_ok"]):
                    checks["TIE"][key] = tie
                n9 = all(k in r for k in N9_FIELDS) and all(k in r["x"] for k in N9_X_FIELDS)
                if not n9:
                    checks["N9"][key] = False
                st = r["x"].get("settle")
                if st and not (st["N5_W_ff_unchanged"] and st["N6_rng_unchanged"]):
                    checks["N4N5N6_in_job"][key] = st
            if spec in SWAP_SPECS:
                checks["N1"][f"{spec}:{s}"] = dd["swap"]["N1"]["ok"]
                checks["N2"][f"{spec}:{s}"] = dd["swap"]["N2"]["ok"]
                checks["N3"][f"{spec}:{s}"] = dd["swap"]["N3_rec_identical"]
                ref, _ = load_job(set_name, iso_ref[spec], s)
                if ref is None:
                    checks["N2b"][f"{spec}:{s}"] = "reference not available"
                else:
                    ok = all(jround({k: dd["records"][a][k] for k in ("adult", "traj", "w_sel_traj",
                                                                      "theta_at_clip_traj")}) ==
                             jround({k: ref["records"][a][k] for k in ("adult", "traj", "w_sel_traj",
                                                                       "theta_at_clip_traj")})
                             for a in ("post_only_dose", "dose45"))
                    checks["N2b"][f"{spec}:{s}"] = bool(ok)
            if spec == "n4.cap505" and "n4_gate" in dd:
                checks["n4_gate"][str(s)] = all(v["ok"] for k, v in dd["n4_gate"].items() if k != "_input_sha256")
        if miss:
            checks["missing"][spec] = miss
        jobs[spec] = {"set": sset, "n_seeds_present": len(got), "n_seeds_planned": len(ss),
                      "files": {str(s): dd["_file"] for s, dd in got.items()}}
    arch = archive_compare(set_name, seeds)
    summ = {}
    for k in ("N1", "N2", "N2b"):
        summ[k + "_all_pass"] = bool(checks[k]) and all(v is True for v in checks[k].values())
    summ["N3_rec_identical_all"] = bool(checks["N3"]) and all(checks["N3"].values())
    for k in ("N8", "N9", "TIE", "N4N5N6_in_job"):
        summ[k + "_failures"] = len(checks[k])
    summ["missing"] = checks["missing"]
    summ["n4_gate_all"] = all(checks["n4_gate"].values()) if checks["n4_gate"] else None
    summ["archive_gates"] = {k: v.get("passed") for k, v in arch.items() if v.get("gate")}
    out = {"experiment": "exp74_part1_reruns", "set": set_name, "seeds": seeds, "utc": utc(),
           "stamps": dict(_CTX["stamps"], scripts=script_stamps()), "specs": jobs, "checks": checks,
           "archive_comparison": arch, "summary": summ, "wall_s": time.time() - t0}
    b1 = sorted(glob.glob(os.path.join(out_dir(set_name), "_checks", "block1.*json")) +
                glob.glob(os.path.join(out_dir(set_name), "_checks", "block1.json")), key=os.path.getmtime)
    b1 = [f for f in b1 if json.load(open(f)).get("gates")]
    if b1:
        out["block1_file"] = os.path.relpath(b1[-1], _CTX["out_root"])
        out["block1_gates"] = json.load(open(b1[-1])).get("gates")
    p = write_new(os.path.join(_CTX["out_root"], f"exp74_part1_reruns_{set_name}.json"),
                  json.dumps(_san(out), allow_nan=False).encode())
    log(f"verification written to {os.path.relpath(p, ROOT)}; summary {json.dumps(_san(summ))[:600]}")
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# code tests: smoke and mutation tests (scratch only; no value printed)
# ----------------------------------------------------------------------------------------------------------------- #
def smoke():
    t0 = time.time()
    specs = ["core"] + [s for _, ss in BLOCKS for s in ss] + ["homeo.fast2x.e72a", "homeo.fast2x.e73a"]
    tasks = [(s, TEST_SEED, "SMOKE", 1) for s in specs]
    res, _ = pool_map_ordered(run_spec_seed, tasks, N_WORKERS)
    bad = [(t[0], r["error"]) for t, r in res if r["status"] != "ok"]
    walls = {t[0]: round(r["wall_s"], 1) for t, r in res}
    # in-job checks on the smoke outputs
    flags = []
    for t, r in res:
        if r["status"] != "ok":
            continue
        d = json.load(open(os.path.join(_CTX["out_root"], r["file"])))
        for lab, rec in d["records"].items():
            if "x" in rec:
                if not rec["x"]["N8"]["ok"]:
                    flags.append(f"N8 {t[0]}:{lab}")
                if not (rec["x"]["TIE"]["pre_ok"] and rec["x"]["TIE"]["post_ok"]):
                    flags.append(f"TIE {t[0]}:{lab}")
                st = rec["x"].get("settle")
                if st and not (st["N5_W_ff_unchanged"] and st["N6_rng_unchanged"]):
                    flags.append(f"N5/N6 {t[0]}:{lab}")
        if "swap" in d and not (d["swap"]["N1"]["ok"] and d["swap"]["N2"]["ok"]):
            flags.append(f"N1/N2 {t[0]}: {d['swap']['N1']['differs_in']} {d['swap']['N2']['differs_in']}")
    print(f"smoke: {len(res)} specs on seed 2**32-1 (three-age grids) in {time.time() - t0:.0f} s; failed: "
          f"{[b[0] for b in bad] or 'none'}; in-job checks flagged: {flags or 'none'}; "
          f"{'PASS' if not bad and not flags else 'FAIL'}. No values printed.")
    print("per-spec wall (s):", json.dumps(walls))
    for b in bad[:3]:
        print(b[0], b[1])
    return not bad and not flags


def mutation_tests() -> bool:
    """PLAN.md section 5: each check must fail under its mutation; first show the mutation changes its target."""
    s = TEST_SEED
    out = {}
    g = smoke_grid(G25)

    def dev(label, fam, sd, settle, mutation=None):
        rec, arr, net = develop_one(label, fam, sd, settle, s, smoke=True, mutation=mutation)
        return rec, arr, net

    # N1: restore the swap checkpoint without rec_alive (the DA-023 error)
    _CTX["smoke"] = True
    recs, arrays, extra = swap_job("swap.g25", s, smoke=True)
    recs_m, arrays_m, extra_m = swap_job("swap.g25", s, smoke=True, mutation="N1")
    sd = _e72a("post_only_dose", g, {}, iso=True)
    net, f, gg, nb = build_e72a(sd, s)
    net.r_ckpt_age = last_pre_age(gg)
    net.develop(gg, n_bouts=nb, probe=True, dev_fn=f)
    fresh, _, _, _ = build_e72a(_e72a("dose45", g, {}, iso=True), s)
    target = not np.array_equal(net.r_ckpt["state"]["rec_alive"], fresh.state["rec_alive"])
    out["N1"] = {"target_changed": bool(target), "check_passes_unmutated": extra["N1"]["ok"],
                 "check_fails_mutated": not extra_m["N1"]["ok"]}
    # N6: settling stimuli drawn from net.rng; N5: settling at gain 0.01
    sp = _e72a("post_only_dose", g, {}, iso=True)
    r0, a0, n0 = dev("p", "e72a", sp, True)
    r6, a6, n6 = dev("p", "e72a", sp, True, mutation="N6")
    r5, a5, n5 = dev("p", "e72a", sp, True, mutation="N5")
    # target of N6: the main stream; drawing settling stimuli from it changes the stimuli of every later bout
    i_post = int(np.where(np.asarray(r0["traj"]["pcw"]) >= SPLICE_PCW)[0][0])
    out["N6"] = {"target_changed": bool(r6["traj"]["rateE"][i_post:] != r0["traj"]["rateE"][i_post:] or
                                        not np.array_equal(a6["W_ff"], a0["W_ff"])),
                 "check_passes_unmutated": r0["x"]["settle"]["N6_rng_unchanged"],
                 "check_fails_mutated": not r6["x"]["settle"]["N6_rng_unchanged"]}
    out["N5"] = {"target_changed": not np.array_equal(a0["W_ff"], a5["W_ff"]),
                 "check_passes_unmutated": r0["x"]["settle"]["N5_W_ff_unchanged"],
                 "check_fails_mutated": not r5["x"]["settle"]["N5_W_ff_unchanged"]}
    # TIE: one alive E->E weight set to 0.09; target: which synapses are pruned
    rt0, at0, nt0 = dev("t", "core", "typ", False)
    rt, at, nt = dev("t", "core", "typ", False, mutation="TIE")
    out["TIE"] = {"target_changed": bool(not np.array_equal(nt0.state["rec_alive"], nt.state["rec_alive"])),
                  "check_passes_unmutated": rt0["x"]["TIE"]["post_ok"], "check_fails_mutated": not rt["x"]["TIE"]["post_ok"]}
    # N8: one spike added to a stored devprobe_adult entry, in a cell with at least 3 probe spikes, in a probe matrix
    # with enough active cells for that cell to enter the sharpness (gabaswitch.metrics.mean_selectivity)
    dp = np.asarray(at0["devprobe_adult"], float).copy()
    act = [int((dp[k].sum(1) >= 3).sum()) for k in range(dp.shape[0])]
    kk = int(np.argmax(act))
    cells = np.where(dp[kk].sum(1) >= 3)[0]
    feat = nt0.env.pattern_centers
    before = sharp_from_probes(dp, feat) == rt0["adult"]["mean_selectivity"]
    dp_m = dp.copy()
    dp_m[kk, cells[0], int(np.argmin(dp[kk, cells[0]]))] += 1.0
    after = sharp_from_probes(dp_m, feat) == rt0["adult"]["mean_selectivity"]
    out["N8"] = {"target_changed": bool(act[kk] >= max(8, int(0.12 * dp.shape[1])) and not np.array_equal(dp, dp_m)),
                 "check_passes_unmutated": bool(before), "check_fails_mutated": not after}
    # N7: kappa_prune = 2 in the null job
    su = _e72a("typ", smoke_grid(U60), dict(UNIF_CFG))
    s2 = copy.deepcopy(su)
    s2["cfg"]["prune_base_fraction"] = _C0.prune_base_fraction * 2.0
    s1 = copy.deepcopy(su)
    s1["cfg"]["prune_base_fraction"] = _C0.prune_base_fraction * 1.0
    ra = E72A._run_dev_job(("n7", s, su))
    r1, a1, n1x = dev("typ", "e72a", s1, False)
    r2, a2, n2x = dev("typ", "e72a", s2, False)
    ok1, _ = same_fields(to_e72a(r1, "n7", "typ"), ra)
    ok2, _ = same_fields(to_e72a(r2, "n7", "typ"), ra)
    out["N7"] = {"target_changed": r1["x"]["ee_alive"] != r2["x"]["ee_alive"], "check_passes_unmutated": bool(ok1),
                 "check_fails_mutated": not ok2}
    allok = all(v["target_changed"] and v["check_passes_unmutated"] and v["check_fails_mutated"] for v in out.values())
    for k, v in out.items():
        print(f"mutation {k}: target changed {v['target_changed']}; check passes unmutated "
              f"{v['check_passes_unmutated']}; check fails under mutation {v['check_fails_mutated']}")
    print(f"mutation tests: {'PASS' if allok else 'FAIL'}")
    return bool(allok), out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--mutation-tests", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--verify", action="store_true")
    ap.add_argument("--set", choices=["D20", "F20"])
    ap.add_argument("--out", metavar="DIR", help="output root for --smoke and --mutation-tests (scratch)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--block1-only", action="store_true", help="with --run --set D20: block 1 only")
    a = ap.parse_args()
    N_WORKERS = min(int(a.workers), 3)
    if a.smoke or a.mutation_tests:
        if not a.out or os.path.abspath(a.out).startswith(ROOT + os.sep):
            ap.error("--smoke and --mutation-tests need --out DIR outside the project (scratch)")
        env_gate(result_mode=False)
        os.makedirs(a.out, exist_ok=True)
        prepare_context(os.path.abspath(a.out), smoke=True, result_mode=False)
        if a.smoke:
            sys.exit(0 if smoke() else 1)
        ok, res = mutation_tests()
        with open(os.path.join(a.out, f"mutation_tests_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"), "w") as fh:
            json.dump(_san({"utc": utc(), "ok": ok, "tests": res, "scripts": script_stamps()}), fh, indent=1)
        sys.exit(0 if ok else 1)
    if not a.set:
        ap.error("--run and --verify need --set")
    env_gate(result_mode=True)
    prepare_context(RESULTS, smoke=False, result_mode=True)
    _CTX["block1_only"] = bool(a.block1_only)
    if a.run:
        run_set(a.set)
    else:
        verify(a.set)
