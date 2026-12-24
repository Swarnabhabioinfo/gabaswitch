#!/usr/bin/env python3
"""Experiment 75: extended follow-up simulations.

It follows the frozen plan update_2026-12-02/PLAN.md (SHA-256 98478445a971059e10138fe8fdae9f48f6b00d47e9ba290c37921afdba5f7ce9,
frozen at 2026-12-02T14:28:26Z). Where this file and PLAN.md differ, PLAN.md governs and the difference is reported.
The model package gabaswitch/ and the authors' scripts are imported unchanged; nothing in them is edited.

Specs (PLAN.md section 7; every one is added later except A4c, which repeats declared arms with a corrected input)
  adult            6(a) typ, clock45 and dose45 developed through the declared harness (H.build, G25, 5 bouts); from
                   the end-of-development snapshot, 120 adult epochs at each gain eta in ETAS, each epoch exactly
                   E50.repair_epoch(net, "A1_rate_radial", ..., prune=False) with the gain replaced by eta, as
                   exp72c._adult_epoch does.
  nkcc1.*          6(b) NKCC1 flat at eight levels (E72A.FlatNKCC1Grounding) and the rising variant of exp73a
                   (E73A.RisingBrainSpanNKCC1Grounding); arms typ, clock45, lag45, dose45 (E72A.build_arm_schedule).
  FIT0             6(c) schedule only: baseline fit (check F0), single changes, donor bootstrap, age-window history.
  fit.*            6(c) 13 fits simulated; arms typ, clock45, lag45, dose45 (E72A.build_arm_schedule).
  A4c              6(d) H_typ, H_clock, H_lag, H_dose as in exp70x, with the corrected single-nucleus input and the
                   delay recomputed by the declared root rule; all 40 declared seeds.
  tl.term          6(e) functional transporter levels lag the transcripts by L = 40 - (fitted KCC2 midpoint) weeks.
  ts.45            6(e) the typical KCC2 curve moved 45 weeks later in linear time (no 2.75-fold stretch).

Modes:
  --code-test DIR        test seed 2**32-1, three-age grids, two adult epochs; outputs only in DIR; prints PASS/FAIL.
  --mutation-tests DIR   the mutation tests of TIE and N8 (PLAN.md section 5), in DIR; prints PASS/FAIL.
  --checks --set D20|F20 block 1: AD1, AD2, HC1-HC4, TL1, TS1, F1, onset brackets, TIE, REPRO, code-path gate.
  --fit0                 block 2: FIT0; writes results/exp75_transcript_fits.json.
  --run --set D20|F20 [--blocks 3,4,5,6,7] [--workers 3]
                         result jobs, in the plan's priority order; one file pair per (spec, seed).
  --assemble --set D20|D40|F20
                         one record of a set's jobs: results/exp75_new_runs_<set>.json (A4c: exp75_A4c_D40.json).
  --fresh-seeds ...      Phase 2: F20 from the saved beacon pulse (PLAN.md section 3.3); writes
                         results/exp75_fresh_seeds.json.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPD = os.path.join(ROOT, "update_2026-12-02")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(UPD, "runs", "numba_cache"))
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]

import argparse, copy, dataclasses, datetime as dt, glob, hashlib, io, json, math, multiprocessing as mp  # noqa: E401
import platform, shutil, subprocess, tempfile, time, traceback, zipfile  # noqa: E401
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq

from _common import GRID, N_BOUTS, grounding
from gabaswitch import metrics as M
from gabaswitch.brainspan import BrainSpanGrounding, _logistic_rise, _logistic_fall
from gabaswitch.developmental import DevelopmentalSchedule, PHENOTYPES
from gabaswitch.network import NetworkConfig
from gabaswitch.neuron import run_bout
from gabaswitch.plasticity import recurrent_hebb, threshold_homeostasis
from gabaswitch.stimuli import SensoryEnvironment
from gabaswitch.utils import minmax
import exp70_declared_tests as H
import exp70x_additions as X
import exp50_observability as E50
import exp72a_biophysics_controls as E72A
import exp73a_biophysics_controls_r2 as E73A

# ----------------------------------------------------------------------------------------------------------------- #
# fixed by PLAN.md (sections 3, 4, 7, 8)
# ----------------------------------------------------------------------------------------------------------------- #
ROLE = "exp75_new_runs"
EXPERIMENT = "exp75_new_runs"
PLAN = os.path.join(UPD, "PLAN.md")
PLAN_SHA_FILE = os.path.join(UPD, "PLAN.sha256")
AMEND = os.path.join(UPD, "PLAN_AMENDMENTS.md")
LOCK = os.path.join(UPD, "runs", "ENV_LOCK.txt")
RUNLOG = os.path.join(UPD, "runs", "exp75")
CLAIMS = os.path.join(UPD, "runs", "claims")
NUMBA_CACHE = os.path.join(UPD, "runs", "numba_cache")
RES = os.path.join(ROOT, "results")
FREEZE_ENV = os.path.join(ROOT, "FREEZE_ENV_exp70.txt")
FROZEN_VERSIONS = {"numpy": "2.3.4", "scipy": "1.15.3", "scikit-learn": "1.5.2", "llvmlite": "0.45.1"}
LOCK_KEYS = ("numpy", "scipy", "numba", "llvmlite", "scikit-learn", "pandas")
INTERPRETER = sys.executable
DECLARED_JSON = os.path.join(RES, "exp70_declared_tests.json")
EXP70X_JSON = os.path.join(RES, "exp70x_additions.json")
EXP45_JSON = os.path.join(RES, "exp45_multiseed_bank.json")
EXP72C_JSON = os.path.join(RES, "exp72c_adult_stdp_and_ceilings.json")
FIT_JSON = os.path.join(RES, "exp75_transcript_fits.json")
FRESH_JSON = os.path.join(RES, "exp75_fresh_seeds.json")
GENES_CSV = os.path.join(ROOT, "data", "brainspan_chloride", "brainspan_chloride_genes.csv")
GENES_ZIP = os.path.join(ROOT, "data", "brainspan_chloride", "brainspan_genes_matrix.zip")
DECL_TIMING = os.path.join(ROOT, "data", "chloride_switch_pooled_timing.json")
DECL_TIMING_SHA = "902a08f42783d907c42d65ff2bd87784e3d8a8da5a6de0b53763eef804dfb0c7"
A4C_INPUT = os.path.join(os.path.dirname(ROOT), "Chloride_switch", "results", "pooled_timing.json")
A4C_INPUT_SHA = "de2d6d1af1240d5f819725ad59904a6429f876f69053fbfea8f8ed5ad3e5e382"
A4C_COPY = os.path.join(RES, "exp75_inputs", "pooled_timing_de2d6d1a.json")
A4C_MID_PLAN, A4C_SLOPE_PLAN = 31.253608815727212, 3.9135540658423063
DECLARED_SHIFT, DECLARED_N0 = 22.7454, 0.15169
TEST_SEED = 2 ** 32 - 1
CHECK_SEEDS = (1, 2)
TEST_GRID = np.array([GRID[0], GRID[6], GRID[-1]], dtype=float)       # 20.0, 45.8, 500.0 pcw (both sides of 46)
ETAS = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10)
ARMS4 = ("typ", "clock45", "lag45", "dose45")
ADULT_ARMS = ("typ", "clock45", "dose45")
NK_SPECS = (("nkcc1.flat0.05", 0.05), ("nkcc1.flat0.10", 0.10), ("nkcc1.flat0.1517", "nkcc1_500"),
            ("nkcc1.flat0.20", 0.20), ("nkcc1.flat0.25", 0.25), ("nkcc1.flat0.30", 0.30),
            ("nkcc1.flat0.3704", "nkcc1_premean"), ("nkcc1.flat0.45", 0.45), ("nkcc1.rising", "rising"))
FIT1_ORDER = ("boot_lo", "boot_hi", "all_ages", "cut100", "cut150", "cut1000", "smooth1", "smooth3", "smooth7",
              "cut60", "neocortex", "no12979", "birth38")
SINGLE_FITS = ("smooth1", "smooth3", "smooth7", "cut60", "cut100", "cut150", "cut1000", "all_ages", "linear",
               "neocortex", "no12979", "birth38")
NEOCORTEX = ("A1C", "DFC", "IPC", "ITC", "M1C", "M1C-S1C", "MFC", "OFC", "Ocx", "PCx", "S1C", "STC", "TCx", "V1C",
             "VFC")
OUTLIER_DONOR = 12979
N_DONOR_BOOT = 2000
BOOT_SEED = 20261113
TS_SHIFT = 45.0
BLOCKS = {1: "checks", 2: "FIT0", 3: "A4c", 4: "adult", 5: "nkcc1", 6: "tl.term, ts.45", 7: "FIT1"}
N9_JOB = ("experiment", "role", "set", "spec", "seed", "stamps", "records", "status", "start_utc", "end_utc",
          "wall_s", "fingerprint_ok", "checks")
N9_DEV = ("spec", "arm", "seed", "adult", "traj", "w_sel_traj", "theta_at_clip_traj", "thr_traj", "prenatal",
          "schedule", "tie", "n8")
N9_ADULT = ("eta", "sel_traj", "rateE_traj", "rateI_traj", "ei_traj", "adult", "n8", "tie_post")


def h8(key: str) -> int:
    """The declared stream rule: int(SHA-256(key)[first 8 hexadecimal digits], 16)."""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def sha256_file(path) -> str:
    hh = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            hh.update(b)
    return hh.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _finite(x):
    x = float(x)
    return x if np.isfinite(x) else None


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return _finite(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


# ----------------------------------------------------------------------------------------------------------------- #
# gates and stamps (PLAN.md sections 4.2, 4.4, 4.5, 4.6)
# ----------------------------------------------------------------------------------------------------------------- #
def plan_gate() -> dict:
    """Refuses unless PLAN.md matches line 1 of PLAN.sha256 and PLAN_AMENDMENTS.md (if any) matches the last amendment
    line. Returns the stamps."""
    if not os.path.exists(PLAN_SHA_FILE):
        sys.exit("REFUSED: update_2026-12-02/PLAN.sha256 is missing; no result run before the plan is frozen")
    lines = open(PLAN_SHA_FILE).read().splitlines()
    want = lines[0].split()[0]
    have = sha256_file(PLAN)
    if have != want:
        sys.exit(f"REFUSED: PLAN.md SHA-256 {have} differs from PLAN.sha256 {want}")
    tf = [ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("# frozen_utc=")]
    if len(tf) != 1:
        sys.exit("REFUSED: PLAN.sha256 does not hold exactly one frozen_utc line")
    amend_lines = [ln for ln in lines if ln.startswith("# amendment=")]
    if os.path.exists(AMEND):
        if not amend_lines:
            sys.exit("REFUSED: PLAN_AMENDMENTS.md exists but PLAN.sha256 has no amendment line")
        exp = amend_lines[-1].split("sha256(PLAN_AMENDMENTS.md)=", 1)[1].strip()
        if sha256_file(AMEND) != exp:
            sys.exit("REFUSED: PLAN_AMENDMENTS.md differs from the last amendment line of PLAN.sha256")
        amend = exp
    else:
        if amend_lines:
            sys.exit("REFUSED: PLAN.sha256 lists an amendment but PLAN_AMENDMENTS.md is missing")
        amend = "none"
    return {"plan_sha256": have, "T_f": tf[0], "amendments_sha256": amend}


def _frozen_env_versions() -> dict:
    txt = open(FREEZE_ENV).read()
    out = {}
    for name in ("numpy", "scipy", "llvmlite"):
        for ln in txt.splitlines():
            if ln.startswith(name + "=="):
                out[name] = ln.split("==", 1)[1].strip()
    for ln in txt.splitlines():
        if ln.startswith("scikit-learn"):
            import re
            m = re.search(r"scikit_learn-([0-9][0-9.]*)-", ln)
            if m:
                out["scikit-learn"] = m.group(1)
    return out


def library_versions() -> dict:
    import scipy, numba, llvmlite, sklearn, pandas
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "numba": numba.__version__, "llvmlite": llvmlite.__version__, "scikit-learn": sklearn.__version__,
            "pandas": pandas.__version__}


def env_gate() -> dict:
    """PLAN.md section 4.2: refuse if a locked version differs, or a frozen exp70 version differs."""
    if os.path.realpath(sys.executable) != os.path.realpath(INTERPRETER):
        sys.exit(f"REFUSED: interpreter {sys.executable} is not {INTERPRETER}")
    if not os.path.exists(LOCK):
        sys.exit("REFUSED: update_2026-12-02/runs/ENV_LOCK.txt is missing")
    lock = {}
    for ln in open(LOCK).read().splitlines():
        if ln.startswith("pip_freeze:"):
            break
        if "=" in ln and not ln.startswith("#"):
            k, v = ln.split("=", 1)
            lock[k.strip()] = v.strip()
    now = library_versions()
    bad = [k for k in LOCK_KEYS if lock.get(k) != now[k]]
    if bad:
        sys.exit(f"REFUSED: versions differ from ENV_LOCK.txt: {bad}")
    fr = _frozen_env_versions()
    bad = [k for k, v in FROZEN_VERSIONS.items() if now[k] != v or fr.get(k) != v]
    if bad:
        sys.exit(f"REFUSED: versions differ from FREEZE_ENV_exp70.txt: {bad}")
    if os.path.realpath(lock.get("interpreter", "")) != os.path.realpath(INTERPRETER):
        sys.exit("REFUSED: the lock file names another interpreter")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        if os.environ.get(v) != "1":
            sys.exit(f"REFUSED: {v} must be 1")
    if os.path.realpath(os.environ.get("NUMBA_CACHE_DIR", "")) != os.path.realpath(NUMBA_CACHE):
        sys.exit("REFUSED: NUMBA_CACHE_DIR must be update_2026-12-02/runs/numba_cache")
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        sys.exit("REFUSED: PYTHONDONTWRITEBYTECODE must be 1")
    return {"lock_sha256": sha256_file(LOCK), "versions": now, "cpu": _cpu_model()}


def _cpu_model() -> str:
    try:
        for ln in open("/proc/cpuinfo"):
            if ln.startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def start_asserts():
    """PLAN.md section 4.6: no GABASWITCH_* variable; the package grounding is the BrainSpan gene fit."""
    if any(k.startswith("GABASWITCH_") for k in os.environ):
        sys.exit("REFUSED: GABASWITCH_* environment variables must be unset")
    if grounding().provenance != "brainspan-genes":
        sys.exit(f"REFUSED: grounding().provenance is {grounding().provenance}")


def git_stamps() -> dict:
    def g(*a):
        return subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True).stdout
    return {"git_head": g("rev-parse", "HEAD").decode().strip(),
            "git_diff_head_sha256": sha256_bytes(g("diff", "HEAD")),
            "git_status_porcelain_sha256": sha256_bytes(g("status", "--porcelain=v1", "--untracked-files=all"))}


def module_hashes() -> dict:
    """SHA-256 of every project .py file in sys.modules (PLAN.md section 4.4)."""
    out = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and f.endswith(".py") and os.path.realpath(f).startswith(os.path.realpath(ROOT) + os.sep):
            out[os.path.relpath(os.path.realpath(f), ROOT)] = sha256_file(f)
    return dict(sorted(out.items()))


def results_guard() -> dict:
    """Hashes of every existing JSON file results/exp70* to results/exp73* (PLAN.md section 4.6)."""
    return {os.path.basename(p): sha256_file(p) for p in sorted(glob.glob(os.path.join(RES, "exp7[0-3]*.json")))}


def fingerprint() -> str:
    """Shared state that no job may change (PLAN.md section 4.6, as exp70x's _fingerprint)."""
    g = grounding()
    c = dataclasses.asdict(NetworkConfig())
    return json.dumps([g.kcc2_midpoint_pcw, g.kcc2_slope, g.nkcc1_midpoint_pcw, g.nkcc1_slope, g.provenance,
                       g.switch_pcw, GRID.tobytes().hex(), json.dumps(H.DECLARED, sort_keys=True, default=str),
                       sorted(c.items()), E50.N_BOUTS, E50.REPAIR_PCW, E50.N_REPAIR_EPOCHS, N_BOUTS])


def claim(block: str, set_name: str) -> str:
    """PLAN.md section 4.6: a block is claimed by creating runs/claims/<block>.<set> exclusively (noclobber)."""
    os.makedirs(CLAIMS, exist_ok=True)
    p = os.path.join(CLAIMS, f"{block}.{set_name}")
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
    except FileExistsError:
        return "exists"
    with os.fdopen(fd, "w") as fh:
        fh.write(f"{ROLE} {utc_now()} pid {os.getpid()}\n")
    return "claimed"


def log(path: str, msg: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fh.write(f"[{utc_now()}] {msg}\n")
    print(msg, flush=True)


def write_new(path: str, data: bytes):
    """Write a new file; never overwrite an existing one (PLAN.md section 4.1)."""
    if os.path.exists(path):
        raise FileExistsError(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    if os.path.exists(path):
        os.remove(tmp)
        raise FileExistsError(path)
    os.rename(tmp, path)


def json_bytes(obj) -> bytes:
    return json.dumps(_jsonable(obj), indent=1, allow_nan=False).encode()


def npz_bytes(items: dict) -> bytes:
    bio = io.BytesIO()
    np.savez_compressed(bio, **items)
    return bio.getvalue()


# ----------------------------------------------------------------------------------------------------------------- #
# seed sets (PLAN.md section 3)
# ----------------------------------------------------------------------------------------------------------------- #
def declared_seeds() -> list:
    s = json.load(open(DECLARED_JSON))["seeds"]
    assert len(s) == 40 and len(set(s)) == 40
    return [int(x) for x in s]


def seed_set(name: str) -> list:
    if name == "D20":
        return declared_seeds()[:20]
    if name == "D40":
        return declared_seeds()
    if name == "F20":
        if not os.path.exists(FRESH_JSON):
            sys.exit("REFUSED: results/exp75_fresh_seeds.json is missing (Phase 2, PLAN.md section 3.3)")
        rec = json.load(open(FRESH_JSON))
        if not rec.get("checks_passed"):
            sys.exit("REFUSED: the fresh-seed record does not show its checks passed")
        s = [int(x) for x in rec["seeds"]]
        assert len(s) == 20 and len(set(s)) == 20 and not set(s) & set(declared_seeds()) and \
            not set(s) & set(range(1, 11))
        return s
    raise KeyError(name)


def fresh_seeds(P: str, n: int = 20, exclude=()) -> list:
    """PLAN.md section 3.3: the declared seed rule (H.seeds_from_beacon) plus an extra exclusion set. s_i =
    int(SHA-256((P + ':' + i) as ASCII)[first 8 hex digits], 16), i = 1, 2, ...; a value is skipped if already
    taken, in 1-10, or in `exclude`; the first n values kept, in order."""
    P = P.strip().lower()
    if len(P) < 64 or any(c not in "0123456789abcdef" for c in P):
        raise ValueError("the beacon value must be at least 64 hexadecimal digits")
    excl = set(int(x) for x in exclude) | set(H.DECLARED["reproduction_seeds"])
    out, i = [], 0
    while len(out) < n:
        i += 1
        s = int(hashlib.sha256((P + ":" + str(i)).encode("ascii")).hexdigest()[:8], 16)
        if s not in out and s not in excl:
            out.append(s)
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# network classes: the authors' classes plus records (PLAN.md section 4.7); no dynamics changed
# ----------------------------------------------------------------------------------------------------------------- #
THR_KEYS = ("mean", "p10", "p50", "p90", "share_below_m50p5", "share_at_floor_m58")


def _record_age(net):
    """Spike thresholds of the excitatory cells, V_th + theta, at the end of a grid age (where theta_at_clip is
    recorded): mean, 10th/50th/90th percentiles, share below -50.5 mV, share at the floor of -58.0 mV."""
    nE = net.cfg.N_E
    theta = net.state["theta"][:nE]
    th = net.bio.V_th + theta
    vals = (float(th.mean()), float(np.percentile(th, 10)), float(np.percentile(th, 50)),
            float(np.percentile(th, 90)), float(np.mean(th < -50.5)), float(np.mean(theta <= -8.0 + 1e-9)))
    for k, v in zip(THR_KEYS, vals):
        net.extra["thr"][k].append(v)


class Rec70Network(H.Exp70Network):
    """The declared network class (H.Exp70Network) with the threshold record added after each learning epoch."""

    def run_epoch(self, pcw, n_bouts=3, learn=True, dev_override=None):
        out = super().run_epoch(pcw, n_bouts=n_bouts, learn=learn, dev_override=dev_override)
        if learn and self._in_develop:
            _record_age(self)
        return out


class Rec72Network(E72A.BiophysicalNetwork):
    """E72A.BiophysicalNetwork (the class of the archived exp72a/exp73a jobs; per-bout and 20-ms records) with the
    records of H.Exp70Network (developmental probe matrices, weight-space selectivity, threshold clipping) and the
    threshold record. No clamp, no short-term depression."""
    _in_develop = False

    def develop(self, *args, **kwargs):
        self._in_develop = True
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
        out = super().run_epoch(pcw, n_bouts=n_bouts, learn=learn, dev_override=dev_override)
        if learn and self._in_develop:
            th = self.state["theta"]
            self.extra["theta_at_clip"].append(float(np.mean((th <= -8.0 + 1e-9) | (th >= 30.0 - 1e-9))))
            self.extra["w_sel"].append(H.w_selectivity(self.state["W_ff"], self.state["ff_mask"],
                                                       self.env.input_features))
            _record_age(self)
        return out


def _new_extra():
    return {"theta_at_clip": [], "w_sel": [], "dev_probe_resp": [], "thr": {k: [] for k in THR_KEYS}}


def build70(name: str, seed: int):
    """H.build (the declared harness), with the record class swapped in; nothing else changes."""
    net, f = H.build(name, seed)
    net.__class__ = Rec70Network
    net.extra = _new_extra()
    return net, f


def build72(sched, seed: int):
    cfg = NetworkConfig()
    env = SensoryEnvironment(N_in=cfg.N_in, n_patterns=cfg.n_patterns)
    net = Rec72Network(config=cfg, schedule=sched, env=env, seed=seed, stp_cfg=None)
    net.extra = _new_extra()
    return net


# ----------------------------------------------------------------------------------------------------------------- #
# groundings (duck-typed like BrainSpanGrounding; `base` is only read)
# ----------------------------------------------------------------------------------------------------------------- #
@dataclass
class FitGrounding(BrainSpanGrounding):
    """BrainSpanGrounding itself, with two records: a flag when its canonical fallback runs, and a flag (instead of a
    read outside the project) if the archetype loader would be tried. Fallbacks are detected from these flags and
    from the fit, never from `provenance` (PLAN.md section 7.3)."""
    flag_canonical: bool = False
    flag_archetype_tried: bool = False

    def _set_canonical(self):
        self.flag_canonical = True
        BrainSpanGrounding._set_canonical(self)

    def _try_load(self):
        self.flag_archetype_tried = True
        return None


@dataclass
class ParamGrounding(BrainSpanGrounding):
    """A new object of the class given four fitted parameters; no data are read. The class's own kcc2, nkcc1 and
    chloride_maturation are used (check F1)."""
    fit_name: str = ""

    def __post_init__(self):
        self.provenance = f"exp75-fit:{self.fit_name}"
        self.switch_pcw = float(self.kcc2_midpoint_pcw)


def param_grounding(p: dict, name: str) -> ParamGrounding:
    return ParamGrounding(kcc2_midpoint_pcw=float(p["kcc2_midpoint_pcw"]), kcc2_slope=float(p["kcc2_slope"]),
                          nkcc1_midpoint_pcw=float(p["nkcc1_midpoint_pcw"]), nkcc1_slope=float(p["nkcc1_slope"]),
                          fit_name=name)


class LagGrounding:
    """tl.term (PLAN.md section 7.5): kcc2(t, d) = base.kcc2(max(t - L, 0.001), d), nkcc1(t) = base.nkcc1(max(t - L,
    0.001)), chloride_maturation = kcc2 / (kcc2 + nkcc1 + 1e-9); max taken element by element."""

    def __init__(self, base, L: float, lag_nkcc1: bool = True):
        self.base, self.L, self.lag_nkcc1 = base, float(L), bool(lag_nkcc1)
        self.provenance = f"exp75-tl.term:L={self.L!r}" + ("" if lag_nkcc1 else ":kcc2-only")
        self.switch_pcw = float(base.kcc2_midpoint_pcw) + self.L
        for a in ("kcc2_midpoint_pcw", "kcc2_slope", "nkcc1_midpoint_pcw", "nkcc1_slope"):
            setattr(self, a, getattr(base, a))

    def _t(self, pcw):
        return np.maximum(np.asarray(pcw, dtype=float) - self.L, 0.001)

    def kcc2(self, pcw, delay_weeks: float = 0.0):
        return self.base.kcc2(self._t(pcw), delay_weeks=delay_weeks)

    def nkcc1(self, pcw):
        return self.base.nkcc1(self._t(pcw) if self.lag_nkcc1 else pcw)

    def chloride_maturation(self, pcw, delay_weeks: float = 0.0):
        k = self.kcc2(pcw, delay_weeks=delay_weeks)
        n = self.nkcc1(pcw)
        return k / (k + n + 1e-9)


class ShiftGrounding:
    """ts.45 (PLAN.md section 7.5): kcc2(t, d) = base.kcc2(max(t - d, 0.001), 0): the typical curve moved d weeks
    later in linear time; NKCC1 unchanged; chloride_maturation = kcc2 / (kcc2 + nkcc1 + 1e-9)."""

    def __init__(self, base):
        self.base = base
        self.provenance = "exp75-ts:linear-time-shift"
        self.switch_pcw = float(base.kcc2_midpoint_pcw)
        for a in ("kcc2_midpoint_pcw", "kcc2_slope", "nkcc1_midpoint_pcw", "nkcc1_slope"):
            setattr(self, a, getattr(base, a))

    def kcc2(self, pcw, delay_weeks: float = 0.0):
        return self.base.kcc2(np.maximum(np.asarray(pcw, dtype=float) - float(delay_weeks), 0.001), delay_weeks=0.0)

    def nkcc1(self, pcw):
        return self.base.nkcc1(pcw)

    def chloride_maturation(self, pcw, delay_weeks: float = 0.0):
        k = self.kcc2(pcw, delay_weeks=delay_weeks)
        n = self.nkcc1(pcw)
        return k / (k + n + 1e-9)


def nk_grounding(spec: str):
    g = grounding()
    level = dict(NK_SPECS)[spec]
    if level == "rising":
        return E73A.RisingBrainSpanNKCC1Grounding(g, n_floor=0.30, n_span=0.40), None
    if level == "nkcc1_500":
        n0 = float(g.nkcc1(500.0))                        # as exp72a run_r1d
    elif level == "nkcc1_premean":
        n0 = float(np.mean(g.nkcc1(GRID[:7])))           # as exp73a run_nkcc1_controls
    else:
        n0 = float(level)
    return E72A.FlatNKCC1Grounding(g, n0), n0


def tl_L() -> float:
    return 40.0 - float(grounding().kcc2_midpoint_pcw)


def spec_grounding(spec: str):
    """(grounding, meta) for the E72A-built specs."""
    if spec.startswith("nkcc1."):
        G, n0 = nk_grounding(spec)
        return G, {"n0": n0, "kind": "rising" if n0 is None else "flat"}
    if spec == "tl.term":
        return LagGrounding(grounding(), tl_L()), {"L": tl_L()}
    if spec == "tl.term@0":
        return LagGrounding(grounding(), 0.0), {"L": 0.0}
    if spec == "ts.45":
        return ShiftGrounding(grounding()), {"shift_weeks": TS_SHIFT}
    if spec.startswith("fit."):
        name = spec[4:]
        p = fit1_params()[name]
        if p is None:
            raise RuntimeError(f"fit {name} is not available (FIT0)")
        return param_grounding(p, name), {"params": p}
    raise KeyError(spec)


_FIT1 = None


def fit1_params() -> dict:
    global _FIT1
    if _FIT1 is None:
        if not os.path.exists(FIT_JSON):
            raise RuntimeError("results/exp75_transcript_fits.json is missing: FIT0 (block 2) must run first")
        _FIT1 = json.load(open(FIT_JSON))["fit1_params"]
    return _FIT1


def onset_or_none(s):
    try:
        return float(E72A.sched_onset(s))
    except Exception:
        return None


def schedule_descr(G) -> dict:
    """Schedule facts of a grounding (PLAN.md sections 7.2, 7.3): onsets on [1, 300], the 45-week onset shift, E_GABA
    at the prenatal grid ages and at 500 pcw, summed gains, the share of the typical gain below 46 pcw."""
    T, D = E72A.make_sched(0.0, custom_grounding=G), E72A.make_sched(45.0, custom_grounding=G)
    oT, oD = onset_or_none(T), onset_or_none(D)
    gT = np.array([T.plasticity_gain(a) for a in GRID], float)
    gD = np.array([D.plasticity_gain(a) for a in GRID], float)
    pre = GRID < 46.0
    return {"onset_typ_pcw": oT, "onset_del45_pcw": oD,
            "onset_shift_wk": (oD - oT) if (oT is not None and oD is not None) else None,
            "onsets_bracketed_1_300": oT is not None and oD is not None,
            "typ_Egaba_pre": [float(T.E_gaba(a)) for a in GRID[pre]],
            "del45_Egaba_pre": [float(D.E_gaba(a)) for a in GRID[pre]],
            "typ_Egaba_500": float(T.E_gaba(500.0)), "del45_Egaba_500": float(D.E_gaba(500.0)),
            "sum_gain_typ": float(gT.sum()), "sum_gain_clock45": float(gD.sum()),
            "typ_gain_share_below_46": float(gT[pre].sum() / gT.sum()),
            "provenance": getattr(G, "provenance", None), "switch_pcw": float(getattr(G, "switch_pcw", np.nan))}


# ----------------------------------------------------------------------------------------------------------------- #
# A4c (PLAN.md section 7.4)
# ----------------------------------------------------------------------------------------------------------------- #
_A4 = {}


def a4c_input() -> dict:
    if "input" not in _A4:
        if sha256_file(A4C_INPUT) != A4C_INPUT_SHA:
            raise RuntimeError("REFUSED: the corrected A4 input differs from the SHA-256 the plan fixes")
        t = json.load(open(A4C_INPUT))
        mid = float(t["SLC12A5"]["midpoint_pcw"])
        slope = float(t["SLC12A5"]["fit"]["k"]) * math.log10(2.0)
        if mid != A4C_MID_PLAN or abs(slope - A4C_SLOPE_PLAN) > 1e-15 or int(t["n_units"]) != 120:
            raise RuntimeError("REFUSED: the corrected A4 input's midpoint, slope or n_units differ from the plan")
        _A4["input"] = {"midpoint_pcw": mid, "slope_per_log2": slope, "k_per_log10_day": float(t["SLC12A5"]["fit"]["k"]),
                        "n_units": int(t["n_units"]), "sha256": A4C_INPUT_SHA}
    return _A4["input"]


def ensure_a4c_copy() -> dict:
    """PLAN.md section 7.4: a byte-identical copy of the corrected input in results/exp75_inputs/, hash checked."""
    a4c_input()
    if not os.path.exists(A4C_COPY):
        write_new(A4C_COPY, open(A4C_INPUT, "rb").read())
    ok = sha256_file(A4C_COPY) == A4C_INPUT_SHA
    if not ok:
        raise RuntimeError("REFUSED: the copied A4 input differs from the source hash")
    return {"copy": os.path.relpath(A4C_COPY, ROOT), "sha256": A4C_INPUT_SHA, "copy_hash_ok": ok}


def x_typ() -> float:
    """The typical developmental dose X_typ = sum over G25 of the typical gain (DA-020 units)."""
    T = H.schedule(0.0)
    return float(np.sum([T.plasticity_gain(a) for a in GRID]))


def primary_shift() -> float:
    return H.onset(H.schedule(45.0)) - H.onset(H.schedule(0.0))


def a4_delay(G):
    """The declared root rule (declaration line 263): the delay whose onset shift under G's schedule equals the primary
    45-week onset shift; brentq with H.onset, xtol 1e-10, on [1, 200] weeks, else [0.01, 500], else None."""
    t0 = H.onset(X.schedule_with(G, 0.0))
    target = primary_shift()
    f = lambda d: H.onset(X.schedule_with(G, d)) - t0 - target  # noqa: E731
    for lo, hi in ((1.0, 200.0), (0.01, 500.0)):
        try:
            return float(brentq(f, lo, hi, xtol=1e-10)), [lo, hi]
        except (ValueError, AssertionError):
            continue
    return None, None


def a4_grounding(which: str):
    """'corrected': the sibling file's corrected fit; 'declared': the declared input as exp70x reads it."""
    key = "G_" + which
    if key not in _A4:
        n0 = float(grounding().nkcc1(500.0))
        if which == "corrected":
            inp = a4c_input()
            G = X.HumanAnchoredGrounding(inp["midpoint_pcw"], inp["slope_per_log2"], n0)
        else:
            if sha256_file(DECL_TIMING) != DECL_TIMING_SHA:
                raise RuntimeError("the declared timing file differs from its recorded SHA-256")
            G = X.HumanAnchoredGrounding(X.HUMAN_MID, X.HUMAN_SLOPE, n0)
        d, br = a4_delay(G)
        _A4[key] = (G, d, br, n0)
    return _A4[key]


def build_a4(which: str, rule: str, seed: int, delay0: bool = False):
    G, d, br, n0 = a4_grounding(which)
    if d is None:
        raise RuntimeError("A4c not available: no root on [1, 200] or [0.01, 500]")
    dd = 0.0 if delay0 else d
    T, D = X.schedule_with(G, 0.0), X.schedule_with(G, dd)
    net, _ = build70("typ", seed)
    net.schedule = T if rule == "typ" else D
    f = {"typ": None, "clock": None, "lag": X.lag_fn_pair(T, D), "dose": X.dose_fn_pair(T, D)}[rule]
    meta = {"input": which, "midpoint_pcw": float(G.kcc2_midpoint_pcw), "slope_per_log2": float(G.kcc2_slope),
            "n0": float(G.n0), "d_m": float(d), "delay_used": float(dd), "root_bracket": br}
    return net, f, meta


# ----------------------------------------------------------------------------------------------------------------- #
# TIE guard and N8 (PLAN.md sections 4.3 and 5)
# ----------------------------------------------------------------------------------------------------------------- #
_ARGSORT_OK = {}


def tie_pre(net, f, grid, n_bouts) -> dict:
    """Every alive E->E count m the job will meet at a pruning step (pruning sizes do not depend on activity);
    np.argsort(np.full(m, 0.1)) must equal np.arange(m) for each."""
    c = net.cfg
    m = int(net.state["rec_alive"][net.state["ee_edges"]].sum())
    ms = []
    for a in grid:
        dev = f(a) if f is not None else net.schedule.state_at(a)
        r = float(dev.pruning_rate)
        for _ in range(n_bouts):
            if r <= 0.0 or m == 0:
                continue
            n = int(np.floor(c.prune_base_fraction * r * m))
            if n >= 1:
                ms.append(m)
                m -= n
    bad = []
    for mm in ms:
        if mm not in _ARGSORT_OK:
            _ARGSORT_OK[mm] = bool(np.array_equal(np.argsort(np.full(mm, 0.1)), np.arange(mm)))
        if not _ARGSORT_OK[mm]:
            bad.append(mm)
    return {"n_prune_steps": len(ms), "m_first": ms[0] if ms else None, "m_last": ms[-1] if ms else None,
            "expected_final_alive": int(m), "argsort_identity_failures": bad, "pass": not bad}


def tie_post(net) -> dict:
    """The dead E->E edges are exactly the first K entries of ee_edges (K = initial - final alive), and every alive
    E->E weight equals 0.10 (J_EE)."""
    ee = net.state["ee_edges"]
    alive = net.state["rec_alive"][ee]
    K = int(ee.size - alive.sum())
    prefix = bool((not alive[:K].any()) and alive[K:].all())
    w = net.state["rec_w"][ee]
    weights = bool(np.all(w[alive] == net.cfg.J_EE) and np.all(w[~alive] == 0.0))
    return {"K_dead": K, "dead_is_prefix": prefix, "alive_weights_equal_J_EE": weights, "pass": prefix and weights}


FEAT0 = SensoryEnvironment(N_in=NetworkConfig().N_in, n_patterns=NetworkConfig().n_patterns).pattern_centers


def sharp_from(mats) -> float:
    return float(np.mean([M.mean_selectivity(m, FEAT0) for m in mats]))


def to_counts(a):
    """Spike-count matrices as uint16 after a check that they are whole numbers in [0, 65535); else float64."""
    a = np.asarray(a)
    af = a.astype(float)
    if np.all(np.isfinite(af)) and np.all(af == np.round(af)) and af.min() >= 0 and af.max() < 65535:
        return a.astype(np.uint16)
    return af.astype(np.float64)


# ----------------------------------------------------------------------------------------------------------------- #
# one development, recorded (PLAN.md section 4.7)
# ----------------------------------------------------------------------------------------------------------------- #
def develop_record(net, f, grid, n_bouts, spec, arm, seed, schedule_meta=None):
    t0 = time.time()
    tp = tie_pre(net, f, grid, n_bouts)
    if not tp["pass"]:
        raise RuntimeError(f"TIE pre-job check failed: {tp}")
    h = net.develop(grid, n_bouts=n_bouts, probe=True, dev_fn=f)
    tq = tie_post(net)
    if not tq["pass"] or tq["K_dead"] != net.ee_initial - tp["expected_final_alive"]:
        raise RuntimeError(f"TIE post-job check failed: {tq}")
    n_ad = H.DECLARED["n_adult"]
    adult = {}
    for m in ("mean_selectivity", "ei_ratio", "rateE", "rateI"):
        tail = np.asarray(h[m], float)[-n_ad:]
        adult[m] = _finite(np.mean(tail))
        adult[m + "_n_nonfinite"] = int(np.sum(~np.isfinite(tail)))
        adult[m + "_n_zero"] = int(np.sum(tail == 0.0))
    dpa = to_counts(np.stack(net.extra["dev_probe_resp"][-n_ad:]))
    s_re = sharp_from(dpa)
    n8 = {"recomputed": s_re, "equal": bool(adult["mean_selectivity"] is not None and s_re == adult["mean_selectivity"])}
    if not n8["equal"]:
        raise RuntimeError("N8 failed: sharpness recomputed from devprobe_adult differs from the record")
    pre = [i for i, a in enumerate(grid) if a < 46.0]
    rE = [float(h["rateE"][i]) for i in pre]
    rec = {"spec": spec, "arm": arm, "seed": int(seed), "adult": adult,
           "traj": {m: [_finite(x) for x in h[m]] for m in ("pcw", "mean_selectivity", "rateE", "rateI", "ei_ratio",
                                                            "plasticity_gain", "E_gaba", "chloride_maturation",
                                                            "ee_alive")},
           "w_sel_traj": [_finite(x) for x in net.extra["w_sel"]],
           "theta_at_clip_traj": [float(x) for x in net.extra["theta_at_clip"]],
           "thr_traj": {k: list(v) for k, v in net.extra["thr"].items()},
           "prenatal": {"ages": [float(grid[i]) for i in pre], "rateE": rE, "rateI": [float(h["rateI"][i]) for i in pre],
                        "max_rateE": max(rE) if rE else None, "n_silent_ages": int(sum(1 for x in rE if x < 0.1))},
           "schedule": {"provenance": h["provenance"], "switch_pcw": _finite(h["switch_pcw"]), "label": h["label"],
                        "ee_initial": int(h["ee_initial"]), **(schedule_meta or {})},
           "tie": {"pre": tp, "post": tq}, "n8": n8, "n_bouts": int(n_bouts), "grid": [float(a) for a in grid],
           "net_class": type(net).__name__}
    if hasattr(net, "diag"):
        rec["diag"] = {k: [[float(x) for x in b] for b in v] for k, v in net.diag.items()}
    rec["wall_s"] = time.time() - t0
    raw = {f"{arm}__W_ff": net.state["W_ff"].astype(np.float32), f"{arm}__devprobe_adult": dpa}
    return rec, raw


# ----------------------------------------------------------------------------------------------------------------- #
# the adult phase (PLAN.md section 7.1)
# ----------------------------------------------------------------------------------------------------------------- #
def adult_epoch(net, eta, R_trace, Xhat):
    """One adult epoch: E50.repair_epoch(net, "A1_rate_radial", ..., prune=False) with dev.plasticity_gain replaced
    by eta (eta None: the schedule's own gain at 500 pcw), as exp72c._adult_epoch does."""
    cfg = net.cfg
    dev = net.schedule.state_at(E50.REPAIR_PCW)
    if eta is not None:
        dev = replace(dev, plasticity_gain=float(eta))
    stdp = net._stdp_dict()
    acc = {"rateE": [], "rateI": [], "gE": [], "gI": []}
    Q_dummy = np.zeros((cfg.N_E, cfg.n_patterns))
    for _ in range(E50.N_BOUTS):
        stim = net.env.bout(E50.REPAIR_PCW, cfg.dt, net.rng)
        res = run_bout(net.state, stim, dev, net.bio, stdp, cfg.dt, seed=int(net.rng.integers(2 ** 31 - 1)))
        R_trace *= (1.0 - E50.EMA_BETA)
        R_trace += E50.EMA_BETA * res["resp"]
        threshold_homeostasis(net.state, res["spike_counts"], res["dur_s"], target_E=cfg.target_rate,
                              target_I=cfg.target_rate_I, rate=cfg.theta_rate)
        E50.apply_controller("A1_rate_radial", net.state, cfg, net.rng, res["spike_counts"], res["dur_s"], R_trace,
                             Xhat, 0.0, Q_dummy, net.env.pattern_centers)
        recurrent_hebb(net.state, res["resp"], eta=dev.plasticity_gain, rate=cfg.hebb_rate, wmax=cfg.wmax_rec)
        acc["rateE"].append(res["rateE"]); acc["rateI"].append(res["rateI"])
        acc["gE"].append(res["mean_gE_E"]); acc["gI"].append(res["mean_gI_E"])
    probe = net.probe_map(dev_override=dev)
    return {"rateE": float(np.mean(acc["rateE"])), "rateI": float(np.mean(acc["rateI"])),
            "ei_ratio": M.ei_conductance_ratio(float(np.mean(acc["gE"])), float(np.mean(acc["gI"]))),
            "selectivity": float(probe["mean_selectivity"]), "resp": probe["resp"]}


def adult_phase(net, snap, eta, n_epochs):
    E50.restore(net, snap)
    R = np.zeros((net.cfg.N_E, net.cfg.n_patterns))
    Xhat = E50.unit_patterns(net.env)
    traj = [adult_epoch(net, eta, R, Xhat) for _ in range(n_epochs)]
    n_ad = min(E50.N_ADULT, n_epochs)
    last = to_counts(np.stack([e["resp"] for e in traj[-n_ad:]]))
    adult = {"sel": _finite(np.mean([e["selectivity"] for e in traj[-n_ad:]])),
             "rateE": _finite(np.mean([e["rateE"] for e in traj[-n_ad:]])),
             "rateI": _finite(np.mean([e["rateI"] for e in traj[-n_ad:]])),
             "ei_ratio": _finite(np.mean([e["ei_ratio"] for e in traj[-n_ad:]]))}
    s_re = sharp_from(last)
    n8 = {"recomputed": s_re, "equal": bool(adult["sel"] is not None and s_re == adult["sel"])}
    if not n8["equal"]:
        raise RuntimeError("N8 (adult phase) failed")
    tq = tie_post(net)
    if not tq["pass"]:
        raise RuntimeError("TIE post check failed after the adult phase")
    rec = {"eta": float(eta), "n_epochs": int(n_epochs), "sel_traj": [_finite(e["selectivity"]) for e in traj],
           "rateE_traj": [_finite(e["rateE"]) for e in traj], "rateI_traj": [_finite(e["rateI"]) for e in traj],
           "ei_traj": [_finite(e["ei_ratio"]) for e in traj], "adult": adult, "n8": n8, "tie_post": tq}
    return rec, net.state["W_ff"].astype(np.float32), last


def eta_tag(eta) -> str:
    return f"eta{float(eta):g}"


# ----------------------------------------------------------------------------------------------------------------- #
# jobs: one (spec, seed) per job, every arm of the spec
# ----------------------------------------------------------------------------------------------------------------- #
def spec_arms(spec: str) -> tuple:
    if spec in ("A4c", "A4decl"):
        return ("H_typ", "H_clock", "H_lag", "H_dose")
    if spec == "adult":
        return ADULT_ARMS
    if spec == "ts.45":
        return ("clock45", "lag45", "dose45")
    return ARMS4


_DECL = {}


def declared_record(arm, seed):
    if not _DECL:
        for r in json.load(open(DECLARED_JSON))["records"]:
            _DECL[(r["arm"], int(r["seed"]))] = r
    return _DECL.get((arm, int(seed)))


def job_spec(spec, seed, grid, n_epochs, set_name="TEST"):
    recs, raw, info = [], {}, {}
    if spec in ("A4c", "A4decl"):
        which = "corrected" if spec == "A4c" else "declared"
        for arm in spec_arms(spec):
            net, f, meta = build_a4(which, arm[2:], seed)
            r, w = develop_record(net, f, grid, N_BOUTS, spec, arm, seed, meta)
            recs.append(r); raw.update(w)
        return recs, raw, info
    if spec == "adult":
        info["X_typ"] = x_typ()
        info["etas"] = list(ETAS)
        info["dose_fraction"] = {eta_tag(e): float(n_epochs * e / info["X_typ"]) for e in ETAS}
        for arm in ADULT_ARMS:
            net, f = build70(arm, seed)
            r, w = develop_record(net, f, grid, N_BOUTS, spec, arm, seed, {"builder": "H.build"})
            if set_name in ("D20", "D40"):
                # PLAN.md section 7.1: on D20 the developments equal the declared records exactly (a gate per seed)
                dr = declared_record(arm, seed)
                g_sharp = bool(dr is not None and dr["adult"]["mean_selectivity"] == r["adult"]["mean_selectivity"])
                r["gate_declared"] = {"adult_sharpness_equal": g_sharp,
                                      "whole_record_equal": bool(dr is not None and _same_on_ref_keys(r, dr))}
                if not g_sharp:
                    raise RuntimeError(f"gate failed: {arm} seed {seed} differs from the declared record")
            snap = E50.snapshot(net)
            r["adult_phases"] = []
            for eta in ETAS:
                ph, W, last = adult_phase(net, snap, eta, n_epochs)
                r["adult_phases"].append(ph)
                w[f"{arm}__{eta_tag(eta)}__W_ff"] = W
                w[f"{arm}__{eta_tag(eta)}__probe_last3"] = last
            recs.append(r); raw.update(w)
        return recs, raw, info
    G, meta = spec_grounding(spec)
    sd = schedule_descr(G)
    info["schedule"] = sd
    for arm in spec_arms(spec):
        if arm.startswith("lag") and not sd["onsets_bracketed_1_300"]:
            recs.append({"spec": spec, "arm": arm, "seed": int(seed), "not_available":
                         "an onset could not be bracketed on [1, 300] pcw (PLAN.md section 7.3)"})
            continue
        sched, f = E72A.build_arm_schedule(arm, grid, custom_grounding=G)
        net = build72(sched, seed)
        r, w = develop_record(net, f, grid, N_BOUTS, spec, arm, seed, {**meta, "builder": "E72A.build_arm_schedule"})
        recs.append(r); raw.update(w)
    return recs, raw, info


def stamps_for_job(base: dict) -> dict:
    return {**base, "module_sha256": module_hashes()}


def run_job(args):
    """Worker entry. Writes results/exp75_raw_<set>/<spec>/seed<N>.json and .npz (or the next free version)."""
    set_name, spec, seed, out_root, grid, n_epochs, base_stamps = args
    t0 = time.time()
    start = utc_now()
    fp0 = fingerprint()
    status, err = "ok", None
    try:
        recs, raw, info = job_spec(spec, seed, np.asarray(grid, float), n_epochs, set_name)
    except Exception:
        recs, raw, info = [], {}, {}
        status, err = "failed", traceback.format_exc()
    fp_ok = fingerprint() == fp0
    if not fp_ok:
        status, err = "failed", (err or "") + "\nshared-state fingerprint changed during the job"
    rec = {"experiment": EXPERIMENT, "role": ROLE, "set": set_name, "spec": spec, "seed": int(seed),
           "arms": list(spec_arms(spec)), "stamps": stamps_for_job(base_stamps), "records": recs, "status": status,
           "error": err, "info": info, "start_utc": start, "end_utc": utc_now(), "wall_s": time.time() - t0,
           "fingerprint_ok": fp_ok, "pid": os.getpid(),
           "checks": {"tie": all(r.get("tie", {}).get("pre", {}).get("pass", True) and
                                 r.get("tie", {}).get("post", {}).get("pass", True) for r in recs),
                      "n8": all(r.get("n8", {}).get("equal", True) for r in recs)}}
    d = os.path.join(out_root, f"exp75_raw_{set_name}", spec)
    path = next_free(d, seed)
    if raw:
        rec["raw_file"] = os.path.basename(path) + ".npz"
        b = npz_bytes(raw)
        rec["raw_sha256"] = sha256_bytes(b)
        write_new(path + ".npz", b)
    write_new(path + ".json", json_bytes(rec))
    return {"set": set_name, "spec": spec, "seed": int(seed), "status": status, "wall_s": rec["wall_s"],
            "file": path + ".json", "error": (err or "")[-1500:]}


def next_free(d, seed) -> str:
    base = os.path.join(d, f"seed{seed}")
    if not os.path.exists(base + ".json"):
        return base
    k = 2
    while os.path.exists(f"{base}.v{k}.json"):
        k += 1
    return f"{base}.v{k}"


def job_file_ok(path: str, stamps: dict) -> bool:
    """PLAN.md section 4.6 content check: every N9 field, status ok, and the plan, amendments, lock-file and script
    stamps equal the current ones."""
    try:
        r = json.load(open(path))
    except Exception:
        return False
    if any(k not in r for k in N9_JOB) or r["status"] != "ok":
        return False
    st = r["stamps"]
    for k in ("plan_sha256", "amendments_sha256", "lock_sha256"):
        if st.get(k) != stamps.get(k):
            return False
    cur = module_hashes()
    for p, h in st.get("module_sha256", {}).items():
        now = cur.get(p) or (sha256_file(os.path.join(ROOT, p)) if os.path.exists(os.path.join(ROOT, p)) else None)
        if now != h:
            return False
    for rr in r["records"]:
        if "not_available" in rr:
            continue
        if any(k not in rr for k in N9_DEV):
            return False
        for ph in rr.get("adult_phases", []):
            if any(k not in ph for k in N9_ADULT):
                return False
    if r.get("raw_file"):
        p = os.path.join(os.path.dirname(path), r["raw_file"])
        if not os.path.exists(p) or sha256_file(p) != r.get("raw_sha256"):
            return False
    return True


def existing_ok(out_root, set_name, spec, seed, stamps):
    d = os.path.join(out_root, f"exp75_raw_{set_name}", spec)
    cands = sorted(glob.glob(os.path.join(d, f"seed{seed}.json")) + glob.glob(os.path.join(d, f"seed{seed}.v*.json")))
    return [c for c in cands if job_file_ok(c, stamps)]


# ----------------------------------------------------------------------------------------------------------------- #
# FIT0 (PLAN.md section 7.3): schedule only, no network
# ----------------------------------------------------------------------------------------------------------------- #
def _bound_flags(g, lo_age, hi_age) -> dict:
    lo, hi = math.log2(lo_age), math.log2(hi_age)
    f = {}
    for gene, mid, sl in (("kcc2", g.kcc2_midpoint_pcw, g.kcc2_slope), ("nkcc1", g.nkcc1_midpoint_pcw, g.nkcc1_slope)):
        lm = math.log2(mid)
        f[f"{gene}_mid_on_bound"] = bool(abs(lm - lo) < 1e-6 or abs(lm - hi) < 1e-6)
        f[f"{gene}_slope_on_bound"] = bool(abs(sl - 0.3) < 1e-6 or abs(sl - 40.0) < 1e-6)
    return f


def fit_record(g) -> dict:
    """Parameters and flags of one FitGrounding fit."""
    p = {"kcc2_midpoint_pcw": float(g.kcc2_midpoint_pcw), "kcc2_slope": float(g.kcc2_slope),
         "nkcc1_midpoint_pcw": float(g.nkcc1_midpoint_pcw), "nkcc1_slope": float(g.nkcc1_slope)}
    nk_fb = bool(g.nkcc1_midpoint_pcw == g.kcc2_midpoint_pcw * 0.7 and g.nkcc1_slope == g.kcc2_slope)
    out = {"params": p, "kcc2_fallback": bool(g.flag_canonical), "nkcc1_fallback": nk_fb,
           "archetype_loader_tried": bool(g.flag_archetype_tried),
           "n_ages": None if g.ages is None else int(len(g.ages)),
           "age_min": None if g.ages is None else float(np.min(g.ages)),
           "age_max": None if g.ages is None else float(np.max(g.ages))}
    if g.ages is not None:
        out.update(_bound_flags(g, float(np.min(g.ages)), float(np.max(g.ages))))
    out["available"] = bool(not out["kcc2_fallback"] and not out["archetype_loader_tried"] and g.ages is not None)
    return out


def load_tables():
    """The gene table and the sample metadata matched by column order (check: age labels agree in all rows)."""
    import pandas as pd
    df = pd.read_csv(GENES_CSV)
    with zipfile.ZipFile(GENES_ZIP) as z:
        meta = pd.read_csv(io.BytesIO(z.read("columns_metadata.csv")))
    ok = len(df) == len(meta) == 524 and bool((df["age_label"].astype(str).str.strip().values ==
                                               meta["age"].astype(str).str.strip().values).all())
    return df, meta, ok


def write_table(df, path) -> str:
    """A derived table in the gene table's own format, for BrainSpanGrounding's genes_path argument."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    return sha256_file(path)


def linear_fit(g) -> dict:
    """`linear` (table only): the baseline steps 1-6, then rising/falling logistics in linear age (bounds: midpoint
    within the age range, slope 1e-4 to 10 per week; start 45 pcw, 0.1)."""
    from scipy.optimize import curve_fit
    rise = lambda a, mid, k: 1.0 / (1.0 + np.exp(-np.clip(k * (a - mid), -60.0, 60.0)))  # noqa: E731
    fall = lambda a, mid, k: 1.0 - rise(a, mid, k)  # noqa: E731
    ages = np.asarray(g.ages, float)
    out = {}
    for name, fn, y in (("kcc2", rise, minmax(g.late_archetype)), ("nkcc1", fall, minmax(g.early_archetype))):
        try:
            popt, _ = curve_fit(fn, ages, y, p0=[45.0, 0.1], bounds=([ages.min(), 1e-4], [ages.max(), 10.0]),
                                maxfev=20000)
            out[name] = {"midpoint_pcw": float(popt[0]), "slope_per_week": float(popt[1])}
        except Exception as e:
            out[name] = {"failed": f"{type(e).__name__}"}
    return out


def fit_landmarks(p: dict, name: str) -> dict:
    G = param_grounding(p, name)
    T = E72A.make_sched(0.0, custom_grounding=G)
    sd = schedule_descr(G)
    return {"typ_onset_pcw": sd["onset_typ_pcw"], "onset_shift_45_wk": sd["onset_shift_wk"],
            "onsets_bracketed_1_300": sd["onsets_bracketed_1_300"],
            "typ_Egaba_20": float(T.E_gaba(20.0)), "typ_Egaba_28p3": float(T.E_gaba(28.3)),
            "typ_Egaba_45p8": float(T.E_gaba(45.8)), "typ_gain_share_below_46": sd["typ_gain_share_below_46"],
            "kcc2_midpoint_before_60pcw_brake": bool(p["kcc2_midpoint_pcw"] < 60.0)}


def age_window_history() -> dict:
    """PLAN.md section 7.3: the age window's history from git (read-only), no run."""
    def g(*a):
        return subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True, text=True).stdout
    out = {}
    for c in ("3909be1", "616ff86"):
        full = g("rev-parse", c).strip()
        date = g("log", "-1", "--format=%ad", "--date=iso", c).strip()
        src = g("show", f"{c}:gabaswitch/brainspan.py")
        prov = g("show", f"{c}:data/brainspan_chloride/PROVENANCE.md")
        lines = [ln for ln in src.splitlines() if "genes_dev_max_pcw" in ln and ":" in ln and "float" in ln]
        out[c] = {"commit": full, "date": date, "brainspan_py_sha256": sha256_bytes(src.encode()),
                  "genes_dev_max_pcw_lines": lines, "provenance_md_sha256": sha256_bytes(prov.encode()),
                  "provenance_md_window_lines": [ln for ln in prov.splitlines()
                                                 if "300" in ln or "window" in ln.lower() or "cutoff" in ln.lower()]}
    cur = open(os.path.join(ROOT, "gabaswitch", "brainspan.py")).read().splitlines()
    out["working_tree"] = {"brainspan_py_lines_94_102": cur[93:102],
                           "provenance_md_diff_head": g("diff", "HEAD", "--", "data/brainspan_chloride/PROVENANCE.md"),
                           "provenance_md_correction_note": [ln for ln in open(os.path.join(
                               ROOT, "data", "brainspan_chloride", "PROVENANCE.md")).read().splitlines()
                               if "orrection" in ln]}
    return out


def run_fit0(stamps: dict, out_path: str, tmpdir: str, n_boot: int = N_DONOR_BOOT) -> dict:
    t0 = time.time()
    import pandas as pd
    df, meta, labels_ok = load_tables()
    res = {"experiment": "exp75_FIT0", "role": ROLE, "stamps": stamps, "start_utc": utc_now(),
           "inputs_sha256": {"brainspan_chloride_genes.csv": sha256_file(GENES_CSV),
                             "brainspan_genes_matrix.zip": sha256_file(GENES_ZIP)},
           "check_age_labels_agree_524": labels_ok, "fits": {}, "derived_tables": {}}
    if not labels_ok:
        res["status"] = "failed: the age labels do not agree"
        return res
    # F0: the baseline through the class itself
    base_cls = BrainSpanGrounding()
    base_fit = FitGrounding()
    g0 = grounding()
    attrs = ("kcc2_midpoint_pcw", "kcc2_slope", "nkcc1_midpoint_pcw", "nkcc1_slope")
    res["F0"] = {"pass": all(getattr(base_cls, a) == getattr(g0, a) == getattr(base_fit, a) for a in attrs),
                 "baseline": fit_record(base_fit)}
    res["fits"]["baseline"] = fit_record(base_fit)
    # F0b: the derived-table path (write the full table, read it through genes_path) reproduces the baseline
    p_full = os.path.join(tmpdir, "table_full.csv")
    write_table(df[["pcw", "age_label", "SLC12A5_KCC2_rpkm", "SLC12A2_NKCC1_rpkm"]], p_full)
    gfull = FitGrounding(genes_path=p_full)
    res["F0b_table_path"] = {"pass": all(getattr(gfull, a) == getattr(g0, a) for a in attrs)}
    # single changes
    single = {"smooth1": dict(smooth_window=1), "smooth3": dict(smooth_window=3), "smooth7": dict(smooth_window=7),
              "cut60": dict(genes_dev_max_pcw=60.0), "cut100": dict(genes_dev_max_pcw=100.0),
              "cut150": dict(genes_dev_max_pcw=150.0), "cut1000": dict(genes_dev_max_pcw=1000.0),
              "all_ages": dict(genes_dev_max_pcw=None)}
    for name, kw in single.items():
        res["fits"][name] = {**fit_record(FitGrounding(**kw)), "settings": {k: v for k, v in kw.items()}}
    res["fits"]["linear"] = {"table_only": True, "fit": linear_fit(base_fit),
                             "note": "logistic in linear age; the model's curve is logistic in log2 age"}
    cols = ["pcw", "age_label", "SLC12A5_KCC2_rpkm", "SLC12A2_NKCC1_rpkm"]
    dfm = df[cols].copy()
    dfm["donor_id"] = meta["donor_id"].values
    dfm["structure_acronym"] = meta["structure_acronym"].values
    derived = {}
    derived["neocortex"] = dfm[dfm["structure_acronym"].isin(NEOCORTEX)][cols]
    out_donor = dfm[dfm["donor_id"] == OUTLIER_DONOR]
    derived["no12979"] = dfm[dfm["donor_id"] != OUTLIER_DONOR][cols]
    b38 = dfm[cols].copy()
    post = b38["age_label"].astype(str).str.contains("mos|yrs|month|year", case=False, regex=True)
    b38.loc[post, "pcw"] = b38.loc[post, "pcw"] - 2.0
    derived["birth38"] = b38
    res["derived_tables"]["no12979_removed"] = {"n": int(len(out_donor)), "donor_name": sorted(set(
        meta.loc[meta["donor_id"] == OUTLIER_DONOR, "donor_name"].astype(str))),
        "age": sorted(set(out_donor["age_label"].astype(str)))}
    res["derived_tables"]["birth38_n_shifted"] = int(post.sum())
    res["derived_tables"]["birth38_labels_shifted"] = sorted(set(b38.loc[post, "age_label"].astype(str)))
    tdir = os.path.join(RUNLOG, "derived_tables") if not tmpdir.startswith("/tmp") else os.path.join(tmpdir, "derived")
    for name, t in derived.items():
        p = os.path.join(tdir, f"genes_{name}.csv")
        if os.path.exists(p):
            if sha256_file(p) != sha256_bytes(t.to_csv(index=False).encode()):
                raise RuntimeError(f"{p} exists with other content; never overwritten")
        else:
            write_table(t, p)
        res["derived_tables"][name] = {"path": os.path.relpath(p, ROOT) if p.startswith(ROOT) else p,
                                       "sha256": sha256_file(p), "n_samples": int(len(t))}
        res["fits"][name] = {**fit_record(FitGrounding(genes_path=p)), "table": name}
    # donor bootstrap
    young = dfm[dfm["pcw"] <= 300.0]
    donors = sorted(int(d) for d in young["donor_id"].unique())
    rng = np.random.default_rng([BOOT_SEED, h8("exp75|FIT0|donor_boot")])
    idx = rng.integers(0, len(donors), size=(n_boot, len(donors)))
    per_donor = {d: young[young["donor_id"] == d][cols] for d in donors}
    tmpf = os.path.join(tmpdir, "boot_table.csv")
    boots = []
    for b in range(n_boot):
        t = pd.concat([per_donor[donors[i]] for i in idx[b]], ignore_index=True)
        t.to_csv(tmpf, index=False)
        try:
            gb = FitGrounding(genes_path=tmpf)
            fr = fit_record(gb)
            fr["error"] = None
        except Exception as e:
            fr = {"error": type(e).__name__, "available": False}
        fr["kcc2_mid_on_bound"] = fr.get("kcc2_mid_on_bound", False)
        fr["failed"] = bool(fr["error"] is not None or fr.get("kcc2_fallback") or fr.get("archetype_loader_tried")
                            or fr["kcc2_mid_on_bound"])
        boots.append(fr)
    ok = [i for i, r in enumerate(boots) if not r["failed"]]
    keep = [i for i, r in enumerate(boots) if r["error"] is None and not r.get("kcc2_fallback")
            and not r.get("archetype_loader_tried")]

    def ostat(ids, key):
        if not ids:
            return None
        vals = np.array([boots[i]["params"][key] for i in ids], float)
        order = np.argsort(vals, kind="stable")
        lo_r, hi_r = math.ceil(0.025 * len(ids)), math.ceil(0.975 * len(ids))
        return {"lo": float(vals[order[lo_r - 1]]), "hi": float(vals[order[hi_r - 1]]), "rank_lo": lo_r,
                "rank_hi": hi_r, "n": len(ids), "lo_index": int(ids[order[lo_r - 1]]),
                "hi_index": int(ids[order[hi_r - 1]])}
    bs = {"B": n_boot, "n_donors": len(donors), "donor_ids_ascending": donors,
          "stream": f"default_rng([{BOOT_SEED}, h('exp75|FIT0|donor_boot')])",
          "resample_rule": "idx = rng.integers(0, n_donors, size=(B, n_donors)); row b lists the donors of resample b",
          "n_ok": len(ok), "n_failed": n_boot - len(ok),
          "n_errors": sum(1 for r in boots if r["error"] is not None),
          "n_kcc2_fallback": sum(1 for r in boots if r.get("kcc2_fallback")),
          "n_nkcc1_fallback": sum(1 for r in boots if r.get("nkcc1_fallback")),
          "n_kcc2_mid_on_bound": sum(1 for r in boots if r.get("kcc2_mid_on_bound")),
          "n_kcc2_slope_on_bound": sum(1 for r in boots if r.get("kcc2_slope_on_bound")),
          "n_nkcc1_mid_on_bound": sum(1 for r in boots if r.get("nkcc1_mid_on_bound")),
          "n_nkcc1_slope_on_bound": sum(1 for r in boots if r.get("nkcc1_slope_on_bound")),
          "failed_share_above_5pct": bool((n_boot - len(ok)) > 0.05 * n_boot),
          "interval_ok": {k: ostat(ok, k) for k in ("kcc2_midpoint_pcw", "kcc2_slope", "nkcc1_midpoint_pcw",
                                                   "nkcc1_slope")},
          "interval_bounds_kept": {k: ostat(keep, k) for k in ("kcc2_midpoint_pcw", "kcc2_slope",
                                                              "nkcc1_midpoint_pcw", "nkcc1_slope")},
          "per_resample": [{"params": r.get("params"), "failed": r["failed"], "error": r["error"],
                            "kcc2_fallback": r.get("kcc2_fallback"), "nkcc1_fallback": r.get("nkcc1_fallback"),
                            "kcc2_mid_on_bound": r.get("kcc2_mid_on_bound"),
                            "kcc2_slope_on_bound": r.get("kcc2_slope_on_bound"),
                            "nkcc1_mid_on_bound": r.get("nkcc1_mid_on_bound"),
                            "nkcc1_slope_on_bound": r.get("nkcc1_slope_on_bound")} for r in boots],
          "resample_index_sha256": sha256_bytes(idx.astype(np.int64).tobytes())}
    iv = bs["interval_ok"]["kcc2_midpoint_pcw"]
    bs["boot_lo"] = boots[iv["lo_index"]]["params"] if iv else None
    bs["boot_hi"] = boots[iv["hi_index"]]["params"] if iv else None
    bs["boot_lo_hi_label"] = ("fits at the ends of the KCC2 midpoint's interval (the resamples at ranks rank_lo and "
                              "rank_hi), not an interval of any deficit")
    res["donor_bootstrap"] = bs
    # FIT1 parameter sets, in the plan's order; a fit that fell back is not available
    f1 = {}
    for name in FIT1_ORDER:
        if name in ("boot_lo", "boot_hi"):
            f1[name] = bs[name]
        else:
            fr = res["fits"][name]
            f1[name] = fr["params"] if fr["available"] else None
    res["fit1_params"] = f1
    res["landmarks"] = {}
    for name, fr in res["fits"].items():
        if name == "linear" or not fr.get("available"):
            continue
        res["landmarks"][name] = fit_landmarks(fr["params"], name)
    for name in ("boot_lo", "boot_hi"):
        if f1[name] is not None:
            res["landmarks"][name] = fit_landmarks(f1[name], name)
    res["age_window_history"] = age_window_history()
    res["end_utc"] = utc_now()
    res["wall_s"] = time.time() - t0
    res["status"] = "ok"
    return res


# ----------------------------------------------------------------------------------------------------------------- #
# block 1: checks (PLAN.md sections 5, 7)
# ----------------------------------------------------------------------------------------------------------------- #
def strip_rec(r: dict, keys=("adult", "traj", "w_sel_traj", "theta_at_clip_traj")) -> dict:
    return json.loads(json.dumps(_jsonable({k: r.get(k) for k in keys})))


def same_dev(a: dict, b: dict, keys=("adult", "traj", "w_sel_traj", "theta_at_clip_traj", "thr_traj")) -> bool:
    return strip_rec(a, keys) == strip_rec(b, keys)


def check_job(args):
    """One check job in a worker; returns a dict of outcomes (no value enters a paper file)."""
    name, seed, grid, n_epochs = args
    grid = np.asarray(grid, float)
    t0 = time.time()
    out = {"check": name, "seed": int(seed)}
    try:
        if name == "REPRO":
            arch = json.load(open(EXP45_JSON))["adult_per_seed"]
            ok = True
            for arm, d in (("typ", 0), ("clock20", 20), ("clock45", 45), ("clock60", 60)):
                net, f = build70(arm, seed)
                r, _ = develop_record(net, f, grid, N_BOUTS, "repro", arm, seed)
                same = all(r["adult"][m] == arch[str(seed)][str(d)][m] for m in ("mean_selectivity", "ei_ratio",
                                                                                   "rateE"))
                out[arm] = same
                ok &= same
            out["pass"] = bool(ok)
        elif name == "AD1":
            ok = True
            for arm in ADULT_ARMS:
                net, f = build70(arm, seed)
                develop_record(net, f, grid, N_BOUTS, "ad1", arm, seed)
                snap = E50.snapshot(net)
                Xhat = E50.unit_patterns(net.env)
                R = np.zeros((net.cfg.N_E, net.cfg.n_patterns))
                mine = adult_epoch(net, None, R, Xhat)
                st_m = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in net.state.items()}
                rng_m = copy.deepcopy(net.rng.bit_generator.state)
                E50.restore(net, snap)
                R2 = np.zeros((net.cfg.N_E, net.cfg.n_patterns))
                ref = E50.repair_epoch(net, "A1_rate_radial", R2, Xhat, 0.0, np.zeros_like(R2), prune=False)
                same = (mine["selectivity"] == ref["selectivity"] and mine["rateE"] == ref["rateE"] and
                        mine["ei_ratio"] == ref["ei_ratio"] and np.array_equal(mine["resp"], ref["resp"]) and
                        rng_m == net.rng.bit_generator.state and np.array_equal(R, R2) and
                        all((np.array_equal(st_m[k], net.state[k]) if isinstance(st_m[k], np.ndarray)
                             else st_m[k] == net.state[k]) for k in st_m))
                out[arm] = bool(same)
                ok &= same
            out["pass"] = bool(ok)
        elif name == "AD2":
            e72 = json.load(open(EXP72C_JSON))["adult_ongoing_stdp"]
            ps = [p for p in e72["per_seed"] if int(p["seed"]) == int(seed)][0]
            net, f = build70("clock45", seed)
            develop_record(net, f, grid, N_BOUTS, "ad2", "clock45", seed)
            snap = E50.snapshot(net)
            ok = True
            for eta, tag in ((0.05, "del_eta0.05"), (0.10, "del_eta0.10")):
                ph, _, _ = adult_phase(net, snap, eta, n_epochs)
                a = ps["arms"][tag]
                s_end = ph["adult"]["sel"] == a["sel_end"]
                s_traj = ph["sel_traj"] == [float(x) for x in a["sel_trajectory"]]
                out[tag] = {"sel_end_equal": bool(s_end), "sel_trajectory_equal": bool(s_traj),
                            "max_abs_diff_traj": float(np.max(np.abs(np.array(ph["sel_traj"], float) -
                                                                       np.array(a["sel_trajectory"], float))))}
                ok &= s_end
            out["pass"] = bool(ok)
        elif name == "HC1":
            x = json.load(open(EXP70X_JSON))
            T = {(r["arm"], r["seed"]): r for r in x["records"] if r["arm"] in ("H_typ", "H_clock")}
            ok = True
            for arm in ("H_typ", "H_clock"):
                net, f, meta = build_a4("declared", arm[2:], seed)
                r, _ = develop_record(net, f, grid, N_BOUTS, "hc1", arm, seed, meta)
                # the exp70x record has no rateI in adult and no ee_alive in traj: compare on its own keys
                same = _same_on_ref_keys(r, T[(arm, seed)])
                out[arm] = bool(same)
                ok &= same
            out["d_m_declared_equals_exp70x"] = bool(a4_grounding("declared")[1] == x["d_m"])
            ok &= out["d_m_declared_equals_exp70x"]
            out["pass"] = bool(ok)
        elif name == "HC2":
            recs = {}
            for arm in ("H_typ", "H_lag", "H_dose"):
                net, f, meta = build_a4("corrected", arm[2:], seed, delay0=(arm != "H_typ"))
                recs[arm], _ = develop_record(net, f, grid, N_BOUTS, "hc2", arm, seed, meta)
            out["H_lag@0"] = same_dev(recs["H_lag"], recs["H_typ"])
            out["H_dose@0"] = same_dev(recs["H_dose"], recs["H_typ"])
            out["pass"] = bool(out["H_lag@0"] and out["H_dose@0"])
        elif name == "TL1":
            ok = True
            for arm in ("typ", "clock45"):
                sched, f = E72A.build_arm_schedule(arm, grid, custom_grounding=LagGrounding(grounding(), 0.0))
                r1, _ = develop_record(build72(sched, seed), f, grid, N_BOUTS, "tl1", arm, seed)
                net, f0 = build70(arm, seed)
                r0, _ = develop_record(net, f0, grid, N_BOUTS, "tl1-ref", arm, seed)
                out[arm] = same_dev(r1, r0)
                ok &= out[arm]
            out["pass"] = bool(ok)
        elif name == "TS1":
            sched, f = E72A.build_arm_schedule("clock0", grid, custom_grounding=ShiftGrounding(grounding()))
            r1, _ = develop_record(build72(sched, seed), f, grid, N_BOUTS, "ts1", "clock0", seed)
            net, f0 = build70("typ", seed)
            r0, _ = develop_record(net, f0, grid, N_BOUTS, "ts1-ref", "typ", seed)
            out["shift0_equals_typ"] = same_dev(r1, r0)
            out["pass"] = bool(out["shift0_equals_typ"])
        elif name == "CPG":
            g = grounding()
            n500 = float(g.nkcc1(500.0))
            npre = float(np.mean(g.nkcc1(GRID[:7])))
            ok = True
            for spec, kind in (("nkcc1.flat0.1517", "e72a"), ("nkcc1.flat0.3704", "flat_premean"),
                               ("nkcc1.rising", "rising_brainspan")):
                G, _ = spec_grounding(spec)
                for arm in ARMS4:
                    sched, f = E72A.build_arm_schedule(arm, grid, custom_grounding=G)
                    mine, _ = develop_record(build72(sched, seed), f, grid, N_BOUTS, spec, arm, seed)
                    if kind == "e72a":
                        ref = E72A._run_dev_job((f"cpg_{arm}", seed, {"arm": arm, "grid": list(map(float, grid)),
                                                                      "n_bouts": N_BOUTS, "flat_nkcc1_n0": n500}))
                        same = ("failed" not in ref and
                                all(ref["adult"][m] == mine["adult"][m] for m in ("mean_selectivity", "ei_ratio",
                                                                                   "rateE")) and
                                ref["traj_sel"] == mine["traj"]["mean_selectivity"] and
                                ref["traj_rateE"] == mine["traj"]["rateE"])
                    else:
                        ref = E73A._run_nk_job((f"cpg_{arm}", seed, arm, list(map(float, grid)), N_BOUTS, kind, npre))
                        same = ("failed" not in ref and
                                all(ref["adult"][m] == mine["adult"][m] for m in ("mean_selectivity", "ei_ratio",
                                                                                   "rateE", "rateI")) and
                                ref["pre_sel"] == [mine["traj"]["mean_selectivity"][i] for i in
                                                   range(len(mine["prenatal"]["ages"]))] and
                                ref["pre_rateE"] == mine["prenatal"]["rateE"] and
                                ref["pre_rateI"] == mine["prenatal"]["rateI"])
                    out[f"{spec}|{arm}"] = bool(same)
                    ok &= same
            out["compared"] = ("E72A._run_dev_job: adult values, traj_sel, traj_rateE; E73A._run_nk_job: adult values "
                               "(with rateI), pre_sel, pre_rateE, pre_rateI (it stores no full trajectory)")
            out["pass"] = bool(ok)
        else:
            raise KeyError(name)
    except Exception:
        out["pass"] = False
        out["error"] = traceback.format_exc()[-2000:]
    out["wall_s"] = time.time() - t0
    return out


def _same_on_ref_keys(mine: dict, ref: dict) -> bool:
    """Bit identity on the reference record's own fields (adult, traj, w_sel_traj, theta_at_clip_traj), after a JSON
    round trip, as exp70x's _same does."""
    rr = json.loads(json.dumps(ref))
    mm = json.loads(json.dumps(_jsonable(mine)))
    if set(rr["adult"]) - set(mm["adult"]) or set(rr["traj"]) - set(mm["traj"]):
        return False
    return (all(mm["adult"][k] == rr["adult"][k] for k in rr["adult"]) and
            all(mm["traj"][k] == rr["traj"][k] for k in rr["traj"]) and
            mm["w_sel_traj"] == rr["w_sel_traj"] and mm["theta_at_clip_traj"] == rr["theta_at_clip_traj"])


def schedule_checks() -> dict:
    """HC3, F1, TS1 (schedule part), A4c constants and the onset brackets of 6(b) and 6(e)."""
    out = {}
    G, d, br, n0 = a4_grounding("corrected")
    sh = primary_shift()
    t0 = H.onset(X.schedule_with(G, 0.0))
    out["A4c"] = {"input": a4c_input(), "n0": n0, "n0_check": bool(abs(n0 - DECLARED_N0) < 1e-5),
                  "primary_shift": sh, "primary_shift_check": bool(abs(sh - DECLARED_SHIFT) < 1e-3),
                  "d_m_corrected": d, "root_bracket": br, "typ_onset_corrected": t0,
                  "typ_Egaba_20": float(X.schedule_with(G, 0.0).E_gaba(20.0)),
                  "typ_Egaba_500": float(X.schedule_with(G, 0.0).E_gaba(500.0)),
                  "HC3_residual": (None if d is None else float(H.onset(X.schedule_with(G, d)) - t0 - sh))}
    out["A4c"]["HC3"] = bool(d is not None and abs(out["A4c"]["HC3_residual"]) < 1e-6)
    Gd, dd, _, _ = a4_grounding("declared")
    out["A4c"]["d_m_declared_recomputed"] = dd
    g = grounding()
    pg = param_grounding({a: getattr(g, a) for a in ("kcc2_midpoint_pcw", "kcc2_slope", "nkcc1_midpoint_pcw",
                                                     "nkcc1_slope")}, "baseline")
    f1 = all(np.array_equal(np.asarray(pg.kcc2(a, delay_weeks=dd_)), np.asarray(g.kcc2(a, delay_weeks=dd_))) and
             np.array_equal(np.asarray(pg.chloride_maturation(a, delay_weeks=dd_)),
                            np.asarray(g.chloride_maturation(a, delay_weeks=dd_))) and
             np.array_equal(np.asarray(pg.nkcc1(a)), np.asarray(g.nkcc1(a)))
             for a in GRID for dd_ in (0.0, 45.0))
    out["F1"] = bool(f1)
    ts = ShiftGrounding(g)
    f = lambda t: float(ts.kcc2(t, delay_weeks=TS_SHIFT)) - 0.5  # noqa: E731
    f0 = lambda t: float(ts.kcc2(t, delay_weeks=0.0)) - 0.5  # noqa: E731
    mid_shift = float(brentq(f, 1.0, 1000.0, xtol=1e-12) - brentq(f0, 1.0, 1000.0, xtol=1e-12))
    out["TS1_schedule"] = {"kcc2_half_rise_shift_wk": mid_shift, "pass": bool(abs(mid_shift - TS_SHIFT) < 5e-4),
                           "typ_states_equal_declared": all(
                               E72A.make_sched(0.0, custom_grounding=ts).state_at(a) == H.schedule(0.0).state_at(a)
                               for a in GRID)}
    out["TL1_schedule"] = {"typ_states_equal_declared_at_L0": all(
        E72A.make_sched(0.0, custom_grounding=LagGrounding(g, 0.0)).state_at(a) == H.schedule(0.0).state_at(a)
        for a in GRID), "L_term": tl_L(),
        "functional_half_rise_pcw": float(brentq(lambda t: float(LagGrounding(g, tl_L()).kcc2(t)) - 0.5, 1.0, 1000.0,
                                                 xtol=1e-12))}
    out["onsets"] = {}
    for spec, _ in NK_SPECS:
        out["onsets"][spec] = schedule_descr(spec_grounding(spec)[0])
    for spec in ("tl.term", "ts.45"):
        out["onsets"][spec] = schedule_descr(spec_grounding(spec)[0])
    if os.path.exists(FIT_JSON):
        for name in FIT1_ORDER:
            p = fit1_params().get(name)
            out["onsets"]["fit." + name] = schedule_descr(param_grounding(p, name)) if p else None
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# mutation tests (PLAN.md section 5): each check must fail under its mutation
# ----------------------------------------------------------------------------------------------------------------- #
def mutation_tests() -> dict:
    out = {}
    seed, grid = TEST_SEED, TEST_GRID
    net, f = build70("typ", seed)
    rec, raw = develop_record(net, f, grid, N_BOUTS, "mutation", "typ", seed)
    # TIE (post-job check): set one alive E->E weight to 0.09
    ee = net.state["ee_edges"]
    alive_idx = ee[net.state["rec_alive"][ee]]
    before = tie_post(net)
    j = int(alive_idx[len(alive_idx) // 2])
    w0 = float(net.state["rec_w"][j])
    net.state["rec_w"][j] = 0.09
    changed = bool(net.state["rec_w"][j] != w0)
    after = tie_post(net)
    net.state["rec_w"][j] = w0
    out["TIE"] = {"unmutated_pass": before["pass"], "mutation_changes_target": changed,
                  "check_fails_under_mutation": not after["pass"],
                  "pass": bool(before["pass"] and changed and not after["pass"])}
    # TIE, pre-job variant: a lowered weight before development makes pruning take another edge
    net2, f2 = build70("typ", seed)
    ee2 = net2.state["ee_edges"]
    k = int(ee2[len(ee2) - 1])
    net2.state["rec_w"][k] = 0.09
    net2.develop(grid, n_bouts=N_BOUTS, probe=True, dev_fn=f2)
    out["TIE_pre_variant"] = {"check_fails_under_mutation": not tie_post(net2)["pass"]}
    # N8: add one spike to one entry of devprobe_adult, in a cell with >= 3 probe spikes that enters the sharpness
    dpa = raw["typ__devprobe_adult"].astype(np.int64)
    s0 = sharp_from(dpa)
    found = None
    for mi in range(dpa.shape[0] - 1, -1, -1):
        tot = dpa[mi].sum(1)
        for cell in np.argsort(-tot, kind="stable"):
            if tot[cell] < 3:
                break
            mut = dpa.copy()
            mut[mi, cell, int(np.argmin(mut[mi, cell]))] += 1
            if sharp_from(mut) != s0:
                found = (mi, int(cell), mut)
                break
        if found:
            break
    if found is None:
        out["N8"] = {"pass": False, "note": "no entry changed the sharpness on this grid"}
    else:
        mi, cell, mut = found
        out["N8"] = {"unmutated_equal": bool(s0 == rec["adult"]["mean_selectivity"]),
                     "mutation_changes_target": True,
                     "check_fails_under_mutation": bool(sharp_from(mut) != rec["adult"]["mean_selectivity"]),
                     "matrix": int(mi), "cell_total_spikes": int(dpa[mi, cell].sum())}
        out["N8"]["pass"] = bool(out["N8"]["unmutated_equal"] and out["N8"]["check_fails_under_mutation"])
    out["pass"] = bool(out["TIE"]["pass"] and out["TIE_pre_variant"]["check_fails_under_mutation"] and
                       out["N8"]["pass"])
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# modes
# ----------------------------------------------------------------------------------------------------------------- #
def base_stamps(set_name: str, seeds: list, specs: list, n_workers: int, test: bool = False) -> dict:
    st = {"role": ROLE, "set": set_name, "seeds": [int(s) for s in seeds], "spec_ids": list(specs),
          "n_workers": int(n_workers), "interpreter": sys.executable}
    if test:
        st.update({"plan_sha256": "code-test", "T_f": "code-test", "amendments_sha256": "code-test",
                   "lock_sha256": "code-test"})
        return st
    st.update(plan_gate())
    env = env_gate()
    st.update({"lock_sha256": env["lock_sha256"], "versions": env["versions"], "cpu": env["cpu"]})
    st.update(git_stamps())
    st["inputs_sha256"] = {os.path.relpath(p, ROOT) if p.startswith(ROOT) else p: sha256_file(p) for p in
                           (DECLARED_JSON, EXP70X_JSON, EXP45_JSON, EXP72C_JSON, GENES_CSV, GENES_ZIP, DECL_TIMING,
                            A4C_INPUT) if os.path.exists(p)}
    if os.path.exists(FIT_JSON):
        st["inputs_sha256"]["results/exp75_transcript_fits.json"] = sha256_file(FIT_JSON)
    if os.path.exists(FRESH_JSON):
        st["inputs_sha256"]["results/exp75_fresh_seeds.json"] = sha256_file(FRESH_JSON)
    return st


def jobs_for(set_name: str, blocks: list) -> list:
    """(block, spec, seed) in the plan's priority order (PLAN.md section 11.3)."""
    out = []
    for b in blocks:
        if b == 3:
            if set_name != "D20":
                continue                                  # A4c runs on D40 only, in Phase 1
            out += [(3, "A4c", s, "D40") for s in seed_set("D40")]
        elif b == 4:
            out += [(4, "adult", s, set_name) for s in seed_set(set_name)]
        elif b == 5:
            out += [(5, spec, s, set_name) for spec, _ in NK_SPECS for s in seed_set(set_name)]
        elif b == 6:
            out += [(6, spec, s, set_name) for spec in ("tl.term", "ts.45") for s in seed_set(set_name)]
        elif b == 7:
            out += [(7, "fit." + n, s, set_name) for n in FIT1_ORDER for s in seed_set(set_name)]
    return out


UNITS = {"A4c": 4, "adult": 3 + 21 * 4.8, "ts.45": 3}


def units(spec):
    return UNITS.get(spec, 4)


def mode_run(set_name: str, blocks: list, n_workers: int):
    start_asserts()
    os.makedirs(RUNLOG, exist_ok=True)
    logf = os.path.join(RUNLOG, f"run_{set_name}.log")
    jobs = jobs_for(set_name, blocks)
    sets_used = sorted({j[3] for j in jobs})
    stamps = {s: base_stamps(s, seed_set(s), sorted({j[1] for j in jobs if j[3] == s}), n_workers) for s in sets_used}
    chk = os.path.join(RES, f"exp75_checks_{set_name}.json")
    if not os.path.exists(chk) or not json.load(open(chk)).get("all_gates_pass"):
        sys.exit(f"REFUSED: block 1 checks for {set_name} have not passed ({chk})")
    if 7 in blocks and not os.path.exists(FIT_JSON):
        sys.exit("REFUSED: FIT1 needs FIT0 (results/exp75_transcript_fits.json)")
    if any(j[1] == "A4c" for j in jobs):
        log(logf, f"A4c input copy: {ensure_a4c_copy()}")
    for b in blocks:
        for s in sets_used:
            if any(j[0] == b and j[3] == s for j in jobs):
                c = claim(f"exp75.b{b}", s)
                log(logf, f"claim exp75.b{b}.{s}: {c}")
    guard0 = results_guard()
    todo = []
    for b, spec, seed, s in jobs:
        ok = existing_ok(RES, s, spec, seed, stamps[s])
        if ok:
            log(logf, f"skip {s} {spec} seed {seed}: valid file exists ({os.path.basename(ok[0])})")
            continue
        todo.append((b, spec, seed, s))
    log(logf, f"start: {len(todo)} jobs ({sum(units(j[1]) for j in todo):.0f} u) in blocks {blocks} on "
              f"{n_workers} workers; plan {stamps[sets_used[0]]['plan_sha256'][:12]}, T_f {stamps[sets_used[0]]['T_f']}")
    t_start = time.time()
    done_u, block_left = 0.0, {b: sum(1 for j in todo if j[0] == b) for b in blocks}
    failed = []
    args = [(s, spec, seed, RES, GRID.tolist(), E50.N_REPAIR_EPOCHS, stamps[s]) for b, spec, seed, s in todo]
    bmap = {(s, spec, seed): b for b, spec, seed, s in todo}
    first_sim_logged = False
    with mp.get_context("fork").Pool(n_workers) as pool:
        for r in pool.imap_unordered(run_job, args, chunksize=1):
            b = bmap[(r["set"], r["spec"], r["seed"])]
            done_u += units(r["spec"])
            block_left[b] -= 1
            log(logf, f"done b{b} {r['set']} {r['spec']} seed {r['seed']}: {r['status']} in {r['wall_s']:.0f} s"
                      + (f"\n{r['error']}" if r["status"] != "ok" else ""))
            if r["status"] != "ok":
                failed.append((b, r["spec"], r["seed"], r["set"]))
            if block_left[b] == 0:
                g = results_guard()
                log(logf, f"block {b} finished; results guard {'unchanged' if g == guard0 else 'CHANGED'}")
                if g != guard0:
                    pool.terminate()
                    sys.exit("STOPPED: an existing results/exp70*-exp73* JSON file changed during the run")
                if not first_sim_logged:
                    el = time.time() - t_start
                    spu = el * n_workers / max(done_u, 1e-9)
                    rem = sum(units(j[1]) for j in todo) - done_u
                    log(logf, f"timing after block {b}: {spu:.2f} s per unit per worker ({el:.0f} s wall for "
                              f"{done_u:.0f} u on {n_workers} workers); projected end "
                              f"{(dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=rem * spu / n_workers)).strftime('%Y-%m-%dT%H:%M:%SZ')}")
                    first_sim_logged = True
    if failed:
        log(logf, f"{len(failed)} jobs failed; each is rerun once from identical inputs (declaration section 11)")
        args2 = [(s, spec, seed, RES, GRID.tolist(), E50.N_REPAIR_EPOCHS, stamps[s]) for b, spec, seed, s in failed]
        with mp.get_context("fork").Pool(n_workers) as pool:
            for r in pool.imap_unordered(run_job, args2, chunksize=1):
                log(logf, f"rerun {r['set']} {r['spec']} seed {r['seed']}: {r['status']}"
                          + (f"\n{r['error']}" if r["status"] != "ok" else ""))
    g = results_guard()
    log(logf, f"end of run; results guard {'unchanged' if g == guard0 else 'CHANGED'}; wall {time.time() - t_start:.0f} s")


def mode_checks(set_name: str, n_workers: int):
    start_asserts()
    os.makedirs(RUNLOG, exist_ok=True)
    logf = os.path.join(RUNLOG, f"checks_{set_name}.log")
    out_path = os.path.join(RES, f"exp75_checks_{set_name}.json")
    if os.path.exists(out_path):
        sys.exit(f"REFUSED: {out_path} exists; never overwritten")
    st = base_stamps(set_name, seed_set(set_name), ["checks"], n_workers)
    log(logf, f"claim exp75.b1.{set_name}: {claim('exp75.b1', set_name)}")
    guard0 = results_guard()
    t0 = time.time()
    start = utc_now()
    sc = schedule_checks()
    sc["A4c_input_copy"] = ensure_a4c_copy()
    jobs = [("REPRO", s, GRID.tolist(), 0) for s in CHECK_SEEDS]
    jobs += [("AD1", 1, GRID.tolist(), 0), ("AD2", 1, GRID.tolist(), E50.N_REPAIR_EPOCHS)]
    jobs += [("HC1", s, GRID.tolist(), 0) for s in declared_seeds()[:2]]
    jobs += [("HC2", s, GRID.tolist(), 0) for s in CHECK_SEEDS]
    jobs += [("TL1", s, GRID.tolist(), 0) for s in CHECK_SEEDS]
    jobs += [("TS1", s, GRID.tolist(), 0) for s in CHECK_SEEDS]
    if set_name == "D20":
        jobs += [("CPG", seed_set("D20")[0], GRID.tolist(), 0)]
    with mp.get_context("fork").Pool(n_workers) as pool:
        res = pool.map(check_job, jobs, chunksize=1)
    for r in res:
        log(logf, f"{r['check']} seed {r['seed']}: {'PASS' if r['pass'] else 'FAIL'}"
                  + (f"\n{r.get('error')}" if r.get("error") else ""))
    gates = {f"{r['check']}@{r['seed']}": bool(r["pass"]) for r in res}
    gates["HC3"] = sc["A4c"]["HC3"]
    gates["A4c_constants"] = bool(sc["A4c"]["n0_check"] and sc["A4c"]["primary_shift_check"])
    gates["F1"] = sc["F1"]
    gates["TS1_schedule"] = bool(sc["TS1_schedule"]["pass"] and sc["TS1_schedule"]["typ_states_equal_declared"])
    gates["TL1_schedule"] = bool(sc["TL1_schedule"]["typ_states_equal_declared_at_L0"])
    if set_name == "D20":
        gates["F0"] = bool(os.path.exists(FIT_JSON) and json.load(open(FIT_JSON))["F0"]["pass"])
    mut = sorted(glob.glob(os.path.join(RUNLOG, "mutation_tests*.json")))
    gates["mutation_tests"] = bool(mut and json.load(open(mut[-1])).get("pass"))
    guard1 = results_guard()
    out = {"experiment": "exp75_checks", "role": ROLE, "set": set_name, "stamps": {**st, "module_sha256":
                                                                                    module_hashes()},
           "start_utc": start, "end_utc": utc_now(), "wall_s": time.time() - t0, "schedule_checks": sc,
           "check_jobs": res, "gates": gates, "all_gates_pass": all(gates.values()),
           "results_guard_unchanged": guard0 == guard1,
           "note": "Checks only reproduce archived values or identities; no value here is a result of the update."}
    write_new(out_path, json_bytes(out))
    log(logf, f"gates: {gates}\nall gates pass: {out['all_gates_pass']}; wrote {out_path}")


def mode_fit0():
    start_asserts()
    os.makedirs(RUNLOG, exist_ok=True)
    logf = os.path.join(RUNLOG, "fit0.log")
    if os.path.exists(FIT_JSON):
        sys.exit("REFUSED: results/exp75_transcript_fits.json exists; never overwritten")
    st = base_stamps("none", [], ["FIT0"], 1)
    log(logf, f"claim exp75.b2.D20: {claim('exp75.b2', 'D20')}")
    guard0 = results_guard()
    tmp = tempfile.mkdtemp(prefix="exp75_fit0_", dir=os.path.join(UPD, "runs", "exp75"))
    res = run_fit0(st, FIT_JSON, tmp)
    res["stamps"]["module_sha256"] = module_hashes()
    res["results_guard_unchanged"] = results_guard() == guard0
    shutil.rmtree(tmp, ignore_errors=True)
    write_new(FIT_JSON, json_bytes(res))
    log(logf, f"FIT0 {res['status']}; F0 {'PASS' if res.get('F0', {}).get('pass') else 'FAIL'}; F0b "
              f"{'PASS' if res.get('F0b_table_path', {}).get('pass') else 'FAIL'}; donor bootstrap n_ok "
              f"{res['donor_bootstrap']['n_ok']} of {res['donor_bootstrap']['B']}; wrote {FIT_JSON}")


def mode_assemble(set_name: str):
    """One record of a set's per-job files (results/exp75_new_runs_<set>.json; A4c: results/exp75_A4c_D40.json)."""
    out_path = os.path.join(RES, "exp75_A4c_D40.json" if set_name == "D40" else f"exp75_new_runs_{set_name}.json")
    if os.path.exists(out_path):
        sys.exit(f"REFUSED: {out_path} exists; never overwritten")
    d = os.path.join(RES, f"exp75_raw_{set_name}")
    files = sorted(glob.glob(os.path.join(d, "*", "seed*.json")))
    jobs = []
    for p in files:
        r = json.load(open(p))
        jobs.append({"file": os.path.relpath(p, ROOT), "sha256": sha256_file(p), "spec": r["spec"], "seed": r["seed"],
                     "status": r["status"], "wall_s": r["wall_s"], "start_utc": r["start_utc"], "end_utc": r["end_utc"],
                     "raw_file": r.get("raw_file"), "raw_sha256": r.get("raw_sha256"),
                     "plan_sha256": r["stamps"].get("plan_sha256"), "module_sha256": r["stamps"].get("module_sha256")})
    seeds = seed_set(set_name)
    specs = sorted({j["spec"] for j in jobs})
    planned = {"D40": ["A4c"], "D20": (["adult"] + [s for s, _ in NK_SPECS] + ["tl.term", "ts.45"] +
                                        ["fit." + n for n in FIT1_ORDER]),
               "F20": (["adult"] + [s for s, _ in NK_SPECS] + ["tl.term", "ts.45"] + ["fit." + n for n in FIT1_ORDER])}
    missing = [[sp, s] for sp in planned[set_name] for s in seeds
               if not any(j["spec"] == sp and j["seed"] == s and j["status"] == "ok" for j in jobs)]
    out = {"experiment": EXPERIMENT, "role": ROLE, "set": set_name, "seeds": seeds, "specs_run": specs,
           "specs_planned": planned[set_name], "spec_seed_pairs_not_run_or_failed": missing, "jobs": jobs,
           "n_jobs": len(jobs), "n_failed": sum(1 for j in jobs if j["status"] != "ok"), "assembled_utc": utc_now(),
           "plan": plan_gate(), "git": git_stamps()}
    write_new(out_path, json_bytes(out))
    print(f"wrote {out_path}: {len(jobs)} job files, {out['n_failed']} failed, {len(missing)} spec-seed pairs missing")


def mode_code_test(outdir: str, n_workers: int):
    """Code test (PLAN.md section 4.5): test seed, three-age grids, two adult epochs, outputs only in outdir."""
    start_asserts()
    os.makedirs(outdir, exist_ok=True)
    st = base_stamps("test", [TEST_SEED], ["code-test"], n_workers, test=True)
    fit_tmp = os.path.join(outdir, "fit0")
    os.makedirs(fit_tmp, exist_ok=True)
    global FIT_JSON
    fit_res = run_fit0({**st}, None, fit_tmp, n_boot=50)
    FIT_JSON = os.path.join(outdir, "exp75_transcript_fits_TEST.json")
    if not os.path.exists(FIT_JSON):
        write_new(FIT_JSON, json_bytes(fit_res))
    print(f"FIT0 code test: status {fit_res['status']}; F0 {'PASS' if fit_res['F0']['pass'] else 'FAIL'}; F0b "
          f"{'PASS' if fit_res['F0b_table_path']['pass'] else 'FAIL'}; fit1 sets available: "
          f"{sum(1 for v in fit_res['fit1_params'].values() if v)} of {len(FIT1_ORDER)}")
    specs = ["A4c", "A4decl", "adult"] + [s for s, _ in NK_SPECS] + ["tl.term", "ts.45"] + ["fit." + n for n in
                                                                                           FIT1_ORDER]
    args = [("TEST", sp, TEST_SEED, outdir, TEST_GRID.tolist(), 2, st) for sp in specs]
    with mp.get_context("fork").Pool(n_workers) as pool:
        res = pool.map(run_job, args, chunksize=1)
    ok = True
    for r in res:
        rr = json.load(open(r["file"]))
        n9 = all(k in rr for k in N9_JOB) and all(all(k in x for k in N9_DEV) for x in rr["records"]
                                                  if "not_available" not in x)
        good = r["status"] == "ok" and n9 and rr["fingerprint_ok"] and rr["checks"]["tie"] and rr["checks"]["n8"]
        ok &= good
        print(f"code test {r['spec']}: {'PASS' if good else 'FAIL'}" + ("" if good else f"\n{r['error']}"))
    print("code test overall:", "PASS" if ok else "FAIL")
    return ok


def mode_fresh_seeds(pulse: str, prev: str, source: str, attempts: str, chain_info: str = None):
    """Phase 2 (PLAN.md section 3.3): derive F20 from the saved beacon value; write results/exp75_fresh_seeds.json."""
    if os.path.exists(FRESH_JSON):
        sys.exit("REFUSED: results/exp75_fresh_seeds.json exists; never overwritten")
    st = plan_gate()
    tf = dt.datetime.strptime(st["T_f"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    t_min = tf + dt.timedelta(hours=24)
    now = dt.datetime.now(dt.timezone.utc)
    if now < t_min:
        sys.exit(f"REFUSED: it is before T_f + 24 h ({t_min.isoformat()})")
    rec = {"experiment": "exp75_fresh_seeds", "role": "exp75_new_runs.py --fresh-seeds",
           "plan": st, "beacon_time_min_utc": t_min.strftime("%Y-%m-%dT%H:%M:%SZ"), "source": source,
           "files": {}, "derived_utc": utc_now()}
    for k, p in (("pulse", pulse), ("previous", prev), ("attempts_log", attempts), ("chain_info", chain_info)):
        if p:
            rec["files"][k] = {"path": os.path.relpath(os.path.abspath(p), ROOT), "sha256": sha256_file(p)}
    pj = json.load(open(pulse))
    qj = json.load(open(prev))
    rec["attempts"] = json.load(open(attempts))
    problems = []
    if source == "nist":
        P_, Q_ = pj.get("pulse", pj), qj.get("pulse", qj)
        ts = dt.datetime.fromisoformat(P_["timeStamp"].replace("Z", "+00:00"))
        tq = dt.datetime.fromisoformat(Q_["timeStamp"].replace("Z", "+00:00"))
        P = str(P_["outputValue"]).strip().lower()
        rec["pulse"] = {"chainIndex": P_.get("chainIndex"), "pulseIndex": P_.get("pulseIndex"),
                        "timeStamp": P_["timeStamp"], "outputValue": P_["outputValue"]}
        rec["previous_pulse"] = {"chainIndex": Q_.get("chainIndex"), "pulseIndex": Q_.get("pulseIndex"),
                                 "timeStamp": Q_["timeStamp"]}
        if len(P) != 128 or any(c not in "0123456789abcdef" for c in P):
            problems.append("outputValue is not 128 hexadecimal characters")
        same_chain = Q_.get("chainIndex") == P_.get("chainIndex") and int(Q_.get("pulseIndex")) == int(
            P_.get("pulseIndex")) - 1
        new_chain = int(P_.get("pulseIndex")) == 1 and int(Q_.get("chainIndex")) == int(P_.get("chainIndex")) - 1
        if not (same_chain or new_chain):
            problems.append("the previous pulse is neither pulse index - 1 of the same chain nor the previous chain")
        rec["previous_is"] = "same chain, index - 1" if same_chain else ("last pulse of the previous chain (as "
                                                                          "recorded by exp75_new_runs.py)")
    elif source == "drand":
        info = json.load(open(chain_info))
        period, genesis = int(info["period"]), int(info["genesis_time"])
        rnd, rq = int(pj["round"]), int(qj["round"])
        ts = dt.datetime.fromtimestamp(genesis + (rnd - 1) * period, dt.timezone.utc)
        tq = dt.datetime.fromtimestamp(genesis + (rq - 1) * period, dt.timezone.utc)
        P = str(pj["randomness"]).strip().lower()
        rec["pulse"] = {"round": rnd, "randomness": pj["randomness"], "emission_utc": ts.isoformat(),
                        "chain_hash": info.get("hash"), "period_s": period, "genesis_time": genesis}
        rec["previous_pulse"] = {"round": rq, "emission_utc": tq.isoformat()}
        if period != 30:
            problems.append("the drand chain does not have a 30-s period")
        if rq != rnd - 1:
            problems.append("the previous round is not round - 1")
        if len(P) != 64 or any(c not in "0123456789abcdef" for c in P):
            problems.append("randomness is not 64 hexadecimal characters")
        r_decl = 6641897
        if dt.datetime.fromtimestamp(genesis + (r_decl - 1) * period, dt.timezone.utc) != dt.datetime(
                2026, 11, 14, 20, 25, 30, tzinfo=dt.timezone.utc):
            problems.append("round 6641897 of this chain was not emitted at 20:25:30 UTC on 14 November 2026")
    else:
        sys.exit("source must be nist or drand")
    if ts < t_min:
        problems.append("the pulse time stamp is before T_f + 24 h")
    if tq >= t_min:
        problems.append("the previous pulse is not before T_f + 24 h, so the pulse is not the first")
    rec["P"] = P
    excl = declared_seeds()
    s1, s2 = fresh_seeds(P, 20, excl), fresh_seeds(P, 20, excl)
    c1 = (s1 == s2 and len(set(s1)) == 20 and not set(s1) & set(excl) and not set(s1) & set(range(1, 11)) and
          all(0 <= s < 2 ** 32 for s in s1))
    bv = json.load(open(DECLARED_JSON))["beacon_value"]
    c2 = fresh_seeds(bv, 40, ()) == H.seeds_from_beacon(bv, 40) == declared_seeds()
    rec.update({"seeds": s1, "exclusions": {"range_1_10": True, "declared_40": excl},
                "check_repeat_distinct_excluded_range": bool(c1), "check_rule_equals_declared_rule": bool(c2),
                "problems": problems, "checks_passed": bool(c1 and c2 and not problems)})
    write_new(FRESH_JSON, json_bytes(rec))
    print(f"wrote {FRESH_JSON}; checks passed: {rec['checks_passed']}; problems: {problems or 'none'}")
    if not rec["checks_passed"]:
        sys.exit(1)


def mode_mutation(outdir: str):
    start_asserts()
    os.makedirs(outdir, exist_ok=True)
    out = mutation_tests()
    out.update({"utc": utc_now(), "module_sha256": module_hashes(), "seed": TEST_SEED,
                "grid": TEST_GRID.tolist()})
    p = os.path.join(outdir, f"mutation_tests_{utc_now().replace(':', '')}.json")
    write_new(p, json_bytes(out))
    os.makedirs(RUNLOG, exist_ok=True)
    q = os.path.join(RUNLOG, os.path.basename(p))
    if os.path.realpath(p) != os.path.realpath(q):
        write_new(q, json_bytes(out))
    print(f"mutation tests: TIE {'PASS' if out['TIE']['pass'] else 'FAIL'}; TIE pre-job variant "
          f"{'PASS' if out['TIE_pre_variant']['check_fails_under_mutation'] else 'FAIL'}; N8 "
          f"{'PASS' if out['N8']['pass'] else 'FAIL'}; overall {'PASS' if out['pass'] else 'FAIL'}")
    return out["pass"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--code-test", metavar="DIR")
    g.add_argument("--mutation-tests", metavar="DIR")
    g.add_argument("--checks", action="store_true")
    g.add_argument("--fit0", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--assemble", action="store_true")
    g.add_argument("--fresh-seeds", action="store_true")
    ap.add_argument("--set", choices=("D20", "D40", "F20"))
    ap.add_argument("--blocks", default="3,4,5,6,7")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--pulse"); ap.add_argument("--previous"); ap.add_argument("--source", choices=("nist", "drand"))
    ap.add_argument("--attempts"); ap.add_argument("--chain-info")
    a = ap.parse_args()
    if a.workers > 3:
        ap.error("at most 3 worker processes per run")
    if a.code_test:
        sys.exit(0 if mode_code_test(a.code_test, a.workers) else 1)
    if a.mutation_tests:
        sys.exit(0 if mode_mutation(a.mutation_tests) else 1)
    if a.fresh_seeds:
        mode_fresh_seeds(a.pulse, a.previous, a.source, a.attempts, a.chain_info)
        sys.exit(0)
    if a.fit0:
        mode_fit0()
        sys.exit(0)
    if not a.set:
        ap.error("--set is required")
    if a.checks:
        mode_checks(a.set, a.workers)
    elif a.run:
        blocks = [int(x) for x in a.blocks.split(",") if x.strip()]
        if set(blocks) - {3, 4, 5, 6, 7}:
            ap.error("result blocks are 3 to 7")
        mode_run(a.set, blocks, a.workers)
    elif a.assemble:
        mode_assemble(a.set)
