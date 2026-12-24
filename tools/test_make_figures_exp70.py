"""Code test of tools/make_figures_exp70.py (and, when present, tools/make_tables_exp70.py) on SYNTHETIC data.

Builds a complete results folder in a temporary directory, in the exact formats of the run (docs/EXP70_OUTPUTS.md):
runs 1 to 4, raw arrays, the controller arrays, the input ceiling, plus the posted ledger forecast and clamp pilot copied
from results/. Every run file carries the key "SYNTHETIC". The real reading (analysis/exp70_reading.py read_all) and the
real secondary reading (analysis/exp70s_secondary_reading.py secondary) are run on it, so the figure script is tested
against the true output structure. Then it checks that:
  1. every figure is drawn, stamped as synthetic, with a manifest, and twice gives byte-identical files;
  2. the hard branches draw (clamp invalid, decoding not testable or in d' mode, K2 fired, additions not available,
     ledger not scored, a variant changed or uninformative, a value not estimable);
  3. the script refuses: synthetic files without --synthetic; synthetic output under figures/; a reading value that the
     raw arrays do not reproduce; run files from two beacon values; a secondary reading of another reading file;
  4. the table script (if present) fills Supplementary Tables S6 and S7 and writes the deposit tables.
No real result is read or written. Prints PASS/FAIL per check; exit 1 on any failure.
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis"), os.path.join(ROOT, "experiments")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import exp70_reading as X
import exp70s_secondary_reading as Y
import exp70_declared_tests as E
from gabaswitch import metrics as M
from gabaswitch.network import NetworkConfig
from gabaswitch.stimuli import SensoryEnvironment

FIG = os.path.join(ROOT, "tools", "make_figures_exp70.py")
TAB = os.path.join(ROOT, "tools", "make_tables_exp70.py")
MARK = "SYNTHETIC: code-test data made by tools/test_make_figures_exp70.py; not a result"
FEAT = SensoryEnvironment(N_in=NetworkConfig().N_in, n_patterns=NetworkConfig().n_patterns).pattern_centers
NC, NPAT, TPS = 160, 16, 20
GRID = [float(x) for x in E.GRID]
V4GRID = [float(x) for x in np.round(np.geomspace(20.0, 500.0, len(GRID)), 1)]
FAILS = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---- tuning amplitude per arm (sets each arm's sharpness; values are arbitrary) ----
def amp_of(a):
    clock = {"15": 0.88, "20": 0.86, "45": 0.74, "60": 0.70}
    f = {"lag": 0.45, "mix": 0.70, "lagLR": 0.47, "lagKM": 0.43}
    if a in ("typ", "typ_cl", "typ_rd1", "typ_rd2", "H_typ", "typ_clK05", "typ_clK2") or a.endswith("_typ"):
        return 1.0
    if a in ("clock45_rd1", "clock45_rd2"):
        return clock["45"]
    for r in ("clock", "lagLR", "lagKM", "lag", "mix", "dose"):
        for d in ("15", "20", "45", "60"):
            if a == f"{r}{d}":
                return clock[d] if r == "clock" else 0.97 if r == "dose" else 1 - f[r] * (1 - clock[d])
    if a.startswith("mixw"):
        w, d = int(a[4:6]), a[-2:]
        return 1 - (0.45 + 0.006 * w) * (1 - clock[d])
    table = {"clockDM45": 1 - 0.6 * 0.26, "splitDT45": 0.87, "egaba45": 0.9, "gcond45": 0.92, "clock45_cl": 0.77,
             "lag45_cl": 0.885, "mix45_cl": 0.85, "splitDT45_cl": 0.88, "dose45_cl": 0.97, "kcc2low": 0.99,
             "H_clock": 0.75, "H_lag": 0.89, "H_dose": 0.95, "clock45_clK05": 0.78, "clock45_clK2": 0.76,
             "clock45_cap": 0.9, "lag45_cap": 0.93, "dose45_cap": 0.98}
    if a in table:
        return table[a]
    v, rest = a.split("_", 1)                     # A6 variants: V1a_clock45 and so on
    return {"clock45": 0.75, "lag45": 0.88, "dose45": 0.96}[rest]


def tuning(pref, amp, base=0.6, kappa=2.0):
    d = 2 * np.pi * (np.arange(NPAT)[None, :] - pref[:, None]) / NPAT
    return base + 3.0 * amp * np.exp(kappa * (np.cos(d) - 1))


def redraw(rng, pref, share):
    p = pref.copy()
    m = rng.random(p.size) < share
    p[m] = rng.integers(0, NPAT, int(m.sum()))
    return p


def arm_arrays(a, s, pref0, run4=False):
    """Raw arrays and the adult values of one arm in one seed."""
    rng = np.random.default_rng([s, E.arm_code(a)])
    n = 800 if a.startswith("V3_") else NC
    base_pref = pref0 if n == NC else np.concatenate([pref0, np.random.default_rng([s, 3]).integers(0, NPAT, n - NC)])
    if a == "typ":
        pref = base_pref
    elif a.startswith("typ_rd"):
        pref = redraw(np.random.default_rng([s, 100 + int(a[-1])]), base_pref, 0.2)
    elif a == "clock45" or a.startswith("clock45_rd"):
        pref = redraw(np.random.default_rng([s, 200]), base_pref, 0.25)
        if a.startswith("clock45_rd"):
            pref = redraw(np.random.default_rng([s, 200 + int(a[-1])]), pref, 0.2)
    else:
        pref = redraw(rng, base_pref, 0.1)
    lam = tuning(pref, amp_of(a))
    out = {"devprobe_adult": np.stack([rng.poisson(4 * lam) for _ in range(3)]).astype(float),
           "W_ff": np.where(rng.random((n, 32)) < 0.15, 4.0, rng.uniform(0, 4, (n, 32))).astype(np.float32)}
    if not run4:
        out["probe1"], out["probe2"] = rng.poisson(4 * lam).astype(float), rng.poisson(4 * lam).astype(float)
        order = rng.permutation(np.repeat(np.arange(NPAT), TPS))
        out["st50_resp"], out["st50_order"] = rng.poisson(0.15 * lam[:, order]).astype(float), order
        order2 = rng.permutation(np.repeat(np.arange(NPAT), TPS))
        out["st200_resp"], out["st200_order"] = rng.poisson(0.6 * lam[:, order2]).astype(float), order2
    return out


def record(a, s, arr, grid, i):
    rng = np.random.default_rng([s, E.arm_code(a), 1])
    sel3 = [M.mean_selectivity(m, FEAT) for m in arr["devprobe_adult"]]
    adult = float(np.mean(sel3))
    t = np.array(grid)
    ms = list(adult * (1 - np.exp(-(t[:-3] - 15.0) / 40.0))) + sel3
    rE, rI = list(8 + rng.normal(0, 0.25, t.size)), list(15 + rng.normal(0, 0.4, t.size))
    ei = list(0.9 + rng.normal(0, 0.01, t.size))
    return {"arm": a, "seed": s, "wall_s": 1.0,
            "adult": {"mean_selectivity": adult, "ei_ratio": float(np.mean(ei[-3:])), "rateE": float(np.mean(rE[-3:])),
                      "mean_selectivity_n_zero": int(sum(v == 0 for v in sel3)), "mean_selectivity_n_nonfinite": 0},
            "traj": {"pcw": list(grid), "mean_selectivity": [float(v) for v in ms], "rateE": rE, "rateI": rI,
                     "ei_ratio": ei, "plasticity_gain": list(0.8 * np.exp(-((np.log(t) - np.log(40)) / 0.5) ** 2)),
                     "E_gaba": list(-40 - 30 / (1 + np.exp(-(t - 40) / 10))),
                     "chloride_maturation": list(1 / (1 + np.exp(-(t - 40) / 10)))},
            "w_sel_traj": [0.1] * (t.size - 3) + [0.9 * v for v in sel3], "theta_at_clip_traj": [0.0] * t.size}


def build(d, n=10):
    os.makedirs(os.path.join(d, "exp70_raw"), exist_ok=True)
    os.makedirs(os.path.join(d, "exp70x_raw"), exist_ok=True)
    D = json.loads(json.dumps(E.DECLARED))
    arms1, arms4 = E.arms_per_seed(D), list(Y.RUN4_ARMS)
    seeds = [int(x) for x in np.random.default_rng(20261114).integers(11, 2 ** 32 - 1, n)]
    beacon = hashlib.sha256(b"SYNTHETIC figure-script test, not a beacon value").hexdigest()
    rec1, rec4, h1, h4, ff = [], [], {}, {}, []
    for i, s in enumerate(seeds):
        pref0 = np.random.default_rng([s, 1]).integers(0, NPAT, NC)
        raw = {}
        for a in arms1:
            arr = arm_arrays(a, s, pref0)
            rec1.append(record(a, s, arr, GRID, i))
            for k, v in arr.items():
                raw[f"{a}__{k}"] = v
        p = os.path.join(d, "exp70_raw", f"seed{s}.npz"); np.savez_compressed(p, **raw); h1[str(s)] = sha(p)
        raw4 = {}
        for a in arms4:
            arr = arm_arrays(a, s, pref0, run4=True)
            rec4.append(record(a, s, arr, V4GRID if a.startswith("V4_") else GRID, i))
            for k, v in arr.items():
                raw4[f"{a}__{k}"] = v
        p = os.path.join(d, "exp70x_raw", f"seed{s}.npz"); np.savez_compressed(p, **raw4); h4[str(s)] = sha(p)
        g = np.random.default_rng([s, 9])                       # controllers (run 2)
        c = {}
        amps = {"typ_matched": 1.0, "frozen": 0.55, "A1_rate_radial": 0.8, "A3_structure_matched": 0.86,
                "A5_oracle_target": 0.95}
        for nm, am in amps.items():
            lam = tuning(redraw(g, pref0, 0.05 if nm != "frozen" else 0.4), am)
            for k in (1, 2, 3):
                c[f"{nm}__probe{k}"] = g.poisson(4 * lam).astype(float)
            order = g.permutation(np.repeat(np.arange(NPAT), TPS))
            c[f"{nm}__st50_resp"], c[f"{nm}__st50_order"] = g.poisson(0.15 * lam[:, order]).astype(float), order
        for k in (1, 2):
            lam = tuning(redraw(g, pref0, 0.15), 1.0)
            for j in (1, 2, 3):
                c[f"typ_matched_rd{k}__probe{j}"] = g.poisson(4 * lam).astype(float)
        np.savez_compressed(os.path.join(d, "exp70_raw", f"ctl_seed{s}.npz"), **c)
    for j, s in enumerate(list(range(1, 11)) + seeds):          # Bono and Clopath ceilings (run 3)
        g = np.random.default_rng([s, 11])
        ff.append({"seed": s, "rd1_identity_to_typ": float(0.95 + 0.01 * g.random()),
                   "rd2_identity_to_typ": float(0.95 + 0.01 * g.random()), "frz_identity": float(0.90 + 0.01 * g.random()),
                   "rd1_scalar": 0.5, "rd2_scalar": 0.51, "typ_scalar": 0.505, "frz_scalar": 0.45})
    common = {"SYNTHETIC": MARK, "seeds": seeds, "beacon_value": beacon, "freeze_manifest_sha256": "synthetic",
              "git_head": "synthetic", "n_failed": 0, "failed": []}
    files = {
        "exp70_declared_tests.json": {"experiment": "exp70_declared_tests", **common, "declared": D, "arms": arms1,
                                      "grid_pcw": GRID, "reproduction_checks_passed": True, "raw_content_sha256": h1,
                                      "records": rec1},
        "exp70x_additions.json": {"experiment": "exp70x_additions", **common, "arms": arms4, "k7x_passed": True,
                                  "cross_run_identity": True, "d_m": 35.712, "K_star": 10,
                                  "n3_settle_bouts": {"K05": 5, "K2": 20}, "grids": {"declared": GRID, "V4": V4GRID},
                                  "raw_content_sha256": h4, "records": rec4},
        "exp70d_controller_rescoring.json": {"experiment": "exp70d_controller_rescoring", **common,
                                             "arms": ["A1_rate_radial", "A3_structure_matched", "A5_oracle_target"],
                                             "records": []},
        "exp70f_foreign_ceilings.json": {"experiment": "exp70f_foreign_ceilings", **common, "n_redevelop": 2,
                                         "seeds": list(range(1, 11)) + seeds, "records": ff},
        "exp70_input_ceiling.json": {"SYNTHETIC": MARK, "what": "synthetic input ceiling", "seeds": list(range(1, 11)),
                                     "accuracy_per_seed": [0.96 + 0.002 * k for k in range(10)],
                                     "accuracy_mean": 0.969, "dprime_per_seed": [3.0 + 0.01 * k for k in range(10)],
                                     "dprime_mean": 3.045}}
    for name, obj in files.items():
        with open(os.path.join(d, name), "w") as fh:
            json.dump(obj, fh, allow_nan=False)
    for name in ("exp70_ledger_forecast.json", "exp70_clamp_pilot.json"):      # posted design files, not run outputs
        shutil.copy(os.path.join(ROOT, "results", name), os.path.join(d, name))
    R = X.clean(X.read_all(d))
    with open(os.path.join(d, "exp70_reading.json"), "w") as fh:
        json.dump(R, fh, indent=1, allow_nan=False)
    S = X.clean(Y.secondary(d, declared=False))
    with open(os.path.join(d, "exp70s_secondary_reading.json"), "w") as fh:
        json.dump(S, fh, indent=1, allow_nan=False)
    return R, S


def run_fig(d, out, *extra):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, FIG, "--results", d, "--out", out, "--workers", "4", *extra],
                          capture_output=True, text=True, env=env)


def edit(d, name, fn):
    p = os.path.join(d, name)
    obj = json.load(open(p))
    fn(obj)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1)


def relink(d):
    """After a test edit of the reading file, record its new hash in the secondary reading (test only)."""
    h = sha(os.path.join(d, "exp70_reading.json"))
    edit(d, "exp70s_secondary_reading.json", lambda S: S["inputs"].__setitem__("exp70_reading_sha256", h))


def outputs(out):
    return {f: sha(os.path.join(out, f)) for f in sorted(os.listdir(out)) if f != "FIGURES_MANIFEST.json"}


def main():
    base = os.environ.get("EXP70F_TEST_TMP") or None
    tmp = tempfile.mkdtemp(prefix="exp70fig_", dir=base)
    try:
        d = os.path.join(tmp, "results"); os.makedirs(d)
        R, S = build(d)
        sc = R["verdicts"]["combined"].get("scenario")
        check(f"synthetic reading has a verdict (scenario {sc}, decoding mode "
              f"{R['verdicts'].get('test3', {}).get('decoding', {}).get('mode')})", sc not in (None, "no verdict"))
        out1, out2 = os.path.join(tmp, "out1"), os.path.join(tmp, "out2")
        p = run_fig(d, out1, "--synthetic")
        names = [f"Fig{w}.{e}" for w in ("1", "2", "3", "4", "5", "6", "7", "S1", "S2", "S3", "S4")
                 for e in ("pdf", "eps", "png")]
        check("all eleven figures drawn in three formats" + ("" if p.returncode == 0 else ": " + p.stderr[-800:]),
              p.returncode == 0 and all(os.path.exists(os.path.join(out1, n)) for n in names))
        man = json.load(open(os.path.join(out1, "FIGURES_MANIFEST.json"))) if p.returncode == 0 else {}
        check("manifest says synthetic and hashes every output", man.get("synthetic") is True and
              set(man.get("outputs_sha256", {})) == set(names))
        check("every file is stamped synthetic (title metadata of every PDF, EPS and PNG)", p.returncode == 0 and all(
            b"SYNTHETIC TEST DATA" in open(os.path.join(out1, n), "rb").read() for n in names))
        p2 = run_fig(d, out2, "--synthetic")
        check("a second run gives byte-identical files", p2.returncode == 0 and outputs(out1) == outputs(out2))
        # ---- hard branches ----
        def hard(Rr):
            v = Rr["verdicts"]
            v["test2"]["clamp_valid"] = False
            v["test3"]["decoding"]["mode"] = "not testable"
            v["test3"]["K2_fires"] = True
            Rr["test1"]["F_cl"]["point"] = None
            Rr["test2"]["manipulation_check"]["clock45_cl"]["share_within"] = None
        edit(d, "exp70_reading.json", hard); relink(d)
        def hard_s(Ss):
            for k in ("A1", "A2", "N4", "N5"):
                Ss[k]["available"] = False
            Ss["N3"]["applicable"] = False
            Ss["A4"]["available"] = False
            Ss["A6"]["V1a"]["available"] = False
            Ss["N1"].update(scored=False, best=None)
            Ss["robustness"]["status_by_variant"].update(V2="uninformative", V3="changed", A4="not available",
                                                         V1a="not available")
        edit(d, "exp70s_secondary_reading.json", hard_s)
        out3 = os.path.join(tmp, "out3")
        p = run_fig(d, out3, "--synthetic", "--only", "2,3,4,5,6,7")
        check("hard branches draw (clamp invalid, decoding not testable, K2 fired, additions absent, ledger not "
              "scored, variants changed or uninformative, a value not estimable)" +
              ("" if p.returncode == 0 else ": " + p.stderr[-800:]), p.returncode == 0)
        edit(d, "exp70_reading.json", lambda Rr: Rr["verdicts"]["test3"]["decoding"].__setitem__("mode", "dprime"))
        relink(d)
        p = run_fig(d, os.path.join(tmp, "out4"), "--synthetic", "--only", "4,S2")
        check("decoding in d' mode draws" + ("" if p.returncode == 0 else ": " + p.stderr[-800:]), p.returncode == 0)
        # ---- refusals ----
        p = run_fig(d, os.path.join(tmp, "out5"), "--only", "2")
        check("refuses synthetic files without --synthetic", p.returncode != 0 and "SYNTHETIC" in p.stderr)
        p = run_fig(d, os.path.join(ROOT, "figures", "exp70_synthetic_must_not_exist"), "--synthetic", "--only", "2")
        check("refuses to write synthetic figures under figures/", p.returncode != 0 and
              not os.path.exists(os.path.join(ROOT, "figures", "exp70_synthetic_must_not_exist")))
        edit(d, "exp70_reading.json", lambda Rr: Rr["test3"]["identity"]["r_x"].__setitem__(
            "point", Rr["test3"]["identity"]["r_x"]["point"] + 0.01)); relink(d)
        p = run_fig(d, os.path.join(tmp, "out6"), "--synthetic", "--only", "4")
        check("refuses when the raw arrays do not reproduce a reading value", p.returncode != 0 and
              "does not average" in p.stderr)
        edit(d, "exp70_reading.json", lambda Rr: Rr["test3"]["identity"]["r_x"].__setitem__(
            "point", Rr["test3"]["identity"]["r_x"]["point"] - 0.01)); relink(d)
        edit(d, "exp70f_foreign_ceilings.json", lambda F: F.__setitem__("beacon_value", "0" * 64))
        p = run_fig(d, os.path.join(tmp, "out7"), "--synthetic", "--only", "2")
        check("refuses run files from two beacon values", p.returncode != 0 and "beacon" in p.stderr)
        edit(d, "exp70f_foreign_ceilings.json", lambda F: F.__setitem__("beacon_value", R["inputs"]["beacon_value"]))
        edit(d, "exp70s_secondary_reading.json", lambda Ss: Ss["inputs"].__setitem__("exp70_reading_sha256", "0" * 64))
        p = run_fig(d, os.path.join(tmp, "out8"), "--synthetic", "--only", "2")
        check("refuses a secondary reading computed from another reading file", p.returncode != 0 and
              "secondary reading" in p.stderr)
        relink(d)
        # ---- the table script (the template rows it replaces are the same before and after the fill) ----
        si_in = os.path.join(ROOT, "SUPPLEMENTARY_INFORMATION_SREP.md")
        before = sha(si_in)
        si_out, tdir = os.path.join(tmp, "SI_with_tables.md"), os.path.join(tmp, "tables")
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        tab = lambda *x: subprocess.run([sys.executable, TAB, "--results", d, "--si", si_in, "--out-si", si_out,
                                         "--out-dir", tdir, *x], capture_output=True, text=True, env=env)
        p = tab("--synthetic")
        txt = open(si_out, encoding="utf-8").read() if p.returncode == 0 else ""
        check("table script fills Tables S6 and S7 and the Supplementary Fig. S4 outcome" +
              ("" if p.returncode == 0 else ": " + p.stderr[-600:]),
              p.returncode == 0 and not any(x in txt for x in ("| [arm] |", "| [seed] |", "[rungs.", "[n_failed]",
                                                               "[chosen_settle_bouts]", "[Outcome as posted",
                                                               "[The two tables below")))
        n_arm = sum(1 for line in txt.splitlines() if line.startswith("| ") and line.split(" | ")[1:2] in (["1"], ["4"]))
        check(f"one row per arm of runs 1 and 4 ({n_arm} of 68) and one row per seed",
              n_arm == 68 and all(f"| {s} | " in txt for s in R["seeds"]))
        rows = sum(1 for _ in open(os.path.join(tdir, "exp70_readouts_by_arm_and_seed.csv"))) - 1 if p.returncode == 0 else 0
        check("deposit table holds every arm and seed", rows == 68 * len(R["seeds"]))
        check("the SI template is unchanged", sha(si_in) == before)
        p = tab()
        check("table script refuses synthetic files without --synthetic", p.returncode != 0 and "SYNTHETIC" in p.stderr)
        edit(d, "exp70_reading.json", lambda Rr: Rr["completeness"]["sharpness_zero_floor_counts"].__setitem__("typ", 5))
        p = tab("--synthetic")
        check("table script refuses counts that differ from the reading", p.returncode != 0 and "zero-sharpness" in p.stderr)
    finally:
        if not os.environ.get("EXP70F_KEEP"):
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print("kept", tmp)
    print(f"{len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
