"""Experiment 45 -- multi-seed bank for the permanence / dose-response claims.

Every number the manuscript quotes about E/I renormalisation, the permanent
map deficit and the KCC2-delay dose-response (exp3) came from a single seed
(seed 7).  This script repeats exactly the same simulations for seeds 1..10 and
writes the per-seed values, their spread, and seed-7 side by side with the
10-seed mean +/- sd, so the text can report both and a referee can see how
much of the effect is seed noise.

What is run (all on the shared GRID at n_bouts=5, cached by _common):
  * phenotype "typical" with kcc2_delay_weeks in {0,10,20,30,45,60} -- the exp3
    dose-response sweep -- for every seed;
  * the named phenotype "asd_kcc2_delay" for every seed (its delay is read from
    gabaswitch.developmental.PHENOTYPES and written into the JSON, so the text
    can state it rather than assume it).

Outputs
  results/exp45_multiseed_bank.json
  figures/exp45_permanence_multiseed.png

Run:  python -m experiments.exp45_multiseed_bank
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from gabaswitch import plotting as P
from gabaswitch.developmental import PHENOTYPES
from _common import (FIGDIR, GRID, HERE, N_BOUTS, SEED, run_phenotype)

SEEDS = list(range(1, 11))
DELAYS = [0, 10, 20, 30, 45, 60]
N_WORKERS = 10
# "Adult" = mean of the last three ages on the grid, as in exp3.
N_ADULT = 3
# Plasticity gain is a product of two logistic gates, so it never reaches
# exactly zero; report the first age at which it has fallen below these
# fractions of eta_peak as well as any exact zeros.
GAIN_THRESHOLDS = [1e-2, 1e-3, 1e-4]
METRICS = ("mean_selectivity", "ei_ratio", "rateE")
OUT_JSON = os.path.join(HERE, "results", "exp45_multiseed_bank.json")
OUT_FIG = os.path.join(FIGDIR, "exp45_permanence_multiseed.png")


# ---------------------------------------------------------------------- #
# simulation
# ---------------------------------------------------------------------- #
def _reduce(hist):
    """Keep only the trajectories this experiment needs (the full history has
    snapshots that are large and irrelevant here)."""
    out = {"pcw": [float(x) for x in hist["pcw"]],
           "label": hist.get("label", "")}
    for k in METRICS + ("plasticity_gain",):
        out[k] = [float(x) for x in hist[k]]
    return out


def _job(args):
    """One developmental run.  ``kind`` is 'sweep' (typical + delay override,
    the exp3 construction) or 'named' (the asd_kcc2_delay preset)."""
    kind, seed, delay = args
    if kind == "sweep":
        # float(d) and label=f"delay{d}" reproduce exp3's cache keys exactly,
        # so the seed-7 runs are read from disk rather than recomputed.
        h = run_phenotype("typical", seed=seed, n_bouts=N_BOUTS,
                          kcc2_delay_weeks=float(delay), label=f"delay{delay}")
    else:
        h = run_phenotype("asd_kcc2_delay", seed=seed, n_bouts=N_BOUTS)
    return (kind, seed, delay), _reduce(h)


def run_bank():
    jobs = [("sweep", s, d) for s in SEEDS for d in DELAYS]
    jobs += [("named", s, None) for s in SEEDS]
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(N_WORKERS) as pool:
        results = dict(pool.map(_job, jobs, chunksize=1))
    print(f"[exp45] {len(jobs)} runs in {time.time() - t0:.0f} s "
          f"(cached runs are instant)")
    return results


def adult(traj):
    return float(np.nanmean(np.asarray(traj, dtype=float)[-N_ADULT:]))


def mean_sd(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(np.nanmean(x)),
            "sd": float(np.nanstd(x, ddof=1)) if x.size > 1 else float("nan"),
            "min": float(np.nanmin(x)), "max": float(np.nanmax(x)),
            "n": int(np.sum(np.isfinite(x)))}


# ---------------------------------------------------------------------- #
# analysis
# ---------------------------------------------------------------------- #
def analyse(results):
    pcw = results[("sweep", SEEDS[0], 0)]["pcw"]
    named_delay = float(PHENOTYPES["asd_kcc2_delay"]["kcc2_delay_weeks"])

    # --- adult values, per seed and delay ---------------------------------
    per_seed = {}
    for s in SEEDS:
        per_seed[str(s)] = {}
        for d in DELAYS:
            h = results[("sweep", s, d)]
            per_seed[str(s)][str(d)] = {m: adult(h[m]) for m in METRICS}
        hn = results[("named", s, None)]
        per_seed[str(s)]["asd_kcc2_delay"] = {m: adult(hn[m]) for m in METRICS}

    # --- ratios to the same seed's delay-0 run ----------------------------
    ratio_tables = {m: {str(d): [] for d in DELAYS} for m in METRICS}
    named_ratio = {m: [] for m in METRICS}
    for s in SEEDS:
        base = per_seed[str(s)]["0"]
        for d in DELAYS:
            for m in METRICS:
                ratio_tables[m][str(d)].append(per_seed[str(s)][str(d)][m] / base[m])
        for m in METRICS:
            named_ratio[m].append(per_seed[str(s)]["asd_kcc2_delay"][m] / base[m])
    ratio_stats = {m: {d: dict(mean_sd(v), per_seed=v)
                       for d, v in ratio_tables[m].items()} for m in METRICS}
    named_ratio_stats = {m: dict(mean_sd(v), per_seed=v)
                         for m, v in named_ratio.items()}

    # Is the named preset literally the delay-45 sweep run?  Same seed, same
    # overrides apart from the label -> should be bit-identical.
    sweep_vs_named_max_abs_diff = 0.0
    if int(named_delay) in DELAYS:
        for s in SEEDS:
            a = results[("sweep", s, int(named_delay))]
            b = results[("named", s, None)]
            for m in METRICS:
                diff = np.nanmax(np.abs(np.asarray(a[m]) - np.asarray(b[m])))
                sweep_vs_named_max_abs_diff = max(sweep_vs_named_max_abs_diff,
                                                  float(diff))

    # --- monotonicity of the dose-response, per seed -----------------------
    rho, pval, mono_dec, n_increasing_steps = [], [], [], []
    for s in SEEDS:
        sel = np.array([per_seed[str(s)][str(d)]["mean_selectivity"] for d in DELAYS])
        r, p = stats.spearmanr(DELAYS, sel)
        rho.append(float(r)); pval.append(float(p))
        steps = np.diff(sel)
        mono_dec.append(bool(np.all(steps < 0)))
        n_increasing_steps.append(int(np.sum(steps >= 0)))
    # Same thing on the seed-mean curve, and on the E/I curve for comparison.
    sel_mean = np.array([np.mean([per_seed[str(s)][str(d)]["mean_selectivity"]
                                  for s in SEEDS]) for d in DELAYS])
    ei_rho = [float(stats.spearmanr(
        DELAYS, [per_seed[str(s)][str(d)]["ei_ratio"] for d in DELAYS])[0])
        for s in SEEDS]
    monotonicity = {
        "spearman_rho_selectivity_vs_delay_per_seed": rho,
        "spearman_p_per_seed": pval,
        "spearman_rho_mean": float(np.mean(rho)),
        "spearman_rho_sd": float(np.std(rho, ddof=1)),
        "strictly_monotone_decreasing_per_seed": mono_dec,
        "fraction_strictly_monotone_decreasing": float(np.mean(mono_dec)),
        "n_non_decreasing_steps_per_seed": n_increasing_steps,
        "seed_mean_curve_strictly_monotone_decreasing":
            bool(np.all(np.diff(sel_mean) < 0)),
        "seed_mean_curve_selectivity": sel_mean.tolist(),
        "spearman_rho_ei_vs_delay_per_seed": ei_rho,
    }

    # --- adult means per delay (absolute, not ratio) ----------------------
    adult_by_delay = {m: {str(d): mean_sd([per_seed[str(s)][str(d)][m]
                                           for s in SEEDS]) for d in DELAYS}
                      for m in METRICS}

    # --- trajectories (mean, sd over seeds) for delay 0 and 45 -------------
    trajectories = {"pcw": pcw}
    for d in (0, 45):
        trajectories[f"delay{d}"] = {}
        for m in METRICS:
            arr = np.array([results[("sweep", s, d)][m] for s in SEEDS], dtype=float)
            trajectories[f"delay{d}"][m] = {
                "mean": np.nanmean(arr, axis=0).tolist(),
                "sd": np.nanstd(arr, axis=0, ddof=1).tolist(),
            }

    # --- plasticity gain: when is STDP effectively off? --------------------
    eta_peak = 1.0  # DevelopmentalSchedule default; the gain is reported in these units
    gain_block = {"note": ("plasticity_gain = eta_peak * open_gate * brake is a product "
                           "of logistic gates and is never exactly zero; the Hebbian "
                           "update is skipped only when eta <= 0, so STDP is attenuated "
                           "rather than switched off.  Ages below are the first grid "
                           "age at which the gain is below the stated fraction of "
                           "eta_peak, identical in every seed (max cross-seed "
                           "difference reported)."),
                  "eta_peak": eta_peak}
    for d in DELAYS:
        arr = np.array([results[("sweep", s, d)]["plasticity_gain"] for s in SEEDS])
        cross_seed = float(np.max(np.abs(arr - arr[0:1])))
        g = arr[0]
        exact_zero = [pcw[i] for i in range(len(pcw)) if np.all(arr[:, i] == 0.0)]
        entry = {"max_cross_seed_abs_diff": cross_seed,
                 "ages_exactly_zero_in_every_seed": exact_zero,
                 "peak_gain": float(np.max(g)),
                 "age_of_peak_gain_pcw": float(pcw[int(np.argmax(g))]),
                 "gain_at_last_age": float(g[-1])}
        for thr in GAIN_THRESHOLDS:
            idx = np.where(g < thr * eta_peak)[0]
            # first age after the peak at which the gain is below threshold
            idx = idx[idx > int(np.argmax(g))]
            entry[f"first_age_below_{thr:g}_of_peak_pcw"] = (
                float(pcw[idx[0]]) if idx.size else None)
        gain_block[f"delay{d}"] = entry

    # --- headline: seed 7 next to the 10-seed bank -------------------------
    s7 = per_seed[str(SEED)]
    headline = {"seed7_seed": SEED, "bank_seeds": SEEDS,
                "named_phenotype_delay_weeks": named_delay}
    for m in METRICS:
        headline[m] = {
            "seed7_typical_adult": s7["0"][m],
            "seed7_delayed_adult": s7["asd_kcc2_delay"][m],
            "seed7_ratio_delayed_over_typical": named_ratio[m][SEEDS.index(SEED)],
            "bank_ratio_mean": named_ratio_stats[m]["mean"],
            "bank_ratio_sd": named_ratio_stats[m]["sd"],
            "bank_ratio_min": named_ratio_stats[m]["min"],
            "bank_ratio_max": named_ratio_stats[m]["max"],
            "bank_typical_adult_mean": adult_by_delay[m]["0"]["mean"],
            "bank_typical_adult_sd": adult_by_delay[m]["0"]["sd"],
            "bank_delayed_adult_mean": adult_by_delay[m][str(int(named_delay))]["mean"]
                if int(named_delay) in DELAYS else None,
            "bank_delayed_adult_sd": adult_by_delay[m][str(int(named_delay))]["sd"]
                if int(named_delay) in DELAYS else None,
        }
    headline["dose_response_selectivity_seed7"] = [
        s7[str(d)]["mean_selectivity"] for d in DELAYS]
    headline["dose_response_selectivity_bank_mean"] = sel_mean.tolist()
    headline["seed7_strictly_monotone_decreasing"] = mono_dec[SEEDS.index(SEED)]
    headline["seed7_spearman_rho"] = rho[SEEDS.index(SEED)]

    return {
        "experiment": "exp45_multiseed_bank",
        "description": ("Seeds 1..10 x KCC2 delays for the exp3 permanence / "
                        "dose-response figure, plus the named asd_kcc2_delay preset."),
        "settings": {"seeds": SEEDS, "delays_weeks": DELAYS, "n_bouts": N_BOUTS,
                     "grid_pcw": [float(x) for x in GRID],
                     "adult_definition": f"mean of last {N_ADULT} grid ages",
                     "sd_definition": "sample sd over seeds (ddof=1)",
                     "named_phenotype_asd_kcc2_delay_weeks": named_delay,
                     "named_phenotype_params": {k: v for k, v in
                                                PHENOTYPES["asd_kcc2_delay"].items()},
                     "sweep_delay45_vs_named_preset_max_abs_traj_diff":
                         sweep_vs_named_max_abs_diff},
        "adult_per_seed": per_seed,
        "adult_by_delay": adult_by_delay,
        "ratio_to_delay0": ratio_stats,
        "named_phenotype_ratio_to_typical": named_ratio_stats,
        "monotonicity": monotonicity,
        "trajectories": trajectories,
        "plasticity_gain": gain_block,
        "headline": headline,
    }


# ---------------------------------------------------------------------- #
# figure
# ---------------------------------------------------------------------- #
def band(ax, x, m, sd, color, label, mask=None):
    x, m, sd = (np.asarray(v, dtype=float) for v in (x, m, sd))
    if mask is not None:
        x, m, sd = x[mask], m[mask], sd[mask]
    ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.2, lw=0)
    ax.plot(x, m, "o-", ms=3, color=color, label=label)


def make_figure(res):
    P.setup_style()
    cT, cD = P.PHENO_COLORS["typical"], P.PHENO_COLORS["asd_kcc2_delay"]
    pcw = np.asarray(res["trajectories"]["pcw"])
    tr0, tr45 = res["trajectories"]["delay0"], res["trajectories"]["delay45"]
    n = len(res["settings"]["seeds"])
    lab_T = f"Typical (delay 0), n={n} seeds"
    lab_D = "ASD: KCC2 delay (45 wk)"

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))

    # (a) E/I ratio trajectories, post-birth where the ratio is meaningful
    ax = axs[0, 0]
    m = pcw >= 42
    band(ax, pcw, tr0["ei_ratio"]["mean"], tr0["ei_ratio"]["sd"], cT, lab_T, m)
    band(ax, pcw, tr45["ei_ratio"]["mean"], tr45["ei_ratio"]["sd"], cD, lab_D, m)
    ax.set_xscale("log")
    P.loglabels(ax, [50, 100, 200, 500])
    ax.set_ylim(0, None)
    ax.set_xlabel("post-conception weeks")
    ax.set_ylabel("E/I conductance ratio ($g_E/g_I$)")
    ax.set_title("a  E/I activity balance (mean $\\pm$ sd over seeds)")
    ax.legend(fontsize=8)

    # (b) map selectivity trajectories
    ax = axs[0, 1]
    band(ax, pcw, tr0["mean_selectivity"]["mean"], tr0["mean_selectivity"]["sd"],
         cT, lab_T)
    band(ax, pcw, tr45["mean_selectivity"]["mean"], tr45["mean_selectivity"]["sd"],
         cD, lab_D)
    ax.set_xscale("log")
    P.loglabels(ax, [20, 50, 100, 200, 500])
    ax.set_ylim(0, None)
    ax.set_xlabel("post-conception weeks")
    ax.set_ylabel("map sharpness (selectivity)")
    ax.set_title("b  Map selectivity (mean $\\pm$ sd over seeds)")
    ax.legend(fontsize=8)
    P.birth_line(ax)

    # (c) is built after tight_layout (below) so its two stacked sub-axes can
    # be placed inside the final slot without confusing the layout engine.
    axc = axs[1, 0]
    axc.set_axis_off()

    # (d) recovery bars: adult delayed / typical, same seed, mean +/- sd
    ax = axs[1, 1]
    names = ["E/I ratio", "E firing rate", "map sharpness"]
    keys = ["ei_ratio", "rateE", "mean_selectivity"]
    colors = ["#0072B2", "#56B4E9", cD]
    st = res["named_phenotype_ratio_to_typical"]
    vals = [st[k]["mean"] for k in keys]
    errs = [st[k]["sd"] for k in keys]
    ax.bar(names, vals, yerr=errs, color=colors, capsize=4,
           error_kw={"lw": 1.2, "color": "0.2"})
    # individual seeds as small dots so the spread is visible, not just the bar
    rng = np.random.default_rng(0)
    for i, k in enumerate(keys):
        ys = st[k]["per_seed"]
        ax.plot(i + rng.uniform(-0.15, 0.15, len(ys)), ys, "o", ms=3,
                color="0.25", alpha=0.7, zorder=3)
    ax.axhline(1.0, color="0.3", ls="--", lw=1)
    ax.text(2.4, 1.01, "typical level", fontsize=8, color="0.4", ha="right")
    ax.set_ylabel("ASD / typical  (adult, same seed)")
    ax.set_ylim(0, max(1.25, max(v + e for v, e in zip(vals, errs)) + 0.1))
    ax.set_title(f"d  Recovery, n={n} seeds (mean $\\pm$ sd)")
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax.text(i, v + e + 0.03, f"{v*100:.0f}$\\pm${e*100:.0f}%",
                ha="center", fontsize=9)

    fig.suptitle("Permanence of critical-period miswiring: 10-seed bank",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    # (c) dose-response: selectivity and E/I on separate stacked axes (not a
    # dual y-axis), both starting at zero so the effect size is not exaggerated.
    delays = res["settings"]["delays_weeks"]
    bb = axc.get_position()
    gap = 0.035
    h_each = (bb.height - gap) / 2
    ax_top = fig.add_axes([bb.x0, bb.y0 + h_each + gap, bb.width, h_each])
    ax_bot = fig.add_axes([bb.x0, bb.y0, bb.width, h_each])
    for ax, metric, color, ylab in (
            (ax_top, "mean_selectivity", cD, "adult map sharpness"),
            (ax_bot, "ei_ratio", cT, "adult E/I ratio")):
        tab = res["adult_by_delay"][metric]
        mu = [tab[str(d)]["mean"] for d in delays]
        sd = [tab[str(d)]["sd"] for d in delays]
        ax.errorbar(delays, mu, yerr=sd, fmt="o-", color=color, capsize=3, ms=4)
        ax.set_ylim(0, max(mu[i] + sd[i] for i in range(len(mu))) * 1.25)
        ax.set_ylabel(ylab, fontsize=9)
    ax_top.set_title("c  Dose-response (mean $\\pm$ sd over seeds)")
    ax_top.tick_params(labelbottom=False)
    ax_bot.set_xlabel("KCC2 switch delay (weeks)")

    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    print(f"[exp45] saved {OUT_FIG}")


# ---------------------------------------------------------------------- #
def determinism_check(seed=SEEDS[0], delay=0):
    """Re-run one simulation without the cache and compare it to the cached
    run: the bank is only meaningful if a seed reproduces bit-for-bit."""
    a = run_phenotype("typical", seed=seed, n_bouts=N_BOUTS,
                      kcc2_delay_weeks=float(delay), label=f"delay{delay}")
    b = run_phenotype("typical", seed=seed, n_bouts=N_BOUTS, cache=False,
                      kcc2_delay_weeks=float(delay), label=f"delay{delay}")
    diffs = {m: float(np.nanmax(np.abs(np.asarray(a[m]) - np.asarray(b[m]))))
             for m in METRICS}
    return {"seed": seed, "delay_weeks": delay, "max_abs_diff_cached_vs_fresh": diffs,
            "bit_identical": bool(all(v == 0.0 for v in diffs.values()))}


def main():
    results = run_bank()
    res = analyse(results)
    res["determinism_check"] = determinism_check()
    print(f"[exp45] determinism check: {res['determinism_check']}")
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=1)
    print(f"[exp45] wrote {OUT_JSON}")

    h = res["headline"]
    print(f"[exp45] named phenotype asd_kcc2_delay uses "
          f"{h['named_phenotype_delay_weeks']:g} weeks delay")
    for m in METRICS:
        b = h[m]
        print(f"[exp45] {m:17s} delayed/typical: seed7 = "
              f"{b['seed7_ratio_delayed_over_typical']:.3f}; "
              f"bank = {b['bank_ratio_mean']:.3f} +/- {b['bank_ratio_sd']:.3f} "
              f"[{b['bank_ratio_min']:.3f}, {b['bank_ratio_max']:.3f}]")
    mo = res["monotonicity"]
    print(f"[exp45] Spearman rho(selectivity, delay) per seed: "
          + ", ".join(f"{r:.2f}" for r in mo['spearman_rho_selectivity_vs_delay_per_seed']))
    print(f"[exp45] strictly monotone decreasing in "
          f"{mo['fraction_strictly_monotone_decreasing']*100:.0f}% of seeds; "
          f"seed-mean curve monotone: {mo['seed_mean_curve_strictly_monotone_decreasing']}")
    for d in DELAYS:
        g = res["plasticity_gain"][f"delay{d}"]
        print(f"[exp45] delay {d:2d}: gain peak {g['peak_gain']:.3f} at "
              f"{g['age_of_peak_gain_pcw']:g} pcw; <1% of peak from "
              f"{g['first_age_below_0.01_of_peak_pcw']} pcw; exact zeros: "
              f"{g['ages_exactly_zero_in_every_seed']}")
    make_figure(res)


if __name__ == "__main__":
    main()
