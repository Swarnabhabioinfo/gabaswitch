"""Test-suite pinning the qualitative behaviour of the model.

Kept fast by using a small network and short developmental grid.  The scientific
claims are asserted as *directions* (monotone switch, delayed window, permanent
selectivity gap, rate stabilisation) rather than exact numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from gabaswitch import (BrainSpanGrounding, DevelopmentalSchedule,
                        NetworkConfig, make_phenotype)
from gabaswitch import metrics as M
from gabaswitch.neuron import BiophysConfig
from gabaswitch.plasticity import (alive_ee_count, structural_prune,
                                   threshold_homeostasis)
from gabaswitch.stimuli import SensoryEnvironment


# --------------------------------------------------------------------------- #
# small, fast fixtures
# --------------------------------------------------------------------------- #
def small_config():
    return NetworkConfig(N_E=120, N_I=30, N_in=16, n_patterns=8)


def small_env():
    return SensoryEnvironment(N_in=16, n_patterns=8, frames_per_bout=12)


def small_grid():
    return np.unique(np.round(np.geomspace(20, 300, 10), 1))


# --------------------------------------------------------------------------- #
# BrainSpan grounding
# --------------------------------------------------------------------------- #
def test_grounding_loads_and_is_monotone():
    g = BrainSpanGrounding()
    assert g.provenance in ("brainspan-archetype", "brainspan-genes", "canonical")
    pcw = np.geomspace(8, 500, 60)
    k, n = g.kcc2(pcw), g.nkcc1(pcw)
    assert np.all((k >= 0) & (k <= 1)) and np.all((n >= 0) & (n <= 1))
    assert k[-1] > k[0]                       # KCC2 rises
    assert n[-1] < n[0]                       # NKCC1 falls
    c = g.chloride_maturation(pcw)
    assert c[-1] > c[0] and np.all((c >= 0) & (c <= 1))


def test_delay_shifts_maturation_later():
    g = BrainSpanGrounding()
    pcw = np.geomspace(8, 500, 200)
    c0 = g.chloride_maturation(pcw, delay_weeks=0)
    cD = g.chloride_maturation(pcw, delay_weeks=45)
    # delayed curve reaches the half-way point at a later age
    half0 = pcw[np.argmin(np.abs(c0 - 0.5))]
    halfD = pcw[np.argmin(np.abs(cD - 0.5))]
    assert halfD > half0


def test_canonical_fallback():
    # canonical only when BOTH the gene table and the archetype export are absent
    g = BrainSpanGrounding(brainspan_dir="/does/not/exist",
                           genes_path="/does/not/exist")
    assert g.provenance == "canonical"
    assert 0 < g.kcc2(200) <= 1


def test_gene_specific_grounding_preferred():
    # with the real SLC12A5/SLC12A2 table present, grounding is gene-specific and
    # places the KCC2 rise later than the immature start (chloride matures)
    g = BrainSpanGrounding()
    if g.provenance == "brainspan-genes":
        assert g.chloride_maturation(10.0) < g.chloride_maturation(150.0)
        assert 30.0 < g.switch_pcw < 200.0


# --------------------------------------------------------------------------- #
# developmental schedule
# --------------------------------------------------------------------------- #
def test_e_gaba_switches_sign_relative_to_rest():
    sch = DevelopmentalSchedule()
    e_young = sch.E_gaba(12)     # immature -> depolarising (above rest -65)
    e_old = sch.E_gaba(400)      # mature   -> hyperpolarising (below rest)
    assert e_young > -65 > e_old
    assert sch.E_gaba(12) > sch.E_gaba(400)


def test_delayed_window_peaks_later_and_weaker():
    g = BrainSpanGrounding()
    typ = DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=0)
    dly = DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=45)
    pcw = np.geomspace(10, 400, 400)
    et, ed = typ.plasticity_gain(pcw), dly.plasticity_gain(pcw)
    assert pcw[np.argmax(ed)] > pcw[np.argmax(et)]      # later
    assert ed.max() < et.max()                          # weaker
    assert np.all((et >= 0) & (et <= typ.eta_peak + 1e-9))


def test_pruning_increases_with_age():
    sch = DevelopmentalSchedule()
    assert sch.pruning_rate(20) < sch.pruning_rate(200)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def test_selectivity_extremes():
    n_pat = 8
    sharp = np.zeros((30, n_pat)); sharp[:, 2] = 10          # all fire one feature
    flat = np.ones((30, n_pat)) * 5                          # untuned
    assert M.mean_selectivity(sharp) > 0.9
    assert M.mean_selectivity(flat) < 0.1


def test_map_similarity_identity():
    rng = np.random.default_rng(0)
    r = rng.integers(0, 8, size=(40, 8)).astype(float) + 1
    assert M.map_similarity(r, r) > 0.99


def test_ei_ratio_is_finite_when_gI_zero():
    v = M.ei_conductance_ratio(5.0, 0.0)
    assert np.isfinite(v) and v <= 20.0


# --------------------------------------------------------------------------- #
# plasticity primitives
# --------------------------------------------------------------------------- #
def test_structural_prune_is_monotone():
    net = make_phenotype("typical", seed=0, config=small_config(),
                         env=small_env())
    before = alive_ee_count(net.state)
    structural_prune(net.state, pruning_rate=1.0, base_fraction=0.1)
    after = alive_ee_count(net.state)
    assert after < before
    # dead edges never revive
    structural_prune(net.state, pruning_rate=1.0, base_fraction=0.1)
    assert alive_ee_count(net.state) <= after


def test_threshold_homeostasis_direction():
    net = make_phenotype("typical", seed=0, config=small_config(),
                         env=small_env())
    N = net.cfg.N_E + net.cfg.N_I
    counts = np.full(N, 100, dtype=np.int64)     # way above target -> raise theta
    threshold_homeostasis(net.state, counts, dur_s=1.0, target_E=8, target_I=15,
                          rate=0.2)
    assert np.all(net.state["theta"][:net.cfg.N_E] > 0)


# --------------------------------------------------------------------------- #
# network integration
# --------------------------------------------------------------------------- #
def test_network_builds_and_runs_one_bout():
    net = make_phenotype("typical", seed=1, config=small_config(),
                         env=small_env())
    ep = net.run_epoch(60.0, n_bouts=1, learn=True)
    assert np.isfinite(ep["rateE"]) and ep["rateE"] >= 0
    rec = net.probe_map(pcw=200.0)
    assert rec["resp"].shape == (net.cfg.N_E, net.cfg.n_patterns)


def test_reproducible_development():
    def adult(seed):
        net = make_phenotype("typical", seed=seed, config=small_config(),
                             env=small_env())
        h = net.develop(small_grid(), n_bouts=2, probe=True)
        return h["mean_selectivity"][-1]
    assert np.isclose(adult(3), adult(3), atol=1e-9)


@pytest.mark.slow
def test_headline_permanent_deficit_with_normalised_rate():
    """Typical builds a sharper adult map than the KCC2-delay phenotype, while
    adult firing rates are comparable (E/I activity renormalises)."""
    g = BrainSpanGrounding()
    cfg, env, grid = small_config(), small_env(), small_grid()
    hT = make_phenotype("typical", seed=5, grounding=g, config=cfg,
                        env=env).develop(grid, n_bouts=3)
    hD = make_phenotype("asd_kcc2_delay", seed=5, grounding=g, config=cfg,
                        env=env).develop(grid, n_bouts=3)
    selT = np.nanmean(hT["mean_selectivity"][-3:])
    selD = np.nanmean(hD["mean_selectivity"][-3:])
    assert selT > selD                                   # permanent map deficit
    # adult firing rate recovers to a comparable level
    assert abs(hT["rateE"][-1] - hD["rateE"][-1]) < 0.5 * hT["rateE"][-1] + 1.0


def test_biophys_config_defaults_sane():
    bio = BiophysConfig()
    assert bio.V_reset < bio.V_th < bio.E_exc
    assert bio.EL < bio.V_th


# --------------------------------------------------------------------------- #
# connectome bridge (Project 3)
# --------------------------------------------------------------------------- #
from gabaswitch import connectome as CN


def test_structural_connectome_properties():
    SC, dist, hemi, homotopic, names = CN.make_structural_connectivity(seed=0)
    assert SC.shape == (68, 68)
    assert np.allclose(SC, SC.T)                      # symmetric
    assert np.allclose(np.diag(SC), 0.0)             # no self-loops
    iu = np.triu_indices(68, 1)
    homo_w = np.mean([SC[i, j] for i, j in homotopic])
    assert homo_w > SC[iu].mean()                     # homotopic boost
    # exponential distance rule: weight anticorrelates with distance
    assert np.corrcoef(np.log(SC[iu] + 1e-9), dist[iu])[0, 1] < -0.3


def test_atypicality_gains_positive_for_deficit():
    detune, noise = CN.atypicality_gains(0.50, 0.38)
    assert detune > 0 and noise > 0
    assert CN.atypicality_gains(0.5, 0.5) == (0.0, 0.0)


def test_typical_fc_resembles_sc():
    SC, dist, hemi, homotopic, names = CN.make_structural_connectivity(seed=0)
    net = CN.HopfConnectome(SC, G=1.0)
    FC, _ = net.simulate_bold_fc(duration_s=150.0, seed=1)
    iu = np.triu_indices(68, 1)
    assert np.corrcoef(FC[iu], SC[iu])[0, 1] > 0.25   # FC shaped by SC
    assert -1.0 <= FC[iu].mean() <= 1.0


@pytest.mark.slow
def test_local_delay_causes_long_range_hypoconnectivity():
    """The macro headline: a local perturbation reduces long-range FC more than
    local FC (long-range hypoconnectivity)."""
    SC, dist, hemi, homotopic, names = CN.make_structural_connectivity(seed=0)
    cats = CN.pair_categories(dist, hemi, homotopic)
    net = CN.HopfConnectome(SC, G=1.0)
    detune, noise = CN.atypicality_gains(0.50, 0.37)
    atyp = np.ones(net.N)

    def mean_fc(**kw):
        return np.mean([net.simulate_bold_fc(duration_s=180.0, seed=s, **kw)[0]
                        for s in (1, 2, 3)], axis=0)

    st = CN.fc_summary(mean_fc(), cats)
    sa = CN.fc_summary(mean_fc(atypicality=atyp, detune=detune, noise_gain=noise),
                       cats)
    local_drop = (st["short_intra"] - sa["short_intra"]) / st["short_intra"]
    long_drop = (st["interhemispheric"] - sa["interhemispheric"]) / st["interhemispheric"]
    assert sa["all"] < st["all"]                       # overall hypoconnectivity
    assert long_drop > local_drop                      # preferentially long-range


# --------------------------------------------------------------------------- #
# regional heterogeneity (Exp 7)
# --------------------------------------------------------------------------- #
from gabaswitch import regional as RG


def test_region_maps_cover_all_dk_regions():
    from gabaswitch.connectome import DK_REGIONS
    assert set(RG.BRAINSPAN_AREA_OF_DK) == set(DK_REGIONS)
    assert set(RG.DK_NETWORK) == set(DK_REGIONS)
    nets = RG.node_networks()
    assert nets.shape == (68,)
    assert set(np.unique(nets)).issubset(set(RG.NETWORKS))


def test_maturation_gradient_sensory_before_association():
    mp = RG.brainspan_area_midpoints()
    if not mp:
        pytest.skip("BrainSpan data unavailable")
    # primary sensory areas mature before prefrontal association cortex
    assert mp["V1C"] < mp["DFC"]
    assert mp["A1C"] < mp["MFC"]


def test_earlier_maturation_more_vulnerable():
    mat = np.array([24.0, 60.0, 200.0])
    brake = RG.maturation_to_brake(mat)
    assert brake[0] < brake[1] < brake[2]              # earlier -> earlier brake
    # deficit decreases with later brake (from the measured curve direction)
    d = RG.deficit_from_brake(brake, [55, 115], [0.30, 0.11])
    assert d[0] > d[1] > d[2]


def test_connectome_from_real_coords():
    rng = np.random.default_rng(0)
    coords = rng.normal(0, 40, size=(20, 3))
    coords[:10, 0] = -np.abs(coords[:10, 0])          # left
    coords[10:, 0] = np.abs(coords[10:, 0])           # right
    SC, dist, hemi, homotopic = CN.structural_connectivity_from_coords(coords, seed=0)
    assert SC.shape == (20, 20)
    assert np.allclose(SC, SC.T) and np.allclose(np.diag(SC), 0.0)
    assert hemi.sum() == 10                            # 10 right-hemisphere nodes


def test_participation_coefficient():
    # two dense modules with a couple of between-module links
    SC = np.zeros((6, 6))
    SC[:3, :3] = 1; SC[3:, 3:] = 1; np.fill_diagonal(SC, 0)
    SC[2, 3] = SC[3, 2] = 1                             # one connector edge
    part = np.array([0, 0, 0, 1, 1, 1])
    pc = CN.participation_coefficient(SC, part)
    assert pc.shape == (6,)
    assert (pc >= 0).all() and (pc <= 1).all()
    # the connector nodes (2, 3) are more integrative than purely-within nodes (0, 5)
    assert pc[2] > pc[0] and pc[3] > pc[5]


def test_hcp_connectome_loads_if_present():
    import os
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.exists(os.path.join(here, "data", "hcp_connectome",
                                       "consensusSC_wei.npy")):
        pytest.skip("real HCP connectome not bundled")
    SC = CN.load_hcp_connectome()
    assert SC.shape == (100, 100)
    assert np.allclose(SC, SC.T) and np.allclose(np.diag(SC), 0.0)
    assert (SC >= 0).all()


def test_two_node_fc_closed_form_properties():
    """The analytic FC = 4kγ/(4γ²+Δω²) (Exp 11 / docs/DERIVATION.md)."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "experiments"))
    import exp11_analytic_reduction as e11
    a = -0.02
    # peak at Δω=0 equals k/(k-a), in (0,1)
    for k in (0.02, 0.1, 0.3):
        peak = e11.fc_theory(a, k, 0.0)
        assert np.isclose(peak, k / (k - a)) and 0 < peak < 1
    # monotone decreasing in detuning
    dws = np.linspace(0, 0.5, 20)
    fc = [e11.fc_theory(a, 0.1, d) for d in dws]
    assert all(fc[i] >= fc[i + 1] - 1e-12 for i in range(len(fc) - 1))
    # monotone increasing in coupling (at fixed detuning)
    ks = np.linspace(0.01, 0.5, 20)
    fck = [e11.fc_theory(a, k, 0.2) for k in ks]
    assert all(fck[i] <= fck[i + 1] + 1e-12 for i in range(len(fck) - 1))
    # weak coupling loses a larger *fraction* under detuning than strong coupling
    frac_weak = 1 - e11.fc_theory(a, 0.01, 0.30) / e11.fc_theory(a, 0.01, 0.04)
    frac_strong = 1 - e11.fc_theory(a, 0.30, 0.30) / e11.fc_theory(a, 0.30, 0.04)
    assert frac_weak > frac_strong


def test_permanence_two_timescale_dissociation():
    """Exp 12 / docs/PERMANENCE_DERIVATION.md: rate recovers for every delay,
    structure freezes at a delay-dependent (declining) value."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "experiments"))
    import exp12_permanence_analytic as e12
    S0, r0 = e12.run_reduced(0.0)[0][-1], e12.run_reduced(0.0)[1][-1]
    Sstar, Rstar = [], []
    for d in (0.0, 20.0, 40.0, 60.0):
        S, R, _, _ = e12.run_reduced(d)
        Sstar.append(S[-1]); Rstar.append(R[-1])
    # rate recovers to the target for every delay (∂r*/∂d ≈ 0)
    assert all(abs(r - e12.RHO) < 1e-2 for r in Rstar)
    # structure declines monotonically with delay (∂S*/∂d < 0)
    assert all(Sstar[i] > Sstar[i + 1] for i in range(len(Sstar) - 1))
    # drive-selectivity is invariant under a pure gain rescale (the lemma)
    rng = np.random.default_rng(0)
    D = rng.random((50, e12.N_PAT)) + 0.1
    assert np.isclose(e12.selectivity_drive(D), e12.selectivity_drive(7.3 * D))


def test_permanence_general_principle():
    """Exp 13: the dissociation is generic across model classes, and holds IFF the
    homeostatic actuator is orthogonal to the tuning (direction) subspace."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "experiments"))
    import exp13_permanence_principle as e13
    # robustness: for every plasticity x homeostat class, adult rate recovers to
    # target while adult selectivity is frozen below typical
    for pl in e13.PLASTICITY:
        for ho in e13.HOMEOSTAT:
            S0, R0, _ = e13.run_variant(0.0, pl, ho)
            Sd, Rd, _ = e13.run_variant(30.0, pl, ho)
            assert abs(Rd[-1] - e13.RHO) < 1e-2          # activity recovers, any class
            assert abs(R0[-1] - e13.RHO) < 1e-2
            assert Sd[-1] < 0.95 * S0[-1]                # structure frozen deficient
    # necessary condition: a pure magnitude/offset actuator leaves selectivity
    # EXACTLY invariant; a direction-subspace actuator does not
    W = e13.tuned_population()
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    rng = np.random.default_rng(1)
    v = rng.standard_normal(W.shape)
    perp = v - np.sum(v * Wn, axis=1, keepdims=True) * Wn
    perp = perp / np.linalg.norm(perp, axis=1, keepdims=True)
    S0 = e13.selectivity_drive(W)
    assert np.isclose(e13.selectivity_drive(W + 1.5 * Wn), S0)      # magnitude: invariant
    assert abs(e13.selectivity_drive(W + 1.5 * perp) - S0) > 1e-3   # direction: moves it


def test_homeostatic_leak_mechanism():
    """Exp 14: the homeostatic-scaling leak. leak=0 is purely radial (weight
    directions exactly preserved -- the orthogonal, biological homeostat); leak>0
    redirects part of the same correction orthogonally, moving the direction."""
    from gabaswitch.plasticity import homeostatic_scale
    rng = np.random.default_rng(0)
    N_E, N_in = 24, 16
    W0 = rng.random((N_E, N_in)) + 0.1
    mask = np.ones((N_E, N_in), dtype=np.uint8)
    sc = np.full(N_E, 4.0)                      # 4 Hz < 8 Hz target -> correction > 0

    def cosines(Wnew):
        num = np.sum(Wnew * W0, axis=1)
        den = np.linalg.norm(Wnew, axis=1) * np.linalg.norm(W0, axis=1) + 1e-12
        return num / den

    st0 = {"W_ff": W0.copy(), "N_E": N_E, "ff_mask": mask}
    homeostatic_scale(st0, sc, 1.0, target_rate=8.0, rate=0.5, leak=0.0)
    assert np.allclose(cosines(st0["W_ff"]), 1.0)          # radial: direction untouched
    assert not np.allclose(st0["W_ff"], W0)                # but magnitude did change

    st1 = {"W_ff": W0.copy(), "N_E": N_E, "ff_mask": mask}
    homeostatic_scale(st1, sc, 1.0, target_rate=8.0, rate=0.5, leak=1.0,
                      rng=np.random.default_rng(1))
    assert np.mean(cosines(st1["W_ff"])) < 0.999           # leak: direction moved


def test_controllability_gradients_not_orthogonal():
    """Exp 15: on a genuine nonlinear cell the mean-rate and selectivity gradients are
    anti-aligned (>90°), NOT orthogonal — the load-bearing evidence that the clean
    orthogonality picture holds only in an idealized limit."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "experiments"))
    import exp15_controllability as e15
    rng = np.random.default_rng(0)
    theta = 0.15
    for _ in range(8):
        w = e15.make_cell(rng.uniform(0, 180), e15.SIGMA, rng, blur=2.0, noise=0.0)
        gR = e15._grad(e15.rbar, w, theta)
        gS = e15._grad(e15.selec, w, theta)
        cos = np.dot(gR, gS) / (np.linalg.norm(gR) * np.linalg.norm(gS) + 1e-12)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        assert ang > 100.0          # anti-aligned, not orthogonal (would be 90°)


def test_optimal_control_derives_critical_period():
    """Exp 16: the optimal plasticity schedule (Pontryagin) is a bounded pulse -- a
    critical period is derived; higher protection-risk deploys less plasticity; typical
    biology approximates the optimum and a delay is sub-optimal; rescue has an interior
    optimum (an inverted-U)."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "experiments"))
    import exp16_optimal_control as e16
    C = 0.45
    eta, m, J = e16.solve_optimal(1.0, C)
    pk = eta.max()
    # the optimal schedule is confined to the learnable window (a critical period)
    assert eta[e16.TT < e16.T_ONSET].max() < 0.06 * pk
    assert eta[e16.TT > e16.T_BRAKE + 0.12].max() < 0.06 * pk
    assert eta[(e16.TT > 0.3) & (e16.TT < 0.5)].max() > 0.3 * pk
    # higher protection-risk rho deploys less peak plasticity
    peaks = [e16.solve_optimal(r, C)[0].max() for r in (0.0, 1.0, 3.0)]
    assert peaks[0] > peaks[1] > peaks[2]
    # typical biology approximates the optimum; a KCC2 delay is worse
    peak_opt = e16.solve_optimal(1.2, C)[0].max()
    Jt = e16.payoff(e16.eta_bio(0.0, peak=peak_opt), 1.2, C)[0]
    Jd = e16.payoff(e16.eta_bio(0.24, peak=peak_opt), 1.2, C)[0]
    assert Jt > Jd
    # rescue timing: interior optimum (fails before onset and after brake)
    base = e16.eta_bio(0.24, peak=peak_opt)
    trs = e16.np.linspace(0.02, 0.95, 40)
    Jr = e16.np.array([e16.payoff(e16.np.clip(base + 1.5 * peak_opt * e16.np.exp(
        -0.5 * ((e16.TT - tr) / 0.045) ** 2), 0.0, e16.H), 1.2, C)[0] for tr in trs])
    assert 0 < Jr.argmax() < len(trs) - 1         # peak is interior, not at an endpoint
    assert e16.T_ONSET < trs[Jr.argmax()] < e16.T_BRAKE


def test_optimal_validation_schedules_budget_matched():
    """Exp 17: the FRONT/SPREAD/LATE schedules imposed in the spiking model carry an
    equal plasticity budget (fair comparison) and are confined to the learnable window."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "experiments"))
    import exp17_optimal_validation as e17
    scheds, eta_typ, B, typ = e17.build_schedules()
    dt = e17.trapz_weights(e17.GRID)
    budgets = {k: float(np.sum(v * dt)) for k, v in scheds.items()}
    # equal total plasticity budget across the three schedules (within one grid cell)
    assert max(budgets.values()) - min(budgets.values()) < 0.12 * B
    win = (e17.GRID >= e17.W_LO) & (e17.GRID <= e17.W_HI)
    for v in scheds.values():
        assert v[~win].max() < 1e-9                 # nothing outside the learnable window
    # FRONT puts its mass earlier than LATE
    centroid = lambda v: float(np.sum(e17.GRID * v * dt) / (np.sum(v * dt) + 1e-12))
    assert centroid(scheds["front"]) < centroid(scheds["late"])


def test_exp18_box_schedule_budget_and_cap():
    """Exp 18: the imposed one-window schedule has height B/width capped at the peak,
    is confined to [onset, onset+width], and a narrower window is taller at equal budget."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "experiments"))
    import exp18_optimal_schedule as e18
    B = 30.0
    narrow, wide = e18.box_eta(50, 16, B), e18.box_eta(50, 50, B)
    assert narrow.max() >= wide.max()                  # narrower -> taller (same budget)
    assert narrow.max() <= 1.0 + 1e-9                  # capped at eta_peak
    assert narrow.max() > 0
    assert np.allclose(narrow[e18.GRID < 50.0], 0.0)   # nothing before onset
    assert np.allclose(narrow[e18.GRID > 50.0 + 16.0 + 1e-6], 0.0)  # nothing after offset


def test_developmental_archaeology_blind_clock_lemma():
    """Exp 19: the permanence result read as identifiability. Adult ACTIVITY carries
    (essentially) zero Fisher information about the developmental insult timing d -- the
    integral-control homeostat forces r*(d) to target for every d -- while adult STRUCTURE
    S*(d) declines monotonically and carries the information. This 'blind clock' is what
    makes the frozen structural deficit an accurate developmental clock and adult activity
    useless for dating it (the basis of the developmental-archaeology method)."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "experiments"))
    import exp12_permanence_analytic as e12
    ds = np.linspace(0, 80, 81)
    S = np.array([e12.run_reduced(d)[0][-1] for d in ds])
    R = np.array([e12.run_reduced(d)[1][-1] for d in ds])
    dS, dR = np.gradient(S, ds), np.gradient(R, ds)
    # activity is a blind clock: its sensitivity to d is orders below structure's
    assert np.abs(dR).max() / np.abs(dS).max() < 1e-3
    # structure is a monotone-decreasing clock over the identifiable range
    assert S[0] > S[-1]
    assert np.all(np.diff(S) <= 1e-6)                  # non-increasing
    # Fisher information (Gaussian identity): structure >> activity
    sigma = 0.02
    I_S = (dS ** 2 / sigma ** 2).max()
    I_R = (dR ** 2 / sigma ** 2).max()
    assert I_S > 100 * I_R
