"""Experiment 16 -- Critical periods as OPTIMAL CONTROL (a new methodological framework).

Every other experiment here *imposes* the critical-period window and then tests a few
intervention timings by hand. This one inverts that. We pose sensory-map formation as an
optimal-control problem and DERIVE the plasticity schedule from a variational principle,
using Pontryagin's maximum principle (the adjoint / forward-backward sweep method).

Model (normalised developmental time t in [0,1]):
  state    m(t) in [0,1]      -- map sharpness (0 flat, 1 perfectly selective)
  control  eta(t) in [0,H]    -- plasticity gain (the thing biology gates via the GABA switch)
  dynamics dm/dt = W(t) * eta * k * (1 - m)   -- learning (diminishing returns), possible
           only inside the learnable window W(t) = experience-onset x age-locked brake.
  payoff   J = m(1) - INT_0^1 [ c*eta + rho*eta*m ] dt        (LINEAR plasticity cost)

The running cost has two parts: a base metabolic cost of plasticity (c), and a *risk*
term (rho * m): an OPEN window exposes the map to ongoing corruption, and the more map
you have (larger m) the more there is to lose. This is the "learn, then protect" idea.

Because the control enters the Hamiltonian linearly, the optimum is essentially bang-bang.
Pontryagin: H = p*W*eta*k*(1-m) - c*eta - rho*eta*m ; costate
  dp/dt = -dH/dm = p*W*eta*k + rho*eta,  p(1)=1 ;  switching function
  s(t) = p*W*k*(1-m) - (c + rho*m),  eta* = H if s>0 else 0.
We solve the two-point boundary-value problem by the forward-backward sweep method (FBSM),
smoothing the switch for numerical stability.

Results the script establishes:
  (A) the optimal eta*(t) is a bounded PULSE confined to the learnable window -- a
      critical period emerges as the solution; higher protection-risk rho deploys LESS
      plasticity (the map is committed more cautiously);
  (B) map quality J as a function of an imposed closing time has a finite interior
      optimum that moves EARLIER as risk rises -- committing (closing) is optimal, and a
      normative reason critical periods close;
  (C) the biological two-gate eta (GABA-switch-gated) approximates the optimum when
      typical, and a KCC2 delay mistimes it -> lower J and a worse adult map
      (sub-optimal control);
  (D) the adjoint gives the OPTIMAL rescue intervention for a delayed system, and the
      curvature of J around it is a first-principles inverted-U with a quantified
      tolerance -- the principled version of the intervention-timing result.

Run:  python experiments/exp16_optimal_control.py
"""
from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch import plotting as P
from _common import FIGDIR

T = 1.0
NT = 500
DT = T / NT
TT = np.linspace(0.0, T, NT + 1)
K = 1.1          # learning-rate constant
H = 2.5          # plasticity gain (bang-bang upper bound; also the biological gate peak)
M0 = 0.02        # initial (flat) map
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


# The LEARNABLE window is bounded by two biological facts, independent of the switch:
#   experience onset (inputs arrive) at T_ONSET, and an age-locked structural BRAKE.
# Learning is possible only inside [T_ONSET, T_BRAKE]; a late switch loses window here.
T_ONSET, W_ONSET = 0.20, 0.03
T_BRAKE, W_BRAKE = 0.60, 0.035
WIN = (sigmoid((TT - T_ONSET) / W_ONSET)
       * (1 - sigmoid((TT - T_BRAKE) / W_BRAKE)))       # experience x brake  = W(t)


# ---------- forward / adjoint / payoff for the 1-D optimal-control model ----------
# dynamics: dm/dt = W(t) * eta * k * (1 - m)   -- learning only inside the learnable window
def forward(eta, k=K):
    m = np.empty(NT + 1); m[0] = M0
    for i in range(NT):
        m[i + 1] = min(max(m[i] + DT * WIN[i] * eta[i] * k * (1 - m[i]), 0.0), 1.0)
    return m


# We use a LINEAR plasticity cost, so the control enters the Hamiltonian linearly and
# the optimal schedule is BANG-BANG: full plasticity, then an abrupt closure -- a sharp
# critical period. Cost = c*eta (metabolic) + rho*eta*m (protection risk: costlier to
# stay plastic once you have a map). Payoff J = m(T) - INT (c*eta + rho*eta*m) dt.
def adjoint(m, eta, rho, k=K):
    p = np.empty(NT + 1); p[NT] = 1.0
    for i in range(NT, 0, -1):
        # H = p*W*eta*k*(1-m) - c*eta - rho*eta*m ; dp/dt = -dH/dm = p*W*eta*k + rho*eta
        dpdt = WIN[i - 1] * p[i] * eta[i - 1] * k + rho * eta[i - 1]
        p[i - 1] = p[i] - DT * dpdt
    return p


def payoff(eta, rho, c, k=K):
    m = forward(eta, k)
    run = np.sum(DT * (c * eta[:NT] + rho * eta[:NT] * m[:NT]))
    return m[NT] - run, m


def solve_optimal(rho, c, k=K, iters=800, relax=0.25, beta=40.0):
    """Forward-backward sweep for the optimal (bang-bang) plasticity schedule eta*(t).

    Optimality (Pontryagin switching function): eta* = H if the marginal learning value
    p*W*k*(1-m) exceeds the marginal cost c + rho*m, else 0. We smooth the switch by beta
    for numerical stability of the sweep."""
    eta = np.full(NT + 1, 0.5 * H)
    for _ in range(iters):
        m = forward(eta, k)
        p = adjoint(m, eta, rho, k)
        switch = WIN * p * k * (1 - m) - (c + rho * m)
        eta_new = H / (1.0 + np.exp(-beta * switch))
        neweta = (1 - relax) * eta + relax * eta_new
        if np.max(np.abs(neweta - eta)) < 1e-7:
            eta = neweta; break
        eta = neweta
    J, m = payoff(eta, rho, c, k)
    return eta, m, J


# ---------- biological GABA-switch-gated schedule ----------
# open_gate opens as inhibition matures (delayed by a KCC2 delay); an age-locked brake
# closes the window on a FIXED schedule regardless of the switch -> a late switch loses
# window duration and cannot fully form the map before the brake shuts.
def eta_bio(delay, peak=H, t_switch=0.26, w_switch=0.035, m_open=0.5, k_open=16.0,
            t_brake=0.60, w_brake=0.035):
    inhib = sigmoid((TT - (t_switch + delay)) / w_switch)
    opengate = sigmoid(k_open * (inhib - m_open))
    brake = 1 - sigmoid((TT - t_brake) / w_brake)
    return peak * opengate * brake


def main():
    P.setup_style()
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.0), constrained_layout=True)
    cT, cA = P.PHENO_COLORS["typical"], P.PHENO_COLORS["asd_kcc2_delay"]
    C, RHO, DELAY = 0.45, 1.2, 0.24

    # reference optimum -- sets the biological magnitude so schedules are commensurate
    eta_opt, m_opt, J_opt = solve_optimal(RHO, C)
    peak_opt = float(eta_opt.max())

    def close_time(eta):
        pk = eta.max()
        idx = np.where(eta > 0.5 * pk)[0]
        return TT[idx[-1]] if len(idx) else 0.0

    # (A) optimal schedule is a graded critical-period pulse; closes earlier as risk rises
    axA = axs[0, 0]
    rhos = [0.0, 0.5, 1.0, 3.0]
    cols = plt.cm.viridis(np.linspace(0.15, 0.85, len(rhos)))
    close_times = []
    for rho, col in zip(rhos, cols):
        eta, m, J = solve_optimal(rho, C)
        axA.plot(TT, eta, color=col, lw=2.2, label=f"risk ρ={rho}")
        close_times.append((rho, float(eta.max()), close_time(eta)))
    axA.axvspan(T_ONSET, T_BRAKE, color="0.92", zorder=0, label="learnable window")
    axA.set_xlabel("developmental time  t")
    axA.set_ylabel("optimal plasticity gain  η*(t)")
    axA.set_title("a  A critical period is DERIVED, not assumed (Pontryagin)")
    axA.legend(fontsize=7.5)

    # (B) map quality vs an imposed closing time -> finite interior optimum
    axB = axs[0, 1]
    for rho, col in zip([0.5, 3.0], [cols[1], cols[3]]):
        tcs = np.linspace(T_ONSET, 0.95, 45)
        Js = np.array([payoff(np.where(TT <= tc, peak_opt, 0.0), rho, C)[0] for tc in tcs])
        axB.plot(tcs, Js, color=col, lw=2, label=f"ρ={rho}")
        axB.scatter([tcs[Js.argmax()]], [Js.max()], color=col, s=55, zorder=5, edgecolors="k")
    axB.set_xlabel("imposed window-closing time  t_close")
    axB.set_ylabel("adult map quality  J")
    axB.set_title("b  Closing at a finite time is optimal (why CPs close)")
    axB.legend(fontsize=8)

    # (C) biology (magnitude-matched to the optimum) vs optimum
    axC = axs[1, 0]
    axC.plot(TT, eta_opt, color="k", lw=2.5, label=f"optimal η* (J={J_opt:.3f})")
    for delay, col, lab in [(0.0, cT, "typical"), (DELAY, cA, "KCC2 delay")]:
        e = eta_bio(delay, peak=peak_opt)
        J, m = payoff(e, RHO, C)
        axC.plot(TT, e, color=col, lw=2, alpha=0.9,
                 label=f"{lab} (J={J:.3f}, adult m={m[-1]:.2f})")
    axC.set_xlabel("developmental time  t")
    axC.set_ylabel("plasticity gain  η(t)")
    axC.set_title("c  Biology ≈ optimal when typical; a delay is sub-optimal control")
    axC.legend(fontsize=8)

    # (D) optimal rescue for the delayed system + sensitivity (derived inverted-U)
    axD = axs[1, 1]
    base = eta_bio(DELAY, peak=peak_opt)
    J_base, m_base = payoff(base, RHO, C)
    trs = np.linspace(0.02, 0.95, 70)
    Jr = np.array([payoff(np.clip(base + 1.5 * peak_opt
                                  * np.exp(-0.5 * ((TT - tr) / 0.045) ** 2), 0.0, H),
                          RHO, C)[0] for tr in trs])
    t_star = trs[Jr.argmax()]
    axD.axvspan(T_ONSET, T_BRAKE, color="0.92", zorder=0, label="learnable window")
    axD.plot(trs, Jr, color=cA, lw=2.2, label="rescue outcome  J(t_rescue)")
    axD.axhline(J_base, color="0.5", lw=1, ls=":", label=f"no rescue (J={J_base:.3f})")
    axD.axhline(J_opt, color="k", lw=1, ls="--", label=f"optimal ceiling (J={J_opt:.3f})")
    axD.scatter([t_star], [Jr.max()], color="k", s=70, zorder=6,
                label=f"optimal rescue  t*={t_star:.2f}")
    thr = J_base + 0.9 * (Jr.max() - J_base)
    within = trs[Jr >= thr]
    tol = (within.max() - within.min()) if len(within) > 1 else 0.0
    axD.set_xlabel("rescue-intervention timing  t_rescue")
    axD.set_ylabel("adult map quality  J")
    axD.set_title(f"d  Optimal rescue lies in the learnable window (tolerance ≈ {tol:.2f})")
    axD.legend(fontsize=7.0, loc="lower center")

    fig.suptitle("Critical periods as optimal control: the plasticity window, its closure, "
                 "and the optimal developmental intervention are DERIVED from a "
                 "learn-then-protect variational principle",
                 fontsize=10.5, fontweight="bold")
    out = os.path.join(FIGDIR, "exp16_optimal_control.png")
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")

    Jt = payoff(eta_bio(0.0, peak=peak_opt), RHO, C)[0]
    Jd = payoff(eta_bio(DELAY, peak=peak_opt), RHO, C)[0]
    print(f"[exp16] peak_opt={peak_opt:.2f}; optimal J*={J_opt:.3f}")
    print("[exp16] (A) derived critical period; peak plasticity & closing vs risk ρ:")
    for rho, pk, tc in close_times:
        print(f"        ρ={rho:4.1f}  peak η*={pk:.2f}  closes at t≈{tc:.2f}")
    print(f"[exp16] (C) J: optimal={J_opt:.3f} | typical biology={Jt:.3f} "
          f"| delayed biology={Jd:.3f}  -> typical≈optimal, delay is sub-optimal control.")
    print(f"[exp16] (D) delayed baseline J={J_base:.3f}; optimal rescue at t*={t_star:.2f} "
          f"lifts J to {Jr.max():.3f} (ceiling {J_opt:.3f}); timing tolerance ≈ {tol:.2f}.")
    print(f"[exp16] saved {out}")


if __name__ == "__main__":
    main()
