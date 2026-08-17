"""Run all experiments in sequence and regenerate every figure.

Run:  python experiments/run_all.py
"""

from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import exp1_gaba_switch
import exp2_critical_period_map
import exp3_permanence
import exp4_neuromodulation_timing
import exp5_bumetanide_heterogeneity
import exp6_connectome_bridge
import exp7_regional_topography
import exp8_abide_validation
import exp9_abide2_replication
import exp10_real_connectome
import exp11_analytic_reduction
import exp12_permanence_analytic
import exp13_permanence_principle
import exp14_leak_falsification
import exp15_controllability
import exp16_optimal_control
import exp17_optimal_validation
import exp18_optimal_schedule
import exp19_developmental_archaeology
import exp20_developmental_clock_real
import exp22_sensory_biotype
import exp23_pv_sst_gamma
import exp24_closed_loop
import exp25_task_evoked
import exp26_cross_species


def main():
    for mod in (exp1_gaba_switch, exp2_critical_period_map, exp3_permanence,
                exp4_neuromodulation_timing, exp5_bumetanide_heterogeneity,
                exp6_connectome_bridge, exp7_regional_topography,
                exp8_abide_validation, exp9_abide2_replication,
                exp10_real_connectome, exp11_analytic_reduction,
                exp12_permanence_analytic, exp13_permanence_principle,
                exp14_leak_falsification, exp15_controllability,
                exp16_optimal_control, exp17_optimal_validation,
                exp18_optimal_schedule, exp19_developmental_archaeology,
                exp20_developmental_clock_real, exp22_sensory_biotype,
                exp23_pv_sst_gamma, exp24_closed_loop, exp25_task_evoked,
                exp26_cross_species):
        print(f"\n===== {mod.__name__} =====")
        mod.main()


if __name__ == "__main__":
    main()
