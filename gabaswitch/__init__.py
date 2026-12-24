"""gabaswitch -- a developmental spiking-network model of the GABA switch.

In-silico model of dynamic excitatory/inhibitory dysregulation and critical
periods in autism.  The GABA_A reversal potential shifts from depolarising to
hyperpolarising over development as the chloride cotransporters NKCC1 and KCC2
mature -- a trajectory grounded in real BrainSpan gene-expression archetypes.
An ASD-linked *delay* of that switch mistimes the critical-period plasticity
window relative to a fixed schedule of sensory experience, degrading feature-map
formation, and the resulting structural miswiring persists even after E/I
activity is homeostatically renormalised in adulthood.

Quick start
-----------
>>> from gabaswitch import make_phenotype, default_pcw_grid
>>> net = make_phenotype("typical", seed=0)
>>> hist = net.develop(default_pcw_grid(), n_bouts=3)
>>> hist["mean_selectivity"][-1]      # adult map sharpness
"""

from __future__ import annotations

from .brainspan import BrainSpanGrounding
from .connectome import (HopfConnectome, atypicality_gains,
                         make_structural_connectivity)
from .developmental import (PHENOTYPES, DevelopmentalSchedule,
                            DevelopmentalState)
from .neuron import BiophysConfig, run_bout
from .network import (DevelopmentalNetwork, NetworkConfig, default_pcw_grid,
                      make_phenotype)
from .stimuli import SensoryEnvironment

__version__ = "0.1.0"

__all__ = [
    "BrainSpanGrounding",
    "DevelopmentalSchedule", "DevelopmentalState", "PHENOTYPES",
    "BiophysConfig", "run_bout",
    "SensoryEnvironment",
    "NetworkConfig", "DevelopmentalNetwork", "make_phenotype",
    "default_pcw_grid",
    "HopfConnectome", "make_structural_connectivity", "atypicality_gains",
]
