# gabaswitch

Simulation, statistical analysis, and figure-generation code for the *PLOS Computational Biology* manuscript:

> *Critical-period closure rules and near-threshold immature GABA govern whether a delayed chloride switch degrades map refinement in a spiking cortical model*  
> Swarnabha Chowdhury, Dinesh Gupta

Public release tag: **`v1.0.1`** (2026-12-24).

---

## Repository Layout

| Path | Description |
| :--- | :--- |
| `gabaswitch/` | Core spiking cortical network model (400 excitatory / 100 inhibitory conductance-based neurons, developmental chloride schedules, STDP, threshold adaptation, synaptic scaling, and map-sharpness readouts). |
| `experiments/` | Simulation drivers for the primary experiment (`exp70_*`), biophysical and computational controls (`exp71_*`–`exp73a_*`), extended network analyses (`exp74_*`, `exp75_*`), and pruning-mode checks (`exp76_*`). |
| `analysis/` | Statistical reading, paired/BCa bootstrap confidence interval, and secondary analysis scripts (`exp70_reading.py`, `exp70s_secondary_reading.py`, `exp70f_foreign_ceilings.py`, `exp70_ledger.py`, `exp57_foreign_bonoclopath.py`). |
| `tools/` | Unit/known-answer test suites (`test_exp70_reading.py`, `test_exp70_secondary.py`, `test_make_figures_exp70.py`, `check_core_unchanged.py`) and figure/table utilities. |
| `update_2026-12-02/` | PLOS figure export and S3 Data table export utilities. |
| `requirements.txt` | Python package versions used for the simulations and analyses. |
| `RELEASE_NOTES.md` | Release and packaging notes for `v1.0.1` and `v1.0.0`. |
| `CITATION.cff` | Machine-readable citation metadata. |
| `LICENSE` | MIT License. |

---

## Installation

The simulations were run under **Python 3.12** with NumPy, SciPy, Numba, scikit-learn, pandas, and Matplotlib:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For deterministic multi-core execution across workers, set single-threaded BLAS/OpenMP environment variables:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
```

---

## Running Unit Tests

The self-contained known-answer and unit tests run directly from the repository root without external data:

```bash
python3 tools/test_exp70_reading.py
python3 tools/test_exp70_secondary.py
python3 tools/test_make_figures_exp70.py
```

---

## Companion Data Deposit (Zenodo)

Simulation outputs and input datasets are archived separately in the companion Zenodo deposit:

| Archive | Contents |
| :--- | :--- |
| `gabaswitch-v1.0.1.zip` | Snapshot of this repository at tag `v1.0.1`. |
| `inputs.zip` | Input tables used to fit developmental chloride schedules (BrainSpan `SLC12A5`/`SLC12A2` transcript tables and pooled timing data), and copies of S1 Data and S2 Data. |
| `results.zip` | Numerical simulation outputs and analysis summaries (`.json`, `.npz`, `.csv`). |
| `supporting_information.zip` | The manuscript's supporting information: S1 Text, S1–S6 Tables, S1–S7 Figs and S1–S3 Data. |
| `SHA256SUMS.txt` | SHA-256 checksums for all deposit archives. |

To run analysis or figure scripts against the archived numerical outputs, verify and unpack `inputs.zip` and `results.zip` into the repository root:

```bash
sha256sum -c SHA256SUMS.txt
unzip inputs.zip -d /path/to/gabaswitch
unzip results.zip -d /path/to/gabaswitch
```

### Reproducibility Notes

* **Numerical precision across hardware:** The Numba-compiled core uses fast floating-point math, and synaptic pruning order depends on tie-breaking in the underlying sort routine. Repeat runs on the same CPU/software stack reproduce outputs bit-for-bit; runs on different CPUs or NumPy/Numba versions can show small floating-point differences without affecting summary verdicts.
* **External BrainSpan archive:** Scripts that refit the chloride schedule from scratch read the full BrainSpan RNA-Seq gene matrix (`brainspan_genes_matrix.zip`, downloadable from https://www.brainspan.org), whereas all downstream analyses and figures can be reproduced directly from the archived `inputs.zip` and `results.zip` files.
* **Packaging note:** Prior to public release, code comments and usage strings were tidied for clarity and workstation-specific paths were replaced with portable defaults (`python3` / `sys.executable`) without altering model equations, parameters, random-number logic, or statistical calculations.

## License

Released under the MIT License (see `LICENSE`).
