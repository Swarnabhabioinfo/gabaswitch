# Release v1.0.1 (2026-12-24)

Changes from v1.0.0:

- File paths that pointed to the original workstation are now relative to the repository. Inputs kept outside the repository (the BrainSpan export, the gene labels, the pooled timing table and the ModelDB files) are looked for in folders beside it, under the same names as before.
- `requirements.txt` can now be read by pip: Numba 0.62.1 and scikit-learn 1.5.2 were added, and the platform and CPU lines are now comments.

No model equations, parameters, random-number logic or statistical calculations were changed.

# Public Release v1.0.0 (2026-12-22)

This repository contains the `gabaswitch` spiking cortical network model, simulation drivers, statistical analysis scripts, unit tests, and figure/table generation code accompanying the PLOS Computational Biology manuscript:

> *Critical-period closure rules and near-threshold immature GABA govern whether a delayed chloride switch degrades map refinement in a spiking cortical model* (Swarnabha Chowdhury, Dinesh Gupta).

## Packaging note
Prior to public release, code comments and usage strings were tidied for clarity, workstation-specific file paths were replaced with portable defaults (`python3` / `sys.executable`), and internal workflow logs were omitted. No model equations, parameters, random-number logic, or statistical calculations were altered. Full input tables and numerical simulation outputs are archived in the accompanying Zenodo deposit.
