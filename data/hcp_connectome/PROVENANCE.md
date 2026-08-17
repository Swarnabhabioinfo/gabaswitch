# Real HCP structural connectome (Schaefer-100)

Source: Hansen et al. (2023), "Integrating brain structure and function..."
netneurolab/hansen_many_networks (fetched via `netneurotools.datasets.fetch_hansen_manynetworks`).

- `consensusSC_wei.npy`  100x100 group-consensus **weighted** structural connectome (HCP diffusion tractography, distance-dependent consensus). REAL tractography.
- `consensusSC.npy`      100x100 binary consensus SC.
- `haemodynamic_connectivity.npy` 100x100 group fMRI FC (used only to verify parcel ordering vs the ABIDE Schaefer-100 timeseries; edgewise r=0.83).

Parcellation: Schaefer-2018 100-parcel / 7-network, standard (nilearn) order —
verified to match the ABIDE ROI-timeseries order.
