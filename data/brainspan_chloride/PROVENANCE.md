# BrainSpan chloride-cotransporter table — provenance

`brainspan_chloride_genes.csv` holds the **exact human developmental trajectories**
of the two genes that set E_GABA, used to ground the model's GABA switch:

| gene | protein | role | BrainSpan row |
|------|---------|------|---------------|
| `SLC12A5` | KCC2 | chloride **extruder** (rises with maturation → hyperpolarising GABA) | 5508 |
| `SLC12A2` | NKCC1 | chloride **loader** (high early → depolarising GABA) | 901 |

## Source (public, citable)
- **BrainSpan: Atlas of the Developing Human Brain** (2013). *RNA-Seq Gencode v10
  summarized to genes* (RPKM). https://www.brainspan.org
  - Download: `/api/v2/well_known_file_download/267666525` (`genes_matrix_csv.zip`, ~62 MB)
- Underlying study: **Kang et al., Nature 2011** (478:483–489).

## Processing (deterministic; see `experiments/build_brainspan_chloride.py`)
1. Locate `SLC12A5`/`SLC12A2` in `rows_metadata.csv`; pull those two rows of the
   RPKM `expression_matrix.csv` across all 524 samples.
2. Convert each sample age to post-conception weeks (pcw): prenatal ages are pcw;
   postnatal `mos`/`yrs` → `pcw = 40 + weeks_after_term` (mos·4.345, yrs·52.14).
3. Write `pcw, age_label, SLC12A5_KCC2_rpkm, SLC12A2_NKCC1_rpkm` (524 rows,
   237 prenatal).

## What it changes
`gabaswitch.brainspan.BrainSpanGrounding` loads this table first (provenance
`"brainspan-genes"`), overriding the earlier Early/Late **archetype proxy**.
Fitting the identical logistic pipeline to the real genes places the E_GABA
sign-switch (c = KCC2/(KCC2+NKCC1) = 0.5) at **~56 pcw** (early postnatal),
consistent with the known late human GABA switch, versus ~24 pcw for the
archetype proxy. The model's central result (the permanence dissociation:
E/I 95 % / rate 100 % / map 74 % recovery) is **unchanged** under either
grounding — it is a consequence of the KCC2 *delay*, not the absolute switch age.
