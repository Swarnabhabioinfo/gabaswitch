"""Build the gene-specific chloride-cotransporter table from real BrainSpan data.

This replaces the phenomenological "Early/Late" archetype proxy with the exact
human developmental trajectories of the two cation-chloride cotransporters that
set E_GABA:

    KCC2  = SLC12A5   (chloride extruder; rises with maturation)
    NKCC1 = SLC12A2   (chloride loader; high early)

Source (public, citable):
    BrainSpan: Atlas of the Developing Human Brain (2013). RNA-Seq Gencode v10
    summarized to genes (RPKM). www.brainspan.org
    Well-known file: /api/v2/well_known_file_download/267666525
    Underlying study: Kang et al., Nature 2011 (478:483-489).

Processing (fully deterministic):
  1. Download genes_matrix_csv.zip (~62 MB) if the CSV is not already cached.
  2. From rows_metadata.csv find the row numbers of SLC12A5 and SLC12A2, pull
     those two rows of expression_matrix.csv (RPKM across 524 samples).
  3. From columns_metadata.csv convert every sample's age to post-conception
     weeks (pcw): prenatal ages are already pcw; postnatal months/years are
     mapped as pcw = 40 + weeks_after_term (mos*4.345, yrs*52.14).
  4. Write data/brainspan_chloride/brainspan_chloride_genes.csv with columns
     pcw, age_label, SLC12A5_KCC2_rpkm, SLC12A2_NKCC1_rpkm.

Run:  python experiments/build_brainspan_chloride.py
The output CSV is version-controlled, so the download only needs to run once.
"""

from __future__ import annotations

import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "data", "brainspan_chloride")
OUT_CSV = os.path.join(OUTDIR, "brainspan_chloride_genes.csv")
BRAINSPAN_URL = "https://www.brainspan.org/api/v2/well_known_file_download/267666525"
GENES = {"SLC12A5": "KCC2", "SLC12A2": "NKCC1"}


def _age_to_pcw(label: str) -> float:
    n, unit = label.strip().split()
    n = float(n)
    if unit == "pcw":
        return n
    if unit == "mos":
        return 40.0 + n * 4.345          # postnatal months -> weeks post-conception
    if unit == "yrs":
        return 40.0 + n * 52.14
    return np.nan


def build(cache_zip: str = None):
    os.makedirs(OUTDIR, exist_ok=True)
    if cache_zip is None:
        cache_zip = os.path.join(OUTDIR, "brainspan_genes_matrix.zip")
    if not os.path.exists(cache_zip):
        import urllib.request
        print(f"[build] downloading BrainSpan gene matrix -> {cache_zip} ...")
        urllib.request.urlretrieve(BRAINSPAN_URL, cache_zip)
    with zipfile.ZipFile(cache_zip) as z:
        rows = pd.read_csv(z.open("rows_metadata.csv"))
        cols = pd.read_csv(z.open("columns_metadata.csv"))
        want = {}
        for sym in GENES:
            hit = rows[rows.gene_symbol == sym]
            if hit.empty:
                raise RuntimeError(f"{sym} not found in BrainSpan rows_metadata")
            want[int(hit.iloc[0].row_num)] = sym
        # pull only the two gene rows out of the 183 MB expression matrix
        expr = {}
        with z.open("expression_matrix.csv") as fh:
            for raw in io.TextIOWrapper(fh, encoding="utf-8"):
                rn = int(raw.split(",", 1)[0])
                if rn in want:
                    expr[want[rn]] = np.array(raw.strip().split(",")[1:], float)
                    if len(expr) == len(want):
                        break
    pcw = np.array([_age_to_pcw(a) for a in cols.age.values])
    df = pd.DataFrame({
        "pcw": np.round(pcw, 3), "age_label": cols.age.values,
        "SLC12A5_KCC2_rpkm": np.round(expr["SLC12A5"], 4),
        "SLC12A2_NKCC1_rpkm": np.round(expr["SLC12A2"], 4)})
    df.to_csv(OUT_CSV, index=False)
    print(f"[build] wrote {OUT_CSV}  ({len(df)} samples, "
          f"{int((pcw < 40).sum())} prenatal)")
    return df


if __name__ == "__main__":
    build(cache_zip=sys.argv[1] if len(sys.argv) > 1 else None)
