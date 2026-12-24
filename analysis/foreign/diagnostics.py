"""Structural diagnostics that explain WHEN the information requirement bites.

Every quantity here is POST HOC.  It was written after the pre-declared readings of exp57 and
exp58 had been computed, in order to explain a refutation rather than to soften it, and it is
labelled post hoc wherever it is reported.  None of it changes a declared threshold or a declared
verdict.

The three numbers, and why each one matters

  f_cellspecific         Of the variance the identity read-out actually sees -- each cell's
                         tuning profile after its own mean is removed, which is exactly what
                         `metrics.map_similarity` correlates -- what fraction is CELL-SPECIFIC
                         rather than shared by the whole population?  When this is small, the
                         population-mean target is already nearly the right target for every
                         cell, and a controller needs no cell-specific information at all.  The
                         ladder's K = 0 rung is the direct behavioural test of the same thing.

  deficit_pr             The effective number of dimensions the frozen deficit occupies, as the
                         participation ratio of its singular spectrum.  A one-dimensional deficit
                         can be repaired by one scalar; a high-dimensional one cannot.  This is
                         the quantity that decides whether a one-scalar controller can place a
                         map, and it is a property of the INSULT and the architecture, not of the
                         controller.

  scalar_alignment       |cos| between the direction a one-scalar controller would step in and
                         the direction that actually closes the deficit.  It converts "one scalar
                         was enough / was not enough" into a measured number that predicts which.
"""

from __future__ import annotations

import numpy as np


def row_centred(Q):
    """What `metrics.map_similarity` correlates: each row with its own mean removed."""
    A = np.asarray(Q, dtype=float)
    return A - A.mean(1, keepdims=True)


def f_cellspecific(Q):
    """Fraction of the read-out-relevant variance that is cell-specific, in [0, 1]."""
    Qc = row_centred(Q)
    tot = float((Qc ** 2).sum())
    if tot <= 0:
        return None
    common = Qc.mean(0, keepdims=True)
    return float(((Qc - common) ** 2).sum() / tot)


def participation_ratio(Mx):
    """Effective rank of a matrix: (sum s^2)^2 / sum s^4.  1 for a rank-one matrix."""
    s = np.linalg.svd(np.asarray(Mx, dtype=float), compute_uv=False)
    s2 = s ** 2
    d = float((s2 ** 2).sum())
    if d <= 0:
        return None
    return float((s2.sum() ** 2) / d)


def deficit_pr(Q_typ, Q_frozen):
    """Effective dimensionality of the frozen deficit, in the read-out's own space."""
    return participation_ratio(row_centred(Q_typ) - row_centred(Q_frozen))


def alignment(A, Bm):
    """Mean |cos| between corresponding rows of two direction matrices."""
    A = np.asarray(A, dtype=float)
    Bm = np.asarray(Bm, dtype=float)
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(Bm, axis=1)
    ok = (na > 1e-300) & (nb > 1e-300)
    if not ok.any():
        return None
    c = (A[ok] * Bm[ok]).sum(1) / (na[ok] * nb[ok])
    return float(np.mean(np.abs(np.clip(c, -1.0, 1.0))))


def project_out(D, W):
    """Remove from each row of D the component parallel to the same row of W."""
    D = np.asarray(D, dtype=float)
    W = np.asarray(W, dtype=float)
    n2 = (W ** 2).sum(1)
    n2[n2 == 0] = 1.0
    return D - ((D * W).sum(1) / n2)[:, None] * W


def bundle(Q_typ, Q_frozen, scalar_dir=None, oracle_dir=None):
    """All three diagnostics in one dict, with None where an input was not supplied."""
    out = {"f_cellspecific_of_target": f_cellspecific(Q_typ),
           "f_cellspecific_of_frozen": f_cellspecific(Q_frozen),
           "deficit_participation_ratio": deficit_pr(Q_typ, Q_frozen),
           "target_participation_ratio": participation_ratio(
               row_centred(Q_typ) - row_centred(Q_typ).mean(0, keepdims=True)),
           "n_cells": int(np.shape(Q_typ)[0]), "n_features": int(np.shape(Q_typ)[1]),
           "post_hoc": True,
           "note": "written after the pre-declared readings were computed, to explain them; "
                   "changes no declared threshold and no declared verdict"}
    if scalar_dir is not None and oracle_dir is not None:
        out["scalar_arm_alignment_with_deficit"] = alignment(scalar_dir, oracle_dir)
    return out
