"""Standalone genuine-referenced peak scores and calibrated score addition."""
from dataclasses import dataclass
import math

import numpy as np

from .core import fit_evidence, normal_means


@dataclass(frozen=True)
class _DiagonalPeak:
    means: np.ndarray
    weights: np.ndarray
    denominators: np.ndarray

    def evaluate(self, fields):
        fields = np.asarray(fields, dtype=np.float64)
        if fields.ndim != 3 or fields.shape[1:] != self.means.shape or not np.isfinite(fields).all():
            raise ValueError("complete finite field descriptors with the fitted shape are required")
        residual = fields - self.means
        energy = np.einsum("nmd,d,nmd->nm", residual, self.weights, residual) / self.denominators
        if not np.isfinite(energy).all():
            raise ArithmeticError("nonfinite diagonal field evidence")
        return {"energy": energy, "peak": energy.max(axis=1)}


def fit_peak(genuine_fields, forged_fields, candidate_mask, *, estimator="spectral"):
    """Fit T or its matched diagonal control from [documents, fields, features].

    Use complete genuine references and tagged training forgeries. Each tag row
    has equal total weight. Both estimators center each field on its genuine mean.
    """
    if estimator == "spectral":
        return fit_evidence(genuine_fields, forged_fields, candidate_mask, field_only=True)
    if estimator != "diagonal":
        raise ValueError("estimator must be spectral or diagonal")
    normal = np.asarray(genuine_fields, dtype=np.float64)
    forged = np.asarray(forged_fields, dtype=np.float64)
    tags = np.asarray(candidate_mask)
    if normal.ndim != 3 or forged.ndim != 3 or forged.shape[1:] != normal.shape[1:]:
        raise ValueError("genuine and forged fields must have the same field and descriptor dimensions")
    n, m, d = normal.shape
    if n < 2 or len(forged) < 1 or m < 2 or d < 1 or not np.isfinite(forged).all():
        raise ValueError("at least two genuine references, one finite forgery and two fields are required")
    if tags.dtype != np.bool_ or tags.shape != (len(forged), m) or not tags.any(axis=1).all():
        raise ValueError("each fitting forgery needs a nonempty boolean candidate mask")
    means = normal_means(normal)
    genuine = normal - means
    altered = forged - means
    pi = tags / tags.sum(axis=1, keepdims=True)
    cn = np.einsum("nmd,m,nmd->d", genuine, pi.mean(axis=0), genuine) / (n - 1)
    cf = np.einsum("nmd,nm,nmd->d", altered, pi, altered) / len(forged)
    tau = math.fsum(cn) / d
    kappa = 1 + 1 / n
    if tau == 0:
        return _DiagonalPeak(means, np.zeros(d), np.ones(m))
    # Whitening and projecting the diagonal contrast gives this diagonal of W.
    weights = np.maximum(cf - kappa * cn, 0) / np.square(kappa * cn + tau)
    if not weights.any():
        return _DiagonalPeak(means, weights, np.ones(m))
    denominator = kappa * np.einsum("nmd,d,nmd->m", genuine, weights, genuine) / (n - 1)
    denominator += tau * weights.sum()
    if not np.isfinite(denominator).all() or np.any(denominator <= 0):
        raise ArithmeticError("invalid diagonal evidence scale")
    return _DiagonalPeak(means, weights, denominator)


def score_peak(model, fields, *, complete=None):
    """Return raw maximum field evidence T, using zero on incomplete documents."""
    fields = np.asarray(fields)
    if fields.ndim != 3 or fields.shape[1:] != model.means.shape:
        raise ValueError("field and descriptor dimensions must match the fitted estimator")
    if complete is None:
        return model.evaluate(fields)["peak"]
    mask = np.asarray(complete)
    if mask.dtype != np.bool_ or mask.shape != (len(fields),):
        raise ValueError("complete must contain a boolean for every document")
    result = np.zeros(len(fields), dtype=np.float64)
    result[mask] = model.evaluate(fields[mask])["peak"]
    return result


def combine_scores(genuine_calibration, scores):
    """Average detector scores after standardizing each on genuine calibration documents.

    Each matrix has one row per document and one column per score in the same
    order. Use independent genuine calibration rows from the same fit for all
    components. A single component keeps its original units.
    """
    cal = np.asarray(genuine_calibration, dtype=np.float64)
    query = np.asarray(scores, dtype=np.float64)
    if (cal.ndim != 2 or query.ndim != 2 or cal.shape[1] != query.shape[1]
            or cal.shape[1] < 1 or len(cal) == 0):
        raise ValueError("calibration and query must be row-by-component matrices with matching columns")
    if not np.isfinite(cal).all() or not np.isfinite(query).all():
        raise ValueError("calibration and query scores must be finite")
    if query.shape[1] == 1:
        return query[:, 0].copy()
    sd = cal.std(axis=0, ddof=0)
    varying = np.any(cal != cal[0], axis=0) & (sd > 0)
    scaled = np.zeros_like(query)
    scaled[:, varying] = (query[:, varying] - cal[:, varying].mean(axis=0)) / sd[varying]
    return scaled.mean(axis=1)
