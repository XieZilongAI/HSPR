import numpy as np


def normalize_counts(counts):
    """Equation 1. A constant row has no relative evidence and maps to zero."""
    counts = np.asarray(counts, dtype=np.float32)
    if counts.ndim != 2 or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError('Expected a finite, non-negative count matrix')
    cap = np.percentile(counts, 95, axis=1, keepdims=True)
    clipped = np.minimum(counts, cap).astype(np.float32)
    clipped -= clipped.min(axis=1, keepdims=True)
    span = clipped.max(axis=1, keepdims=True)
    return np.divide(.95 * clipped, span, out=np.zeros_like(clipped), where=span > 0)


calculated_reg_proximity = normalize_counts
calculated_obj_proximity = normalize_counts
