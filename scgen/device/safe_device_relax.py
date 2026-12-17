"""FIRE projections and nonfinite prediction handling. Convergence uses unclipped forces."""

import math

import numpy as np

PREDICTION_ERROR = "FloatingPointError: Nonfinite potential prediction"
PROJECTION_ERROR = "FloatingPointError: Nonfinite projected forces"
STATE_ERROR = "FloatingPointError: Nonfinite device FIRE state"


def cap_projected_forces(projected, force_cap):
    """Uniformly scale each system in its constraint tangent; preserve small F.

    Caller provides finite full-slot float64 forces with zero padding. Normalize
    BEFORE squaring, so even 1e300 cannot produce an inf norm and zero step. No
    per-component/per-atom clipping or extra constraint projection is performed.
    """
    import torch

    maximum = projected.abs().amax(dim=(1, 2))
    normalizer = torch.where(maximum > 0, maximum, 1.0)
    normalized = projected / normalizer[:, None, None]
    unit_norm = torch.linalg.vector_norm(normalized, dim=2).amax(dim=1)
    denominator = torch.where(unit_norm > 0, unit_norm, 1.0)
    clipped = maximum > force_cap / denominator
    candidate = normalized * (force_cap / denominator)[:, None, None]
    return torch.where(clipped[:, None, None], candidate, projected), clipped


def _json_tensor(value):
    """Failure-only evidence; retain nonfinite values as standard-JSON strings."""
    array = value.detach().cpu().numpy()

    def convert(item):
        if isinstance(item, list):
            return [convert(x) for x in item]
        if isinstance(item, float) and not math.isfinite(item):
            return "nan" if math.isnan(item) else ("+inf" if item > 0 else "-inf")
        return item

    nonfinite = [
        dict(index=index.tolist(), value=convert(float(array[tuple(index)])))
        for index in np.argwhere(~np.isfinite(array))
    ]
    return convert(array.tolist()), nonfinite


def _json_number(value):
    if math.isfinite(value):
        return float(value)
    return "nan" if math.isnan(value) else ("+inf" if value > 0 else "-inf")
