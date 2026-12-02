"""Recenter learned quantile offsets on an unchanged forecasting path."""

import numpy as np


def replay_intervals(baseline, candidate, *, first=0, stop=512):
    """Replace q10–q90 offsets around q50 on [first, stop), in original units.

    Inputs have the same lead positions and nine ascending quantiles on the last axis.
    The candidate may end before the baseline, as long as it covers the changed leads.
    Promote to float64 as in the archived scoring replay.
    """
    result = np.array(baseline, dtype=np.float64, copy=True)
    reference = np.asarray(candidate, dtype=np.float64)
    if result.ndim < 2 or result.shape[-1] != 9 or reference.shape[:-2] != result.shape[:-2]:
        raise ValueError("Expected paired forecasts ending in (lead, nine quantiles)")
    if reference.ndim != result.ndim or reference.shape[-1] != 9:
        raise ValueError("Expected paired forecasts ending in (lead, nine quantiles)")
    end = min(stop, result.shape[-2])
    if not 0 <= first <= stop or reference.shape[-2] < end:
        raise ValueError("Invalid lead band or candidate coverage")
    candidate_band = reference[..., first:end, :]
    offset = candidate_band - candidate_band[..., 4:5]
    band = result[..., first:end, :]
    middle = band[..., 4].copy()
    band[...] = middle[..., None] + offset
    band[..., 4] = middle
    return result
