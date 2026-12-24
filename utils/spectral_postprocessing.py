"""Deployment-only HarmoNet postprocessing; never applied inside training.

Even windows use SciPy's native half-sample-centered interior convention.
Arrays retain their original grid (no resampling); sub-grid peak fitting must
account for this convention separately. Historical explicit settings are valid.
"""
import numpy as np
from scipy.signal import savgol_filter

DEFAULT_SG_WINDOW = 14
DEFAULT_SG_ORDER = 3


def validate_sg(window, order, points=1024):
    if not isinstance(window, int) or not isinstance(order, int):
        raise ValueError('SG window and order must be integers')
    if window == 0 and order >= 0:
        return
    if not (3 <= window <= points and 0 <= order < window):
        raise ValueError('Require SG window=0 (disabled), or 3 <= window <= points and 0 <= order < window')


def smooth_prediction(values, window=DEFAULT_SG_WINDOW, order=DEFAULT_SG_ORDER):
    """Filter the last axis, then clamp nonnegative; do not normalize targets."""
    values = np.asarray(values)
    validate_sg(window, order, values.shape[-1])
    filtered = savgol_filter(values, window, order, axis=-1, mode='interp') if window else values
    return np.maximum(filtered, 0)
