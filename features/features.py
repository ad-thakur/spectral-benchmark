"""
features.py — Hand-engineered spectral features for the GBT classifier.

These mirror the kind of domain-informed features you'd build in a real
astrophysical pipeline: local statistics, peak candidates, and shape descriptors.
Each feature has a physical motivation — no black-box transforms.
"""

import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d


def extract_features(spectra: np.ndarray) -> np.ndarray:
    """
    Extract a fixed-length feature vector from each spectrum.

    Args:
        spectra: shape (N, L)
    Returns:
        features: shape (N, n_features)
    """
    return np.stack([_features_single(s) for s in spectra], axis=0)


def _features_single(s: np.ndarray) -> np.ndarray:
    L = len(s)

    # --- Global statistics ---
    global_mean   = s.mean()
    global_std    = s.std()
    global_max    = s.max()
    global_min    = s.min()
    global_range  = global_max - global_min

    # Max normalised by noise estimate — crude SNR proxy
    noise_est     = global_std  # valid for pure noise; biased upward if peak present
    max_snr_proxy = global_max / (noise_est + 1e-8)

    # --- Peak candidates via scipy ---
    # Prominence threshold: must stand out above local baseline
    peaks, props = find_peaks(s, prominence=0.5 * global_std, width=2)

    n_peaks           = len(peaks)
    max_prominence    = props["prominences"].max()    if n_peaks > 0 else 0.0
    max_peak_width    = props["widths"].max()         if n_peaks > 0 else 0.0
    mean_peak_spacing = np.diff(peaks).mean()         if n_peaks > 1 else 0.0

    # --- Local statistics in sliding windows ---
    # Compare the noisiest and quietest thirds of the spectrum
    third = L // 3
    stds  = [s[i*third:(i+1)*third].std() for i in range(3)]
    local_std_max   = max(stds)
    local_std_min   = min(stds)
    local_std_ratio = local_std_max / (local_std_min + 1e-8)

    # --- Smoothed residual ---
    # Difference between raw spectrum and a heavily smoothed version
    # Large residuals indicate localised structure (i.e. a peak)
    smoothed   = uniform_filter1d(s, size=20)
    residual   = s - smoothed
    res_max    = residual.max()
    res_std    = residual.std()

    # --- Kurtosis proxy ---
    # Peaked distributions have high kurtosis; flat noise has kurtosis ~3
    if global_std > 0:
        kurtosis = np.mean(((s - global_mean) / global_std) ** 4)
    else:
        kurtosis = 0.0

    return np.array([
        global_mean,
        global_std,
        global_max,
        global_min,
        global_range,
        max_snr_proxy,
        float(n_peaks),
        max_prominence,
        max_peak_width,
        mean_peak_spacing,
        local_std_max,
        local_std_min,
        local_std_ratio,
        res_max,
        res_std,
        kurtosis,
    ], dtype=np.float32)


FEATURE_NAMES = [
    "global_mean",
    "global_std",
    "global_max",
    "global_min",
    "global_range",
    "max_snr_proxy",
    "n_peaks",
    "max_prominence",
    "max_peak_width",
    "mean_peak_spacing",
    "local_std_max",
    "local_std_min",
    "local_std_ratio",
    "res_max",
    "res_std",
    "kurtosis",
]
