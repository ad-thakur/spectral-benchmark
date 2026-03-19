"""
simulate.py — Generate synthetic 1D spectral data with Gaussian peaks embedded in noise.

Each spectrum is a 1D array of length SPECTRUM_LEN.
Label = 1 if a peak is present, 0 if noise only.
SNR is drawn randomly per positive sample so the dataset spans a range of difficulty.
"""

import numpy as np
from dataclasses import dataclass


SPECTRUM_LEN = 256      # Number of channels per spectrum
N_SAMPLES    = 5000     # Total spectra (positive + negative)
POS_FRACTION = 0.3      # Class imbalance: ~30% positive (peak present) — realistic
SNR_RANGE    = (1.0, 8.0)  # Signal-to-noise ratio range for positive samples
NOISE_STD    = 1.0      # Baseline Gaussian noise std
SEED         = 42


@dataclass
class SimulatedDataset:
    spectra:  np.ndarray   # shape (N, SPECTRUM_LEN)
    labels:   np.ndarray   # shape (N,) — 0 or 1
    snrs:     np.ndarray   # shape (N,) — NaN for negatives
    peak_pos: np.ndarray   # shape (N,) — channel index of peak, -1 for negatives


def generate_spectrum_with_peak(rng: np.random.Generator, snr: float) -> tuple[np.ndarray, int]:
    """Return (spectrum, peak_channel) with a single Gaussian peak at a random position."""
    noise = rng.normal(0, NOISE_STD, SPECTRUM_LEN)

    # Random peak position, kept away from edges so the peak is fully visible
    peak_channel = rng.integers(30, SPECTRUM_LEN - 30)

    # Random peak width (sigma) — narrow to moderately broad
    sigma = rng.uniform(3, 10)

    # Peak amplitude derived from SNR: amplitude = SNR * noise_std
    amplitude = snr * NOISE_STD

    x = np.arange(SPECTRUM_LEN)
    peak = amplitude * np.exp(-0.5 * ((x - peak_channel) / sigma) ** 2)

    return noise + peak, peak_channel


def generate_noise_spectrum(rng: np.random.Generator) -> np.ndarray:
    """Return a pure-noise spectrum (label = 0)."""
    return rng.normal(0, NOISE_STD, SPECTRUM_LEN)


def simulate(
    n_samples: int = N_SAMPLES,
    pos_fraction: float = POS_FRACTION,
    snr_range: tuple[float, float] = SNR_RANGE,
    seed: int = SEED,
) -> SimulatedDataset:
    rng = np.random.default_rng(seed)

    n_positive = int(n_samples * pos_fraction)
    n_negative = n_samples - n_positive

    spectra  = np.zeros((n_samples, SPECTRUM_LEN), dtype=np.float32)
    labels   = np.zeros(n_samples, dtype=np.int64)
    snrs     = np.full(n_samples, np.nan)
    peak_pos = np.full(n_samples, -1, dtype=np.int64)

    # Positive samples
    for i in range(n_positive):
        snr = rng.uniform(*snr_range)
        spectra[i], peak_pos[i] = generate_spectrum_with_peak(rng, snr)
        labels[i] = 1
        snrs[i]   = snr

    # Negative samples
    for i in range(n_positive, n_samples):
        spectra[i] = generate_noise_spectrum(rng)

    # Shuffle
    idx = rng.permutation(n_samples)
    return SimulatedDataset(
        spectra  = spectra[idx],
        labels   = labels[idx],
        snrs     = snrs[idx],
        peak_pos = peak_pos[idx],
    )


if __name__ == "__main__":
    ds = simulate()
    print(f"Dataset: {ds.spectra.shape[0]} spectra, {SPECTRUM_LEN} channels each")
    print(f"Positive (peak): {ds.labels.sum()}  |  Negative (noise): {(ds.labels == 0).sum()}")
    print(f"SNR range for positives: {np.nanmin(ds.snrs):.1f} – {np.nanmax(ds.snrs):.1f}")
