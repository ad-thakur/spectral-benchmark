# Spectral Signal Detection Benchmark: GBT vs 1D CNN

A benchmark comparing gradient boosted trees (GBT) and a 1D convolutional neural network (CNN) for detecting spectral emission peaks in noisy 1D data — motivated by signal detection challenges encountered in large-scale astrophysical surveys.

## Motivation

Detecting faint spectral emission lines in survey data is a core challenge in radio and submillimetre astronomy. Classical approaches rely on hand-engineered features (peak prominence, local noise statistics, shape descriptors) fed into a classifier. This project asks: can a 1D CNN operating on raw spectra match or exceed that performance — particularly at low signal-to-noise ratios where the problem is hardest?

## Dataset

Synthetic spectra are generated at varying SNR (1–8) with Gaussian peaks embedded in Gaussian noise, mimicking real survey conditions:
- 5000 spectra, 256 channels each
- ~30% positive class (peak present) — realistic class imbalance
- SNR drawn uniformly per positive sample

## Models

**GBT (scikit-learn):** Trained on 16 hand-engineered features including peak prominence, local noise statistics, smoothed residuals, and kurtosis. Hyperparameters tuned via 5-fold stratified cross-validation.

**1D CNN (PyTorch):** Three convolutional blocks with batch normalisation and max pooling, followed by global average pooling and a linear head. Class imbalance handled via weighted random sampling and a class-weighted loss. Early stopping on validation AUC-ROC.

## Key Result

Both models perform comparably at high SNR. At low SNR (< 3), [fill in after running]. The AUC-vs-SNR curve (see `figures/auc_vs_snr.png`) is the primary result of interest.

## Reproducing Results

```bash
pip install numpy scipy scikit-learn torch matplotlib

# Generate results
python models/train_gbt.py
python models/train_cnn.py

# Generate figures
python plot_results.py
```

## Project Structure

```
spectral_benchmark/
├── data/
│   └── simulate.py          # Synthetic dataset generator
├── features/
│   └── features.py          # Hand-engineered features for GBT
├── models/
│   ├── cnn_model.py         # PyTorch Dataset + 1D CNN architecture
│   ├── train_gbt.py         # GBT training and evaluation
│   └── train_cnn.py         # CNN training loop with early stopping
├── results/                 # Saved predictions (generated)
├── figures/                 # Saved plots (generated)
├── plot_results.py          # All comparison figures
└── README.md
```

## Discussion

The GBT benefits from domain-informed features that encode physical intuition about what a spectral peak looks like. The CNN has no such prior — it must learn these representations from data. With 5000 training samples, this is a constrained regime for a neural network, which makes the comparison a meaningful test of data efficiency as much as model capacity.
