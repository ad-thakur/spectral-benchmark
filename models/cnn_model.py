"""
cnn_model.py — PyTorch Dataset and 1D CNN for spectral peak detection.

Architecture: three conv blocks (Conv1d → BatchNorm → ReLU → MaxPool),
followed by a global average pool and a linear classification head.
Motivated by the 1D nature of spectra — spatial translation invariance
across channels is the right inductive bias here.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class SpectralDataset(Dataset):
    """Wraps simulated spectra as a PyTorch Dataset."""

    def __init__(self, spectra: np.ndarray, labels: np.ndarray):
        # CNN expects shape (batch, channels, length) — add channel dim here
        self.X = torch.tensor(spectra[:, None, :], dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class SpectralCNN(nn.Module):
    """
    1D CNN for binary classification of spectral data.

    Input:  (batch, 1, L)  — single-channel spectrum of length L
    Output: (batch, 2)     — logits for [noise, peak]
    """

    def __init__(self, spectrum_len: int = 256, dropout: float = 0.3):
        super().__init__()

        self.encoder = nn.Sequential(
            # Block 1 — broad receptive field to capture wide peaks
            nn.Conv1d(1, 16, kernel_size=15, padding=7),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),                      # L → L/2

            # Block 2 — intermediate scale features
            nn.Conv1d(16, 32, kernel_size=9, padding=4),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),                      # L/2 → L/4

            # Block 3 — fine-scale features
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),                      # L/4 → L/8
        )

        # Global average pooling collapses the spatial dimension entirely —
        # makes the model invariant to peak position, which is exactly right here.
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.global_pool(x)
        return self.classifier(x)
