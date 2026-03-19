"""
train_cnn.py — Training loop for the 1D CNN.

Handles class imbalance via a weighted loss function (equivalent to
oversampling the minority class), uses early stopping on validation AUC,
and saves the best checkpoint.

Outputs:
  - models/cnn_best.pt       best model checkpoint
  - results/cnn_results.npz  predictions and metadata for plotting
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from data.simulate import simulate
from models.cnn_model import SpectralDataset, SpectralCNN


# ── Hyperparameters ────────────────────────────────────────────────────────────
BATCH_SIZE    = 64
LR            = 1e-3
N_EPOCHS      = 50
PATIENCE      = 8       # Early stopping: stop if val AUC doesn't improve for this many epochs
WEIGHT_DECAY  = 1e-4
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

RESULTS_DIR = Path(__file__).parent.parent / "results"
MODELS_DIR  = Path(__file__).parent.parent / "models"
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def make_weighted_sampler(labels: np.ndarray) -> WeightedRandomSampler:
    """Oversample minority class to counteract class imbalance during training."""
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float32),
        num_samples=len(labels),
        replacement=True,
    )


def evaluate(model, loader, device) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return (AUC-ROC, AUC-PR, y_true, y_prob)."""
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            logits = model(X.to(device))
            probs  = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            all_probs.append(probs)
            all_labels.append(y.numpy())
    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)
    return roc_auc_score(y_true, y_prob), average_precision_score(y_true, y_prob), y_true, y_prob


def main():
    print(f"Device: {DEVICE}")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("Simulating dataset...")
    ds = simulate()

    idx = np.arange(len(ds.labels))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, stratify=ds.labels, random_state=42)
    train_idx, val_idx  = train_test_split(train_idx, test_size=0.15, stratify=ds.labels[train_idx], random_state=42)

    train_ds = SpectralDataset(ds.spectra[train_idx], ds.labels[train_idx])
    val_ds   = SpectralDataset(ds.spectra[val_idx],   ds.labels[val_idx])
    test_ds  = SpectralDataset(ds.spectra[test_idx],  ds.labels[test_idx])

    sampler      = make_weighted_sampler(ds.labels[train_idx])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    # ── Model ─────────────────────────────────────────────────────────────────
    model     = SpectralCNN(spectrum_len=256).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3, factor=0.5)

    # Class-weighted loss — complement to the sampler, provides stable gradients
    pos_weight = torch.tensor([(ds.labels == 0).sum() / (ds.labels == 1).sum()], device=DEVICE)
    criterion  = nn.CrossEntropyLoss(
        weight=torch.tensor([1.0, pos_weight.item()], device=DEVICE)
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_auc = 0.0
    patience_ctr = 0
    train_losses, val_aucs = [], []

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(y)

        epoch_loss /= len(train_ds)
        val_auc, val_pr, _, _ = evaluate(model, val_loader, DEVICE)
        scheduler.step(val_auc)

        train_losses.append(epoch_loss)
        val_aucs.append(val_auc)

        print(f"Epoch {epoch:3d} | loss {epoch_loss:.4f} | val AUC-ROC {val_auc:.3f} | val AUC-PR {val_pr:.3f}")

        # Early stopping + checkpoint
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_ctr = 0
            torch.save(model.state_dict(), MODELS_DIR / "cnn_best.pt")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"Early stopping at epoch {epoch} (best val AUC: {best_val_auc:.3f})")
                break

    # ── Test evaluation ───────────────────────────────────────────────────────
    model.load_state_dict(torch.load(MODELS_DIR / "cnn_best.pt", map_location=DEVICE))
    test_auc, test_pr, y_true, y_prob = evaluate(model, test_loader, DEVICE)

    fpr, tpr, _   = roc_curve(y_true, y_prob)
    prec, rec, _  = precision_recall_curve(y_true, y_prob)

    print(f"\nTest AUC-ROC : {test_auc:.3f}")
    print(f"Test AUC-PR  : {test_pr:.3f}")

    np.savez(
        RESULTS_DIR / "cnn_results.npz",
        y_test=y_true,
        y_prob=y_prob,
        snr_test=ds.snrs[test_idx],
        fpr=fpr,
        tpr=tpr,
        precision=prec,
        recall=rec,
        auc_roc=test_auc,
        auc_pr=test_pr,
        train_losses=np.array(train_losses),
        val_aucs=np.array(val_aucs),
    )
    print(f"Results saved to {RESULTS_DIR / 'cnn_results.npz'}")


if __name__ == "__main__":
    main()
