"""
plot_results.py — Generate all comparison figures for the GBT vs CNN benchmark.

Figures produced:
  1. Example spectra        — positive and negative samples at various SNRs
  2. ROC curves             — GBT vs CNN on held-out test set
  3. Precision-Recall curves
  4. AUC-ROC vs SNR         — the scientifically interesting comparison:
                              where does each model break down?
  5. GBT feature importance
  6. CNN training curve

Run after both train_gbt.py and train_cnn.py have completed.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))
from data.simulate import simulate

RESULTS_DIR = Path(__file__).parent / "results"
FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ── 1. Example spectra ────────────────────────────────────────────────────────
def plot_example_spectra():
    ds = simulate(n_samples=500, seed=0)
    pos_idx = np.where(ds.labels == 1)[0]
    neg_idx = np.where(ds.labels == 0)[0]

    # Pick examples spanning low, mid, high SNR
    snrs = ds.snrs[pos_idx]
    low_i  = pos_idx[np.argmin(np.abs(snrs - 1.5))]
    mid_i  = pos_idx[np.argmin(np.abs(snrs - 4.0))]
    high_i = pos_idx[np.argmin(np.abs(snrs - 7.0))]

    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    examples = [
        (neg_idx[0],  "Noise only (label=0)",    "steelblue"),
        (low_i,       f"Peak, SNR≈{ds.snrs[low_i]:.1f}  (hard)",   "darkorange"),
        (mid_i,       f"Peak, SNR≈{ds.snrs[mid_i]:.1f}  (medium)", "darkorange"),
        (high_i,      f"Peak, SNR≈{ds.snrs[high_i]:.1f}  (easy)",  "darkorange"),
    ]
    for ax, (idx, title, color) in zip(axes, examples):
        ax.plot(ds.spectra[idx], color=color, lw=0.8, alpha=0.9)
        ax.set_ylabel("Intensity", fontsize=9)
        ax.set_title(title, fontsize=10)

    axes[-1].set_xlabel("Channel")
    fig.suptitle("Example Synthetic Spectra", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "example_spectra.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved: example_spectra.png")


# ── 2 & 3. ROC and PR curves ─────────────────────────────────────────────────
def plot_roc_pr():
    gbt = np.load(RESULTS_DIR / "gbt_results.npz")
    cnn = np.load(RESULTS_DIR / "cnn_results.npz")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    # ROC
    ax1.plot(gbt["fpr"], gbt["tpr"], label=f'GBT  (AUC={gbt["auc_roc"]:.3f})', lw=2, color="steelblue")
    ax1.plot(cnn["fpr"], cnn["tpr"], label=f'CNN  (AUC={cnn["auc_roc"]:.3f})', lw=2, color="darkorange")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curve")
    ax1.legend()

    # PR
    ax2.plot(gbt["recall"], gbt["precision"], label=f'GBT  (AP={gbt["auc_pr"]:.3f})', lw=2, color="steelblue")
    ax2.plot(cnn["recall"], cnn["precision"], label=f'CNN  (AP={cnn["auc_pr"]:.3f})', lw=2, color="darkorange")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision-Recall Curve")
    ax2.legend()

    fig.suptitle("GBT vs 1D CNN — Test Set Performance", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_pr_curves.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved: roc_pr_curves.png")


# ── 4. AUC-ROC vs SNR ────────────────────────────────────────────────────────
def plot_auc_vs_snr():
    """
    The scientifically interesting figure: bin positive test examples by SNR,
    compute AUC in each bin, and show where each model's performance degrades.
    """
    gbt = np.load(RESULTS_DIR / "gbt_results.npz")
    cnn = np.load(RESULTS_DIR / "cnn_results.npz")

    snr_bins = np.linspace(1, 8, 8)
    bin_centres = 0.5 * (snr_bins[:-1] + snr_bins[1:])

    def auc_per_snr_bin(data):
        snrs   = data["snr_test"]
        y_true = data["y_test"]
        y_prob = data["y_prob"]
        aucs   = []
        for lo, hi in zip(snr_bins[:-1], snr_bins[1:]):
            # Include all negatives + positives in this SNR bin
            mask = (y_true == 0) | ((snrs >= lo) & (snrs < hi) & (y_true == 1))
            if mask.sum() < 10 or y_true[mask].sum() == 0:
                aucs.append(np.nan)
            else:
                aucs.append(roc_auc_score_safe(y_true[mask], y_prob[mask]))
        return np.array(aucs)

    def roc_auc_score_safe(y, p):
        from sklearn.metrics import roc_auc_score
        try:
            return roc_auc_score(y, p)
        except Exception:
            return np.nan

    gbt_aucs = auc_per_snr_bin(gbt)
    cnn_aucs = auc_per_snr_bin(cnn)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(bin_centres, gbt_aucs, "o-", label="GBT", color="steelblue",   lw=2, ms=7)
    ax.plot(bin_centres, cnn_aucs, "s-", label="CNN", color="darkorange",  lw=2, ms=7)
    ax.axhline(0.5, ls="--", color="grey", lw=1, label="Random")
    ax.set_xlabel("Signal-to-Noise Ratio (SNR)")
    ax.set_ylabel("AUC-ROC")
    ax.set_title("Detection Performance vs SNR", fontweight="bold")
    ax.set_ylim(0.4, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "auc_vs_snr.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved: auc_vs_snr.png")


# ── 5. GBT Feature importance ─────────────────────────────────────────────────
def plot_feature_importance():
    gbt = np.load(RESULTS_DIR / "gbt_results.npz", allow_pickle=True)
    names = gbt["feature_names"]
    imps  = gbt["importances"]
    order = np.argsort(imps)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(names[order], imps[order], color="steelblue", edgecolor="white")
    ax.set_xlabel("Feature Importance (mean decrease in impurity)")
    ax.set_title("GBT Feature Importance", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved: feature_importance.png")


# ── 6. CNN training curve ─────────────────────────────────────────────────────
def plot_training_curve():
    cnn = np.load(RESULTS_DIR / "cnn_results.npz")
    epochs = np.arange(1, len(cnn["train_losses"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(epochs, cnn["train_losses"], color="darkorange", lw=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.set_title("CNN Training Loss")

    ax2.plot(epochs, cnn["val_aucs"], color="darkorange", lw=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation AUC-ROC")
    ax2.set_title("CNN Validation AUC-ROC")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "cnn_training_curve.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved: cnn_training_curve.png")


if __name__ == "__main__":
    plot_example_spectra()
    plot_roc_pr()
    plot_auc_vs_snr()
    plot_feature_importance()
    plot_training_curve()
    print(f"\nAll figures saved to {FIGURES_DIR}")
