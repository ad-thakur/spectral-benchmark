"""
train_gbt.py — Train and evaluate a Gradient Boosted Tree classifier on engineered features.

Outputs:
  - models/gbt.pkl          saved model
  - results/gbt_results.npz  predictions and metadata for plotting
"""

import numpy as np
import pickle
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    average_precision_score,
)
from sklearn.pipeline import Pipeline

import sys
sys.path.append(str(Path(__file__).parent.parent))
from data.simulate import simulate
from features.features import extract_features, FEATURE_NAMES


RESULTS_DIR = Path(__file__).parent.parent / "results"
MODELS_DIR  = Path(__file__).parent.parent / "models"
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def main():
    # ── Data ──────────────────────────────────────────────────────────────────
    print("Simulating dataset...")
    ds = simulate()

    print("Extracting features...")
    X = extract_features(ds.spectra)
    y = ds.labels

    X_train, X_test, y_train, y_test, snr_train, snr_test = train_test_split(
        X, y, ds.snrs,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    # StandardScaler is not strictly needed for GBT but keeps the pipeline
    # consistent with how we'd deploy this alongside the CNN results.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("gbt", GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=10,
            random_state=42,
        )),
    ])

    # Cross-validation on training set to estimate generalisation
    print("Running 5-fold cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"  CV AUC-ROC: {cv_aucs.mean():.3f} ± {cv_aucs.std():.3f}")

    # Final fit on full training set
    print("Fitting on full training set...")
    pipeline.fit(X_train, y_train)

    # ── Evaluation on held-out test set ───────────────────────────────────────
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    auc_roc = roc_auc_score(y_test, y_prob)
    auc_pr  = average_precision_score(y_test, y_prob)

    print(f"\nTest AUC-ROC : {auc_roc:.3f}")
    print(f"Test AUC-PR  : {auc_pr:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["noise", "peak"]))

    # ── Feature importance ────────────────────────────────────────────────────
    importances = pipeline.named_steps["gbt"].feature_importances_
    ranked = sorted(zip(FEATURE_NAMES, importances), key=lambda x: -x[1])
    print("\nTop 5 features:")
    for name, imp in ranked[:5]:
        print(f"  {name:<25} {imp:.4f}")

    # ── Save results for plotting ─────────────────────────────────────────────
    fpr, tpr, roc_thresh  = roc_curve(y_test, y_prob)
    prec, rec, pr_thresh  = precision_recall_curve(y_test, y_prob)

    np.savez(
        RESULTS_DIR / "gbt_results.npz",
        y_test=y_test,
        y_prob=y_prob,
        snr_test=snr_test,
        fpr=fpr,
        tpr=tpr,
        precision=prec,
        recall=rec,
        auc_roc=auc_roc,
        auc_pr=auc_pr,
        feature_names=np.array(FEATURE_NAMES),
        importances=importances,
    )

    with open(MODELS_DIR / "gbt.pkl", "wb") as f:
        pickle.dump(pipeline, f)

    print(f"\nResults saved to {RESULTS_DIR / 'gbt_results.npz'}")
    print(f"Model saved to  {MODELS_DIR / 'gbt.pkl'}")


if __name__ == "__main__":
    main()
