"""Cross-validation F1 estimation with per-sample z-score normalization.

Lighter, experimental variant of the main training pipeline.
"""

from pathlib import Path
import numpy as np

import keras
from keras import layers
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "student_task_adl_prepared_dataset.npz"

N_SPLITS = 5
SEED = 42
THRESHOLDS = np.linspace(0.05, 0.95, 181)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def per_sample_zscore(X, eps=1e-6):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / (sd + eps)


def build_model():
    return keras.Sequential([
        layers.Input(shape=(1400, 1)),
        layers.Conv1D(16, 7, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(32, 5, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Flatten(),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid", name="cv_analysis_output"),
    ])


def best_threshold_by_f1(y_true, y_prob):
    f1s = np.array([f1_score(y_true, (y_prob >= t).astype(int)) for t in THRESHOLDS])
    idx = int(np.argmax(f1s))
    return float(THRESHOLDS[idx]), float(f1s[idx])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH.resolve()}")

    d = np.load(DATA_PATH)
    X = d["X"][..., None].astype("float32")
    y = d["y"].astype("int32")

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    fold_best_f1, fold_best_t = [], []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        X_tr = per_sample_zscore(X_tr)
        X_va = per_sample_zscore(X_va)

        neg = np.sum(y_tr == 0)
        pos = np.sum(y_tr == 1)
        class_weight = {0: 1.0, 1: neg / max(pos, 1)}

        model = build_model()
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")

        model.fit(
            X_tr, y_tr,
            validation_data=(X_va, y_va),
            epochs=100, batch_size=32,
            class_weight=class_weight,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            )],
            verbose=0,
        )

        y_prob = model.predict(X_va, verbose=0).reshape(-1)
        t_best, f1_best = best_threshold_by_f1(y_va, y_prob)

        fold_best_t.append(t_best)
        fold_best_f1.append(f1_best)
        print(f"[Fold {fold}] best_t={t_best:.3f}  best_F1={f1_best:.4f}")

    fold_best_f1 = np.array(fold_best_f1, dtype=float)
    fold_best_t = np.array(fold_best_t, dtype=float)

    m = float(fold_best_f1.mean())
    std = float(fold_best_f1.std(ddof=1))
    t_rec = float(np.median(fold_best_t))
    r = min(max(0.05, 2.0 * std), 0.075)

    lo, hi = m - r, m + r
    print(f"\n===== CV Summary =====")
    print(f"m (Expected F1): {m:.4f}")
    print(f"r (Margin):      {r:.4f}")
    print(f"Interval:        [{lo:.4f}, {hi:.4f}]")
    print(f"Recommended threshold: {t_rec:.3f}")


if __name__ == "__main__":
    main()
