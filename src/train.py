"""Training pipeline: K-fold CV, final training, noise robustness test."""

from pathlib import Path
import numpy as np
import hashlib

import keras
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, confusion_matrix

from model import build_model

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "student_task_adl_prepared_dataset.npz"
MODEL_OUT = BASE_DIR / "model" / "my_model.keras"

K_FOLDS = 5
THRESHOLDS = np.linspace(0.05, 0.95, 181)
FINAL_VAL_SPLIT = 0.1
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_dataset(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")
    d = np.load(path)
    X = d["X"][..., None].astype("float32")
    y = d["y"].astype("int32")
    print(f"Loaded: {path.resolve()}")
    print(f"X: {X.shape}, y: {y.shape}, labels: {np.unique(y, return_counts=True)}")
    return X, y


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    X, y = load_dataset(DATA_PATH)

    # Duplicate check
    flat = X.reshape(len(X), -1)
    hashes = [hashlib.md5(row.tobytes()).hexdigest() for row in flat]
    n_unique = len(set(hashes))
    print(f"Unique samples: {n_unique}/{len(hashes)} (duplicates: {len(hashes) - n_unique})")

    # ---- K-fold CV ----
    print("\n===== K-FOLD EVALUATION =====")
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    best_f1s, best_ts, safe_ts = [], [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(y)), y), start=1):
        X_tr = X[train_idx].astype("float32")
        y_tr = y[train_idx].astype("int32")
        X_va = X[val_idx].astype("float32")
        y_va = y[val_idx].astype("int32")

        neg = np.sum(y_tr == 0)
        pos = np.sum(y_tr == 1)
        class_weight = {0: 1.0, 1: neg / max(pos, 1)}

        model = build_model()
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="binary_crossentropy",
        )

        model.fit(
            X_tr, y_tr,
            validation_data=(X_va, y_va),
            epochs=200, batch_size=32,
            class_weight=class_weight,
            callbacks=[tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True
            )],
            verbose=0,
        )

        y_prob = model.predict(X_va, verbose=0, batch_size=128).reshape(-1)

        # Scan thresholds
        f1_list = np.array([f1_score(y_va, (y_prob >= t).astype(int)) for t in THRESHOLDS])
        t_best = float(THRESHOLDS[int(np.argmax(f1_list))])
        f1_best = float(np.max(f1_list))

        cm = confusion_matrix(y_va, (y_prob >= t_best).astype(int))

        # Safe threshold from mid-gap
        p0 = y_prob[y_va == 0]
        p1 = y_prob[y_va == 1]
        p0max = float(p0.max()) if len(p0) else float("nan")
        p1min = float(p1.min()) if len(p1) else float("nan")
        t_safe = t_best if p0max >= p1min else 0.5 * (p0max + p1min)

        best_ts.append(t_best)
        best_f1s.append(f1_best)
        safe_ts.append(t_safe)

        print(f"[Fold {fold}/{K_FOLDS}] best_t={t_best:.3f}, f1={f1_best:.4f}, "
              f"t_safe={t_safe:.4f}, p0max={p0max:.4f}, p1min={p1min:.4f}")

        tf.keras.backend.clear_session()

    best_f1s = np.array(best_f1s, dtype=float)
    final_t = float(np.median(safe_ts))

    print(f"\n=== K-Fold Summary ===")
    print(f"F1 per fold: {best_f1s}")
    print(f"m (mean F1): {float(best_f1s.mean()):.4f}")
    print(f"std: {float(best_f1s.std(ddof=1)):.4f}" if len(best_f1s) > 1 else "std: N/A")
    print(f"decision_threshold (median t_safe): {final_t:.4f}")

    # ---- Final training ----
    print("\n===== FINAL TRAINING =====")
    X_tr, X_va, y_tr, y_va = train_test_split(
        X, y, test_size=FINAL_VAL_SPLIT, random_state=RANDOM_STATE, stratify=y
    )

    neg = np.sum(y_tr == 0)
    pos = np.sum(y_tr == 1)
    class_weight_final = {0: 1.0, 1: neg / max(pos, 1)}

    final_model = build_model()
    final_model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="prec"),
            keras.metrics.Recall(name="rec"),
        ],
    )

    final_model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=200, batch_size=32,
        class_weight=class_weight_final,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        )],
        verbose=2,
    )

    final_model.save(MODEL_OUT)
    print(f"Saved: {MODEL_OUT.resolve()}")

    # ---- Noise robustness ----
    print("\n===== NOISE ROBUSTNESS =====")
    rng = np.random.default_rng(0)
    for sigma in [0.0, 0.01, 0.03, 0.05, 0.1, 0.2]:
        noise = rng.normal(0.0, sigma, size=X.shape).astype("float32")
        X_noisy = (X + noise).astype("float32")
        y_prob = final_model.predict(X_noisy, verbose=0, batch_size=128).reshape(-1)
        y_pred = (y_prob >= final_t).astype(int)
        f1 = f1_score(y, y_pred)
        print(f"sigma={sigma:.2f}: F1={f1:.4f}")

    print(f"\nDone. Use decision_threshold = {final_t:.4f} when evaluating.")


if __name__ == "__main__":
    main()
