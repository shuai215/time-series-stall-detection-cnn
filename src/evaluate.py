"""Evaluate the saved model on the held-out evaluation dataset."""

from pathlib import Path
import numpy as np
import keras
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "SS_864.keras"
EVAL_PATH = BASE_DIR / "data" / "student_task_adl_evaluation_dataset.npz"

# Decision threshold determined during training (median t_safe across folds)
DECISION_THRESHOLD = 0.5040087779052556


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH.resolve()}")
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"Eval dataset not found: {EVAL_PATH.resolve()}")

    model = keras.models.load_model(MODEL_PATH, compile=False)
    print(f"Model loaded: {MODEL_PATH.resolve()}")
    model.summary()

    d_eval = np.load(EVAL_PATH)
    X_eval = d_eval["X"][..., None].astype("float32")
    y_eval = d_eval["y"].astype("int32").reshape(-1)

    print(f"Eval samples: {X_eval.shape[0]}, labels: {np.unique(y_eval, return_counts=True)}")

    y_prob = model.predict(X_eval, batch_size=128, verbose=0).reshape(-1)
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)

    cm = confusion_matrix(y_eval, y_pred)
    prec = precision_score(y_eval, y_pred, zero_division=0)
    rec = recall_score(y_eval, y_pred, zero_division=0)
    f1 = f1_score(y_eval, y_pred, zero_division=0)

    print(f"\n===== Evaluation (threshold={DECISION_THRESHOLD}) =====")
    print(f"Confusion Matrix:\n{cm}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")

    # Separation check
    p0 = y_prob[y_eval == 0]
    p1 = y_prob[y_eval == 1]
    print(f"\nSeparation: p0.max={float(p0.max()):.4f}, p1.min={float(p1.min()):.4f}, "
          f"gap={float(p1.min() - p0.max()):.4f}")


if __name__ == "__main__":
    main()
