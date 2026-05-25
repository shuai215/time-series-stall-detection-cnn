# Axial Compressor Stall Detection

Binary time-series classification for axial compressor stability: **stall** vs **stable**, using a 1D convolutional neural network.

Course project for *Applied Deep Learning in Engineering* (TU Berlin, Winter 2025).

## Approach

- **Model**: Conv1D with Layer Normalization, MaxPooling, Global Average Pooling, and Dropout
- **Handling imbalance**: class-weighted binary cross-entropy (~5:1 stable:stall ratio)
- **Threshold selection**: per-fold F1-optimal threshold, final threshold via median of safe mid-gap thresholds
- **Robustness**: additive Gaussian noise testing (sigma 0.0–0.2)

## Structure

```
├── src/
│   ├── model.py         # Model architecture
│   ├── train.py         # Training pipeline (K-fold CV + final training)
│   ├── evaluate.py      # Evaluation on held-out test set
│   └── cv_analysis.py   # Cross-validation F1 estimation
├── model/
│   └── SS_864.keras     # Trained model
├── docs/
│   ├── architecture.pdf # Model architecture diagram
│   └── methodology.md   # Methodology notes
└── data/                # (not tracked — instructor-provided dataset)
```

## Setup

```bash
pip install -r requirements.txt
```

Place the instructor-provided dataset in `data/`:
- `student_task_adl_prepared_dataset.npz`
- `student_task_adl_evaluation_dataset.npz`

## Usage

```bash
# Train and save model
python src/train.py

# Evaluate saved model on test set
python src/evaluate.py

# Cross-validation F1 analysis
python src/cv_analysis.py
```
