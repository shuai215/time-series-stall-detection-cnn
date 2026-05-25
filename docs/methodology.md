# Methodology Notes

## Problem

Binary time-series classification: 548 samples, each with 1400 time steps from a single pressure signal. Classify each window as **stable** or **stall** in an axial compressor.

## Model Design

### Why Conv1D?

With 1400 features and only 548 samples, fully connected layers would overfit heavily. 1D convolutions extract local temporal patterns with far fewer parameters.

### Architecture Choices

| Layer | Purpose |
|---|---|
| **Layer Normalization** | Align waveform scale/shape differences across samples, stabilize training |
| **Max Pooling** | Reduce computation, increase receptive field, improve feature robustness |
| **Progressive filters** (16 -> 32 -> 64) | Coarse patterns first, fine-grained patterns deeper |
| **Decreasing kernels** (9 -> 7 -> 5) | Larger context early, detail later |
| **Global Average Pooling** | Task cares about *whether* a pattern occurs, not *where*. Less overfitting than Flatten |
| **Dropout (0.3)** | Regularization |
| **Class-weighted loss** | Handle 5:1 class imbalance; prevent trivial "all negative" predictions |
| **Early Stopping** | Prevent overfitting, restore best weights |

## Performance Estimation

- **5-fold stratified CV**: F1 = 1.0 on clean data
- **Gaussian noise test** (sigma=0.2): F1 drops to ~0.93
- **Conservative claim**: m = 0.95, r = 0.05 (interval [0.90, 1.00])

The noise robustness test reveals that while the model performs perfectly on clean data, its decision boundary has limited margin against perturbations. The conservative interval accounts for this.

## Files

- `train.py` — full pipeline: CV, final training, noise test
- `evaluate.py` — inference on held-out evaluation set
- `cv_analysis.py` — lighter CV variant with per-sample z-score normalization
