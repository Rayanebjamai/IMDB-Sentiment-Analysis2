# Model 3 – 1D Convolutional Neural Network (CNN)
## IMDB Sentiment Analysis – Assignment 2

---

## Model Architecture

**Input:** Tokenized and padded review sequences (vocab = 20,000, max length = 200 tokens).

```
Input (200 token IDs)
  └─ Embedding(20000, 128)                   params: 2,560,000
  └─ Conv1D(128, kernel=5, same)             params: 82,048
  └─ BatchNormalization                      params: 512
  └─ MaxPooling1D(2)      → (None, 100, 128)
  └─ Conv1D(64, kernel=5, same)              params: 41,024
  └─ BatchNormalization                      params: 256
  └─ MaxPooling1D(2)      → (None, 50, 64)
  └─ Conv1D(32, kernel=3, same)              params: 6,176
  └─ GlobalMaxPooling1D   → (None, 32)
  └─ Dense(128, relu)                        params: 4,224
  └─ Dropout(0.5)
  └─ Dense(1, sigmoid)                       params: 129
```

- **Framework:** Keras / TensorFlow 2.16.2
- **Total params:** 2,694,369 (10.28 MB)
- **Trainable params:** 2,693,985
- **Non-trainable params:** 384
- **Stopped at epoch:** 7 (Early Stopping triggered)

**Why CNN for text?**
Each Conv1D filter learns to detect local n-gram patterns (e.g., "not good", "absolutely loved") regardless of position. GlobalMaxPooling picks the strongest signal across all positions.

---

## Techniques Applied

### 1. Adam Optimizer (lr=0.001, β₁=0.9, β₂=0.999)
Combines momentum and RMSProp for adaptive per-parameter learning rates.

### 2. Batch Normalization
Applied after Conv1D(128) and Conv1D(64). Normalises feature maps within each mini-batch — reduces internal covariate shift across deep convolutional layers.

### 3. Dropout (0.5)
Applied before the output layer to prevent overfitting of the Dense head.

### 4. Mini-Batch Gradient Descent (batch_size = 128)

### 5. ReduceLROnPlateau
LR halved when `val_loss` plateaus for 3 epochs. Triggered at epoch 6 (lr: 0.001 → 0.0005).

### 6. Early Stopping (patience = 5)
Stopped at epoch 7. Best weights restored from epoch 2 (val_loss = 0.3552).

---

## Hyperparameters

| Parameter       | Value         |
|-----------------|---------------|
| Vocab size      | 20,000        |
| Max seq length  | 200           |
| Embedding dim   | 128           |
| Conv filters    | 128 → 64 → 32 |
| Kernel sizes    | 5, 5, 3       |
| Dropout         | 0.5           |
| Optimizer       | Adam (lr=0.001) |
| Batch size      | 128           |
| Max epochs      | 20            |
| Epochs trained  | 7             |

---

## Test Results

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 0.8413 |
| F1-score  | 0.8563 |
| ROC-AUC   | 0.9353 |

### Per-class breakdown

|              | Precision | Recall | F1     | Support |
|--------------|-----------|--------|--------|---------|
| negative (0) | 0.9237    | 0.7418 | 0.8228 | 2463    |
| positive (1) | 0.7866    | 0.9395 | 0.8563 | 2495    |

> Note: The model has high precision on negatives (0.92) but lower recall (0.74) — it misses some negative reviews but rarely mislabels positives as negative.
