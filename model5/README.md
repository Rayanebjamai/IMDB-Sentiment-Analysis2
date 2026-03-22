# Model 5 – Bidirectional GRU
## IMDB Sentiment Analysis – Assignment 2

---

## Model Architecture

**Input:** Tokenized and padded review sequences (vocab = 20,000, max length = 200 tokens).

```
Input (200 token IDs)
  └─ Embedding(20000, 128)                          params: 2,560,000
  └─ Bidirectional(GRU(64, dropout=0.3))            params: 74,496
       → forward GRU(64) + backward GRU(64) = 128 units output
  └─ Bidirectional(GRU(32, dropout=0.3))            params: 31,104
       → forward GRU(32) + backward GRU(32) = 64 units output
  └─ Dense(64, relu)                                params: 4,160
  └─ BatchNormalization                             params: 256
  └─ Dropout(0.5)
  └─ Dense(1, sigmoid)                              params: 65
```

- **Framework:** Keras / TensorFlow 2.16.2
- **Total params:** 2,670,081 (10.19 MB)
- **Trainable params:** 2,669,953
- **Non-trainable params:** 128
- **Stopped at epoch:** 6 (Early Stopping triggered)

**Why Bidirectional GRU?**
A standard GRU reads left-to-right only. The Bidirectional wrapper runs two GRUs in parallel (one forward, one backward) and concatenates their outputs — so every token position has context from both past and future tokens. GRU is lighter than LSTM (2 gates vs 3) so it trains faster while achieving similar performance.

---

## Techniques Applied

### 1. Adam Optimizer (lr=0.001, β₁=0.9, β₂=0.999)
Combines momentum and RMSProp for adaptive per-parameter learning rates.

### 2. Batch Normalization (after Dense(64))
Normalises the Dense layer output before Dropout. Stabilises gradient flow through the recurrent layers.

### 3. GRU Dropout (0.3)
Regularises input-to-hidden connections at each time step.

### 4. Dropout (0.5)
Applied after BatchNorm, before the output sigmoid.

### 5. Mini-Batch Gradient Descent (batch_size = 128)

### 6. ReduceLROnPlateau
LR halved when `val_loss` plateaus for 3 epochs. Triggered at epoch 5 (lr: 0.001 → 0.0005).

### 7. Early Stopping (patience = 5)
Stopped at epoch 6. Best weights restored from epoch 4 (val_accuracy = 0.8719).

> Note: `recurrent_dropout` was removed due to Apple Silicon (M1) `tensorflow-metal` incompatibility — it causes training to hang indefinitely.

---

## Hyperparameters

| Parameter       | Value           |
|-----------------|-----------------|
| Vocab size      | 20,000          |
| Max seq length  | 200             |
| Embedding dim   | 128             |
| GRU units       | 64 → 32 (each direction) |
| GRU dropout     | 0.3             |
| Dense dropout   | 0.5             |
| Optimizer       | Adam (lr=0.001) |
| Batch size      | 128             |
| Max epochs      | 20              |
| Epochs trained  | 6               |

---

## Test Results

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 0.8497 |
| F1-score  | 0.8565 |
| ROC-AUC   | 0.9280 |

### Per-class breakdown

|              | Precision | Recall | F1     | Support |
|--------------|-----------|--------|--------|---------|
| negative (0) | 0.8798    | 0.8080 | 0.8423 | 2463    |
| positive (1) | 0.8246    | 0.8910 | 0.8565 | 2495    |
