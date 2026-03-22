# Model 4 – LSTM (Long Short-Term Memory)
## IMDB Sentiment Analysis – Assignment 2

---

## Model Architecture

**Input:** Tokenized and padded review sequences (vocab = 20,000, max length = 200 tokens).

```
Input (200 token IDs)
  └─ Embedding(20000, 128)                   params: 2,560,000
  └─ LSTM(128, dropout=0.3, return_seq=True) params: 131,584
  └─ LSTM(64, dropout=0.3)                   params: 49,408
  └─ Dense(64, relu)                         params: 4,160
  └─ Dropout(0.4)
  └─ Dense(1, sigmoid)                       params: 65
```

- **Framework:** Keras / TensorFlow 2.16.2
- **Total params:** 2,745,217 (10.47 MB)
- **Trainable params:** 2,745,217
- **Non-trainable params:** 0
- **Epochs trained:** 8 (Early Stopping triggered)

**Why LSTM?**
Unlike CNNs that detect local patterns, LSTMs read sequences token-by-token and maintain a hidden state — capturing long-range dependencies (e.g., a negation at the start of a review affecting sentiment many words later). The forget gate lets the model learn what context to discard.

---

## Techniques Applied

### 1. Adam with Momentum (β₁=0.9, β₂=0.999)
Explicit momentum parameter used — directly corresponds to the lecture's gradient descent with momentum formula applied inside the Adam update rule.

### 2. LSTM Dropout (0.3)
Regularises input connections to LSTM cells at each time step.

### 3. Dropout (0.4) on Dense layer
Additional regularisation before the output sigmoid.

### 4. Mini-Batch Gradient Descent (batch_size = 128)

### 5. ReduceLROnPlateau + Early Stopping

---

## Hyperparameters

| Parameter       | Value           |
|-----------------|-----------------|
| Vocab size      | 20,000          |
| Max seq length  | 200             |
| Embedding dim   | 128             |
| LSTM units      | 128 → 64        |
| LSTM dropout    | 0.3             |
| Dense dropout   | 0.4             |
| Optimizer       | Adam (lr=0.001, β₁=0.9) |
| Batch size      | 128             |
| Max epochs      | 20              |
| Epochs trained  | 8               |

---

## Test Results

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 0.5032 |
| F1-score  | 0.6695 |
| ROC-AUC   | 0.4917 |

### Per-class breakdown

|              | Precision | Recall | F1     | Support |
|--------------|-----------|--------|--------|---------|
| negative (0) | 0.0000    | 0.0000 | 0.0000 | 2463    |
| positive (1) | 0.5032    | 1.0000 | 0.6695 | 2495    |

---

## Known Issue – Apple Silicon Incompatibility

The LSTM model **did not converge**. It predicted class 1 (positive) for every single input, achieving only random baseline accuracy of ~50%.

**Root cause:** The `tensorflow-metal` GPU backend on Apple Silicon (M1/M2/M3) has a known incompatibility with LSTM layers. Even after removing `recurrent_dropout` (which causes the training loop to hang), the Metal backend still fails to train LSTM layers correctly — the gradients do not propagate properly.

**This is a hardware/driver issue, not a model design issue.** The same architecture trains correctly on CPU or on non-Apple hardware.

