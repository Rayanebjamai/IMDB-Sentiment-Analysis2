# Model 2 – Deep MLP with Embedding Layer
## IMDB Sentiment Analysis – Assignment 2

---

## Model Architecture

**Input:** Tokenized and padded review sequences (vocab = 20,000, max length = 200 tokens).

```
Input (200 token IDs)
  └─ Embedding(20000, 64)            params: 1,280,000
  └─ GlobalAveragePooling1D
  └─ Dense(256)                      params: 16,640
  └─ BatchNormalization              params: 1,024
  └─ ReLU
  └─ Dropout(0.5)
  └─ Dense(128)                      params: 32,896
  └─ BatchNormalization              params: 512
  └─ ReLU
  └─ Dropout(0.4)
  └─ Dense(64, relu)                 params: 8,256
  └─ Dense(1, sigmoid)               params: 65
```

- **Framework:** Keras / TensorFlow 2.16.2
- **Total params:** 1,339,393 (5.11 MB)
- **Trainable params:** 1,338,625
- **Non-trainable params:** 768
- **Stopped at epoch:** 7 (Early Stopping triggered)

---

## Techniques Applied

### 1. Adam Optimizer (lr=0.001, β₁=0.9, β₂=0.999)
Combines momentum (1st moment) and RMSProp (2nd moment) for adaptive per-parameter learning rates.

### 2. Batch Normalization
Applied after Dense(256) and Dense(128), before activation. Normalises activations within each mini-batch — reduces internal covariate shift and stabilises training.

### 3. Dropout (0.5 and 0.4)
Randomly zeroes activations during training to prevent overfitting.

### 4. Mini-Batch Gradient Descent (batch_size = 128)

### 5. ReduceLROnPlateau
LR halved when `val_loss` plateaus for 3 epochs. Triggered at epoch 6 (lr: 0.001 → 0.0005).

### 6. Early Stopping (patience = 5)
Training stopped at epoch 7. Best weights restored from epoch 2 (val_loss = 0.3151).

---

## Hyperparameters

| Parameter       | Value   |
|-----------------|---------|
| Vocab size      | 20,000  |
| Max seq length  | 200     |
| Embedding dim   | 64      |
| Hidden units    | 256 → 128 → 64 |
| Dropout         | 0.5 / 0.4 |
| Optimizer       | Adam (lr=0.001) |
| Batch size      | 128     |
| Max epochs      | 30      |
| Epochs trained  | 7       |

---

## Test Results

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 0.8509 |
| F1-score  | 0.8417 |
| ROC-AUC   | 0.9418 |

### Per-class breakdown

|              | Precision | Recall | F1     | Support |
|--------------|-----------|--------|--------|---------|
| negative (0) | 0.8094    | 0.9156 | 0.8592 | 2463    |
| positive (1) | 0.9042    | 0.7872 | 0.8417 | 2495    |
