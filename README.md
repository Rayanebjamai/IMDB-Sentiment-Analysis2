# Model 1 – Improved MLP with Momentum & Learning Rate Decay
## IMDB Sentiment Analysis – Assignment 2

---

## Model Architecture

**Input:** 2 hand-crafted lexicon features (VADER compound score + TextBlob polarity), z-score normalised using training statistics only.

```
Input (2 features)
  └─ Dense(16)  –  He initialisation
  └─ ReLU
  └─ Dense(1)
  └─ Sigmoid  →  P(positive)
```

- **Type:** Multi-Layer Perceptron — custom NumPy implementation (same style as Assignment 1)
- **Hidden units:** 16
- **Total parameters:** ~65

---

## Techniques Applied

### 1. Gradient Descent with Momentum (β = 0.9)
Instead of updating weights directly with the raw gradient, a velocity vector accumulates an exponentially weighted moving average of past gradients:

```
V_dW = β · V_dW + (1 − β) · dW
W    = W − α · V_dW
```

Dampens oscillations and accelerates progress in consistent gradient directions.

### 2. Learning Rate Decay
The learning rate is reduced each epoch:

```
α = α₀ / (1 + decay_rate × epoch)
```

With `α₀ = 0.1` and `decay_rate = 0.01`. Large steps early, small steps later.

### 3. Mini-Batch Gradient Descent (batch_size = 64)
Training data is shuffled and split into mini-batches of 64 each epoch.

---

## Hyperparameters

| Parameter        | Value |
|------------------|-------|
| Hidden units     | 16    |
| Epochs           | 300   |
| Initial LR (α₀)  | 0.1   |
| Momentum (β)     | 0.9   |
| LR decay rate    | 0.01  |
| Batch size       | 64    |
| Weight init      | He    |
| Seed             | 42    |

---

## Test Results

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 0.7632 |
| Precision | 0.7628 |
| Recall    | 0.7683 |
| F1-score  | 0.7656 |
| ROC-AUC   | 0.8471 |

### Per-class breakdown

|              | Precision | Recall | F1     | Support |
|--------------|-----------|--------|--------|---------|
| negative (0) | 0.7636    | 0.7580 | 0.7608 | 2463    |
| positive (1) | 0.7628    | 0.7683 | 0.7656 | 2495    |

> Accuracy is bounded by having only 2 input features (VADER + TextBlob). The purpose of this model is to show optimization improvements over the Assignment 1 baseline on the same feature set.
