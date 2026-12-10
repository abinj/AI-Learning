# Lesson 2 — How Machine Learning Models Learn

**Level:** Beginner | **Module:** Machine learning foundations  
**Purpose:** Reference for datasets, model parameters, loss, optimization, training and inference.

## 1. Traditional programming versus machine learning

Traditional programming explicitly defines rules. Machine learning estimates model parameters from data using a learning algorithm and objective.

```text
Traditional:        Input + hand-written rules → Output
Supervised training: Features + known targets → Learning algorithm → Trained model
Inference:          New features + trained model → Prediction
```

Example: Rather than manually defining a price per square foot, learn it from historical house prices.

## 2. Dataset, features and labels

| Term | Meaning | House price example |
|---|---|---|
| Dataset | Collection of examples | Historical house sales |
| Sample | One example or record | One house sale |
| Features (X) | Inputs used for prediction | Area, bedrooms |
| Label / target (y) | Known value to predict in supervised learning | Sale price |
| Prediction (ŷ) | Model's estimated target | Estimated sale price |

In code, `X` commonly represents a matrix of samples and features, while `y` holds the associated targets.

```python
X = [[1000, 2], [1500, 3], [2000, 4]]
y = [220000, 330000, 440000]
```

Providing known targets is called **supervised learning**. Other ML approaches do not necessarily require human-provided labels.

## 3. What is a model?

A model represents a mathematical mapping from inputs to outputs. A simple linear regression model is:

`ŷ = w × x + b`

| Symbol | Meaning |
|---|---|
| x | Input feature (house area) |
| w | Weight (price contribution per square foot) |
| b | Bias/intercept (predicted value at zero input) |
| ŷ | Predicted price |

Weights and biases are **parameters**. Training estimates them; inference uses them.

Example: with `w = 220`, `b = 0` and `x = 1750`, the predicted price is `$385,000`.

For several input features, the model becomes `ŷ = w1 × x1 + w2 × x2 + ... + b`.

## 4. Error and loss functions

A loss function gives the training algorithm a numerical objective to minimize. For regression, a common objective is mean squared error (MSE):

`MSE = sum((prediction - actual)²) / number_of_samples`

```python
def mean_squared_error(actual, predicted):
    return sum((a - p) ** 2 for a, p in zip(actual, predicted)) / len(actual)
```

This educational implementation assumes nonempty, equally sized inputs.

- MSE is in squared target units; it penalizes large errors strongly.
- RMSE (root mean squared error) is `sqrt(MSE)` and has the same units as the target.
- Lower training loss means a better fit according to that objective, not necessarily better performance on unseen data.
- Different tasks use different objectives; next-token language modeling commonly uses cross-entropy.

## 5. How training works

For a typical gradient-based training algorithm:

```mermaid
flowchart TD
    I[Initialize parameters] --> F[Forward pass: predict]
    F --> L[Calculate loss]
    L --> G[Calculate gradients]
    G --> P[Optimizer updates parameters]
    P --> C{Continue training?}
    C -->|Yes| F
    C -->|No| M[Trained model]
```

### Gradient descent

A gradient measures how the loss changes with respect to a parameter. Gradient descent updates parameters in the direction opposite to the gradient:

`new_weight = old_weight - learning_rate × gradient`

The **learning rate** controls update size. A small learning rate can be slow; an appropriate rate can improve convergence; an excessively large rate can cause oscillation or divergence.

Example: for `L(w) = w²`, the gradient is `2w`. Starting at `w = 4` with learning rate `0.15`:

| Step | Weight | Loss |
|---:|---:|---:|
| 0 | 4.00 | 16.0000 |
| 1 | 2.80 | 7.8400 |
| 2 | 1.96 | 3.8416 |

The loss approaches zero. In real neural networks, the optimization landscape is more complicated and convergence to a global minimum is not guaranteed.

Libraries such as PyTorch provide automatic differentiation to calculate gradients. Not every ML algorithm uses gradient descent.

## 6. Parameters versus hyperparameters

| Parameters | Hyperparameters |
|---|---|
| Estimated during training | Configured or tuned outside ordinary parameter learning |
| Weights and biases | Learning rate |
| Learned embedding values | Batch size |
| Learned attention projection weights | Number of layers, number of epochs |

## 7. Batch, epoch and training step

| Term | Meaning |
|---|---|
| Batch | Group of samples processed together |
| Batch size | Number of samples in a batch |
| Epoch | One pass through the training dataset |
| Training step | Typically one optimizer update |

Assuming one optimizer update per batch, the final partial batch is retained, and there is no gradient accumulation:

`steps_per_epoch = ceil(dataset_size / batch_size)`

`total_steps = steps_per_epoch × epochs`

Example: 2,000 samples, batch size 100, five epochs → 20 steps per epoch → **100 total updates**.

## 8. Practical reference: Train a model with scikit-learn

Install: `python -m pip install scikit-learn`

```python
from sklearn.linear_model import LinearRegression

X = [[1000], [1500], [2000], [2500], [3000]]
y = [220000, 330000, 440000, 550000, 660000]

model = LinearRegression()
model.fit(X, y)  # Training

print("Weight:", model.coef_)
print("Bias:", model.intercept_)
print("Prediction:", model.predict([[1750]])[0])  # Inference
```

Expected output, allowing for floating-point rounding:

```text
Weight: [220.]
Bias: 0.0
Prediction: 385000.0
```

| Method or attribute | Purpose |
|---|---|
| `LinearRegression()` | Creates an estimator |
| `fit(X, y)` | Estimates parameters |
| `coef_` | Learned weights |
| `intercept_` | Learned bias |
| `predict(X)` | Performs inference |

**Important:** Ordinary scikit-learn linear regression typically solves least squares directly, rather than using the gradient descent loop above. This synthetic dataset is intentionally perfectly linear; the example does not establish real-world predictive accuracy.

## 9. Connection to large language models

| Linear regression | Typical autoregressive LLM pretraining |
|---|---|
| Numeric features | Token sequences represented numerically |
| Target house price | Target next token |
| A few weights and biases | Potentially billions of learned parameters |
| Mean squared error | Typically cross-entropy |
| Predicts a numeric value | Predicts a probability distribution over next tokens |

The architectures differ significantly, but both illustrate learning parameters through a training objective and using those parameters during inference.

## 10. Quick revision questions

1. What does a model learn during training? **Parameters that capture patterns in the data.**
2. What is the label for a spam classifier? **Whether an email is spam.**
3. What is the purpose of loss? **Provide a numerical optimization objective.**
4. Is the learning rate a parameter or hyperparameter? **Hyperparameter.**
5. What is prediction with unchanged weights called? **Inference.**
6. How many updates for 2,000 records, batch size 100, five epochs? **100**, under the assumptions above.

## 11. Practice and next steps

- [ ] Run the linear regression example.
- [ ] Add bedrooms as a second feature.
- [ ] Use synthetic records in which area and bedrooms vary independently enough to estimate both contributions.
- [ ] Inspect the two learned coefficients and predict a new example.

The main lesson: **Training finds useful parameter values; inference uses them. Training loss alone is not proof of generalization.**

**Next:** Lesson 3 — Types of machine learning (supervised, unsupervised, self-supervised and reinforcement learning), regression, classification, clustering and generation.
