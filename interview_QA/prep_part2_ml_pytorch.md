# Interview Prep, Part 2: Machine Learning, scikit-learn, PyTorch

Part 1 covers Python data structures, NumPy, pandas, and Matplotlib.

Each section gives the **questions interviewers most often ask**, with model answers, followed by **exercises** and full solutions.

---

## Table of Contents

1. [Foundations: bias, variance, generalization](#1-foundations-bias-variance-generalization)
2. [Evaluation and metrics](#2-evaluation-and-metrics)
3. [Data preparation and feature engineering](#3-data-preparation-and-feature-engineering)
4. [Linear regression](#4-linear-regression)
5. [Logistic regression](#5-logistic-regression)
6. [Decision trees](#6-decision-trees)
7. [Random forests and gradient boosting](#7-random-forests-and-gradient-boosting)
8. [k-Nearest Neighbors](#8-k-nearest-neighbors)
9. [Support vector machines](#9-support-vector-machines)
10. [Naive Bayes](#10-naive-bayes)
11. [Clustering: k-means](#11-clustering-k-means)
12. [Dimensionality reduction: PCA](#12-dimensionality-reduction-pca)
13. [Hyperparameter tuning and cross-validation](#13-hyperparameter-tuning-and-cross-validation)
14. [Deep learning fundamentals](#14-deep-learning-fundamentals)
15. [PyTorch in practice](#15-pytorch-in-practice)
16. [Case studies and scenario questions](#16-case-studies-and-scenario-questions)
17. [Coding round: implement from scratch](#17-coding-round-implement-from-scratch)

---

## 1. Foundations: Bias, Variance, Generalization

### Core concepts
- **Training error** measures fit on seen data. **Generalization error** measures performance on unseen data.
- **Bias**: error from wrong assumptions. High bias means underfitting.
- **Variance**: error from sensitivity to the training sample. High variance means overfitting.
- **Irreducible noise** is the error no model can remove.
- Typical split: train / validation / test. Tune on validation, report once on test.

### Q&A

**Q1. Explain bias-variance trade-off.**
Simple models have high bias and low variance. Complex models have low bias and high variance. The goal is the complexity that minimizes total expected error, which is bias² + variance + noise.

**Q2. How do you detect overfitting and underfitting?**
Overfitting: training score is high and validation score is much lower. Underfitting: both scores are low. Plot learning curves: train and validation error against training size or epochs.

**Q3. What fixes overfitting?**
More data, fewer features, simpler model, regularization (L1, L2, dropout), early stopping, pruning trees, data augmentation, ensembling, and cross-validation for better selection.

**Q4. What fixes underfitting?**
More expressive model, more or better features, less regularization, longer training.

**Q5. What is data leakage? Give examples.**
Information from outside the training data gets into the model. Examples:
- Scaling or imputing with statistics from the full dataset before splitting.
- Using a feature created after the event being predicted, such as "refund issued" to predict "will churn".
- Random splits on time-series data, which let future information predict the past.
- Target encoding computed on all rows, including the row itself.

**Q6. Why do we need a separate test set if we have a validation set?**
Repeated tuning on the validation set makes it effectively part of training. The test set gives an unbiased estimate of final performance.

**Q7. What is the curse of dimensionality?**
As features grow, data becomes sparse, distances lose meaning, and you need exponentially more data to cover the space. Affects KNN and kernel methods most.

**Q8. What is the difference between parametric and non-parametric models?**
Parametric models have a fixed number of parameters (linear regression). Non-parametric models grow with the data (KNN, decision trees without a depth limit).

**Q9. Generative vs discriminative models?**
Discriminative models learn P(y|x), like logistic regression. Generative models learn P(x|y) and P(y), like Naive Bayes, and can generate samples.

**Q10. What is the No Free Lunch theorem in practice?**
No single algorithm is best for every problem. Always compare models on your data with proper validation.

---

## 2. Evaluation and Metrics

### Core concepts
- **Confusion matrix** cells: TP, FP, TN, FN.
- Precision = TP/(TP+FP). Recall = TP/(TP+FN). F1 = harmonic mean.
- Threshold-dependent metrics (accuracy, precision, recall, F1) need a chosen threshold. **ROC-AUC** and **PR-AUC** summarize across thresholds.
- Multi-class: **macro** averages each class equally. **micro** pools all decisions. **weighted** averages by class support.
- Regression: MAE, MSE, RMSE, R², MAPE.

### Q&A

**Q1. Precision vs recall. Which do you optimize for in spam filtering? Cancer screening? Fraud?**
Spam: precision matters, since blocking real email is costly. Cancer screening: recall matters, since missing a case is costly. Fraud: usually recall for catching fraud, balanced against review cost, so the answer depends on the review budget.

**Q2. Why can accuracy be misleading?**
With 99% negatives, predicting always negative gives 99% accuracy and zero recall.

**Q3. ROC-AUC vs PR-AUC?**
ROC-AUC measures ranking across thresholds and is insensitive to class balance. PR-AUC focuses on the positive class and is more informative under heavy imbalance.

**Q4. What does ROC-AUC mean intuitively?**
The probability that a random positive gets a higher score than a random negative.

**Q5. How do you choose a classification threshold?**
Use the business cost of each error type, or maximize F1 on validation data, or use a target precision or recall. Don't default to 0.5 without thinking.

**Q6. What is calibration?**
Whether predicted probabilities match observed frequencies. A calibrated model that says 0.8 should be right about 80% of the time. Check with reliability plots, and fix with Platt scaling or isotonic regression.

**Q7. What is log loss?**
Penalizes confident wrong predictions heavily. Sensitive to calibration, unlike ROC-AUC.

**Q8. How do you evaluate multi-class classification?**
Confusion matrix, per-class precision and recall, and macro or weighted F1 depending on whether all classes matter equally.

**Q9. R² can be negative. Why?**
R² = 1 − SS_res/SS_tot. A model that is worse than predicting the mean has SS_res greater than SS_tot, which gives a negative value.

**Q10. When would you prefer MAE over RMSE?**
When outliers should not dominate the error. RMSE penalizes large errors more.

### Exercises

**E1. Implement precision, recall, F1, and ROC-AUC from scratch.**

<details><summary>Solution</summary>

```python
import numpy as np
from scipy.stats import rankdata

def binary_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = np.sum((y == 1) & (p == 1))
    fp = np.sum((y == 0) & (p == 1))
    fn = np.sum((y == 1) & (p == 0))
    tn = np.sum((y == 0) & (p == 0))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1)

def roc_auc_from_scores(y, s):
    # Mann-Whitney U formulation: P(score_pos > score_neg)
    y, s = np.asarray(y), np.asarray(s)
    r = rankdata(s)                       # average ranks handle ties
    n_pos = np.sum(y == 1)
    n_neg = len(y) - n_pos
    return (r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

y = np.array([0, 0, 1, 1, 0, 1])
s = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.9])
binary_metrics(y, (s > 0.5).astype(int))
roc_auc_from_scores(y, s)    # 0.888...
```
Cross-check: `sklearn.metrics.roc_auc_score(y, s)` gives the same value.
</details>

**E2. Show that a 99%-accurate fraud model can be useless.** Build an imbalanced dataset with 1% positives and a model that always predicts negative. Compute accuracy, recall, and PR-AUC.

<details><summary>Solution</summary>

```python
import numpy as np
from sklearn.metrics import accuracy_score, recall_score, average_precision_score

rng = np.random.default_rng(0)
y = (rng.random(10000) < 0.01).astype(int)
pred = np.zeros_like(y)
scores = rng.random(10000)            # a random scorer

print("accuracy:", accuracy_score(y, pred))     # about 0.99
print("recall  :", recall_score(y, pred))       # 0.0
print("PR-AUC  :", average_precision_score(y, scores))  # about the positive rate, 0.01
```
The random scorer's PR-AUC is roughly the base rate, which is a useful baseline for imbalanced problems.
</details>

**E3. Choose the threshold that maximizes F1 on validation data.**

<details><summary>Solution</summary>

```python
from sklearn.metrics import precision_recall_curve

def best_f1_threshold(y_val, p_val):
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = np.argmax(f1[:-1])          # last precision/recall entry has no threshold
    return thr[i], f1[i]
```
Choose the threshold on validation data, then apply it unchanged to test data.
</details>

---

## 3. Data Preparation and Feature Engineering

### Q&A

**Q1. Why scale features? Which models need it?**
Distance-based and gradient-based models need it: KNN, SVM, k-means, PCA, linear and logistic regression with regularization, neural networks. Tree-based models do not, because splits depend on ordering.

**Q2. Standardization vs normalization?**
Standardization: (x − mean) / std, giving mean 0 and std 1. Normalization (min-max): scales to [0,1]. Standardization is more robust to outliers in the sense that it does not compress all data into a fixed range.

**Q3. How do you encode categorical features?**
- One-hot: nominal categories with low cardinality.
- Ordinal: ordered categories.
- Target encoding: high cardinality, but risky. Must be computed out-of-fold to avoid leakage.
- Hashing: very high cardinality.

**Q4. What is the dummy variable trap?**
One-hot columns sum to 1, which creates perfect multicollinearity with an intercept in linear models. Drop one level with `drop="first"`.

**Q5. How do you handle missing values?**
Understand why they are missing (MCAR, MAR, MNAR). Impute with median or mode, add a missing-indicator column, or use model-based imputation. Trees can handle NaN natively in some libraries.

**Q6. What is feature importance and what are its pitfalls?**
Impurity-based importance in trees is biased toward high-cardinality features. Permutation importance on held-out data is more reliable. Correlated features split importance between them.

**Q7. What is multicollinearity and why does it matter?**
Highly correlated features make coefficients unstable and hard to interpret. Prediction may still be fine. Check VIF or correlation matrix. Use Ridge or drop features.

**Q8. How do you handle skewed targets or features?**
Log transform (`log1p` for values that can be zero), Box-Cox, or quantile transformation.

**Q9. How do you build a leak-free target encoding?**
Use out-of-fold means: for each fold, compute category means from the other folds and apply them to the held-out fold.

**Q10. Feature selection methods?**
Filter (correlation, chi-square, mutual information), wrapper (recursive feature elimination), embedded (L1 regularization, tree importance).

### Exercise

**FE1. Build a leak-safe preprocessing pipeline** for a dataset with numeric columns, one low-cardinality categorical, and missing values. Verify that the scaler and imputer see only training data.

<details><summary>Solution</summary>

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
df = pd.DataFrame({
    "age": rng.integers(18, 70, 300).astype(float),
    "income": rng.normal(50000, 15000, 300),
    "city": rng.choice(["Delhi", "Mumbai", "Pune"], 300),
})
df.loc[rng.choice(300, 30, replace=False), "income"] = np.nan
y = (df["income"].fillna(50000) + rng.normal(0, 10000, 300) > 52000).astype(int)

num = ["age", "income"]
cat = ["city"]
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat),
])
model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])

X_tr, X_te, y_tr, y_te = train_test_split(df, y, test_size=0.25,
                                          stratify=y, random_state=0)
model.fit(X_tr, y_tr)                    # imputer and scaler learn from X_tr only
print("test accuracy:", model.score(X_te, y_te))
```
Discuss why `handle_unknown="ignore"` matters in production: unseen categories at prediction time would otherwise crash.
</details>

**FE2. Out-of-fold target encoding** for a high-cardinality column, without leakage.

<details><summary>Solution</summary>

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold

def oof_target_encode(cat, y, n_splits=5, smoothing=10, seed=0):
    cat = pd.Series(cat).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    prior = y.mean()
    out = pd.Series(np.nan, index=cat.index)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, va_idx in kf.split(cat):
        stats = y.iloc[tr_idx].groupby(cat.iloc[tr_idx]).agg(["sum", "count"])
        # smoothed mean pulls rare categories toward the global prior
        enc = (stats["sum"] + prior * smoothing) / (stats["count"] + smoothing)
        out.iloc[va_idx] = cat.iloc[va_idx].map(enc).fillna(prior).values
    return out.values

cities = ["A", "B", "A", "C", "B", "A", "C", "A", "B", "A"]
target = [1, 0, 1, 0, 0, 1, 1, 1, 0, 1]
oof_target_encode(cities, target, n_splits=2)
```
Each row is encoded using only other folds, so its own label never influences its feature.
</details>

---

## 4. Linear Regression

### Core concepts
- Model: ŷ = Xw + b. Ordinary least squares minimizes the sum of squared residuals.
- Closed form: w = (XᵀX)⁻¹Xᵀy. In practice use `solve` or SVD for stability.
- Assumptions for valid inference: linearity, independence, homoscedasticity (constant error variance), normal residuals (for confidence intervals), no perfect multicollinearity.

### Q&A

**Q1. Derive the OLS solution.**
Minimize L(w) = ||y − Xw||². Set the gradient to zero: ∇L = −2Xᵀ(y − Xw) = 0, which gives XᵀXw = Xᵀy.

**Q2. When does XᵀX fail to invert?**
When features are perfectly collinear or there are more features than samples. Use the pseudo-inverse, Ridge regularization, or drop features.

**Q3. What does the coefficient mean?**
The expected change in y for a one-unit change in that feature, holding other features constant. The "holding constant" part is what makes multicollinearity confusing.

**Q4. Ridge vs Lasso vs Elastic Net?**
Ridge (L2) shrinks coefficients toward zero. Lasso (L1) can set coefficients exactly to zero, so it selects features. Elastic Net mixes both, useful when features are correlated groups.

**Q5. Why does Ridge still help when XᵀX is invertible?**
It stabilizes the solution against small changes in data and reduces variance.

**Q6. What is R² adjusted?**
R² penalized for the number of features, so adding noise features does not inflate it.

**Q7. How do you check residual assumptions?**
Plot residuals against fitted values to check for patterns or changing spread. Q-Q plot for normality.

**Q8. Linear regression vs gradient descent?**
Closed form is exact and fast for moderate feature counts. Gradient descent scales to millions of features and is used with SGD in practice.

### Exercises

**LR1. OLS from scratch with R² and adjusted R².**

<details><summary>Solution</summary>

```python
import numpy as np

def fit_ols(X, y):
    Xb = np.column_stack([np.ones(len(X)), X])
    w = np.linalg.lstsq(Xb, y, rcond=None)[0]   # stable least squares
    return w

def predict_ols(X, w):
    return np.column_stack([np.ones(len(X)), X]) @ w

def r2_scores(y, yhat, n_features):
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    n = len(y)
    adj = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    return r2, adj

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3))
y = 2 + X @ np.array([1.5, 0, -2]) + rng.normal(0, 0.5, 200)
w = fit_ols(X, y)
print(np.round(w, 2))                     # close to [2, 1.5, 0, -2]
print(r2_scores(y, predict_ols(X, w), 3))
```
</details>

**LR2. Show the Ridge closed form and implement it.** The bias term should not be penalized.

<details><summary>Solution</summary>

```python
import numpy as np

def fit_ridge(X, y, lam=1.0):
    Xb = np.column_stack([np.ones(len(X)), X])
    I = np.eye(Xb.shape[1])
    I[0, 0] = 0                                  # do not penalize intercept
    return np.linalg.solve(Xb.T @ Xb + lam * I, Xb.T @ y)

rng = np.random.default_rng(1)
X = rng.normal(size=(100, 5))
y = X @ np.array([1, 0, 0, 2, 0]) + rng.normal(size=100)
fit_ridge(X, y, lam=0.0)   # equals OLS
fit_ridge(X, y, lam=10.0)  # coefficients shrink
```
</details>

**LR3. Detect multicollinearity with VIF.**

<details><summary>Solution</summary>

```python
import numpy as np

def vif(X):
    X = np.asarray(X, dtype=float)
    out = []
    for j in range(X.shape[1]):
        others = np.delete(X, j, axis=1)
        Xb = np.column_stack([np.ones(len(X)), others])
        w = np.linalg.lstsq(Xb, X[:, j], rcond=None)[0]
        pred = Xb @ w
        r2 = 1 - np.sum((X[:, j] - pred) ** 2) / np.sum((X[:, j] - X[:, j].mean()) ** 2)
        out.append(1 / (1 - r2))
    return np.array(out)

rng = np.random.default_rng(0)
a = rng.normal(size=300)
X = np.column_stack([a, a + rng.normal(0, 0.05, 300), rng.normal(size=300)])
vif(X)    # first two are very large, third is near 1
```
Rule of thumb: VIF above 5 or 10 signals trouble.
</details>

---

## 5. Logistic Regression

### Core concepts
- Model: p = σ(Xw + b), where σ(z) = 1/(1 + e⁻ᶻ).
- Loss: binary cross-entropy (log loss), which is convex, so gradient descent finds the global optimum.
- Gradient: Xᵀ(p − y)/n. The same form as linear regression with a different prediction function.
- Output is a probability, and the decision boundary is linear in the features.

### Q&A

**Q1. Why logistic and not linear regression for classification?**
Linear regression outputs unbounded values, and squared error is a poor fit for probabilities. The sigmoid plus log loss gives calibrated-ish probabilities and a convex problem.

**Q2. Why cross-entropy instead of squared error?**
With sigmoid output, squared error gives small gradients when the prediction is confidently wrong. Cross-entropy gives large gradients in that case.

**Q3. Is logistic regression linear?**
The decision boundary is linear in the features. Use polynomial or kernel features for non-linear boundaries.

**Q4. How do you interpret coefficients?**
exp(w_j) is the odds ratio: the multiplicative change in odds for a one-unit increase in x_j.

**Q5. Multi-class logistic regression?**
Softmax regression. Or one-vs-rest, training one binary classifier per class.

**Q6. What regularization does sklearn apply by default?**
L2 with C=1.0. Smaller C means stronger regularization.

**Q7. Does logistic regression need feature scaling?**
For gradient descent convergence and for regularization to treat features equally, yes.

### Exercises

**LG1. Logistic regression from scratch with L2 penalty and gradient descent.**

<details><summary>Solution</summary>

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))   # clip avoids overflow

def fit_logreg(X, y, lr=0.1, epochs=2000, lam=0.0):
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        grad_w = X.T @ (p - y) / n + lam * w / n
        grad_b = np.mean(p - y)
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b

def predict_proba(X, w, b):
    return sigmoid(X @ w + b)

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 2))
y = (X[:, 0] + 2 * X[:, 1] > 0).astype(float)
w, b = fit_logreg(X, y, lr=0.5, epochs=3000)
acc = np.mean((predict_proba(X, w, b) > 0.5) == y)
print(w, b, acc)
```
</details>

**LG2. Derive the gradient of binary cross-entropy.** Show that ∂L/∂w = Xᵀ(p − y)/n.

<details><summary>Solution</summary>

With L = −(1/n) Σ [y log p + (1−y) log(1−p)] and p = σ(z), z = Xw + b.
Use dσ/dz = σ(1−σ). Then ∂L/∂z_i = (p_i − y_i)/n, using the cancellation of σ(1−σ) with the denominators from the log derivative. Multiply by ∂z/∂w = X to get Xᵀ(p − y)/n.

Interview point: the clean gradient is why cross-entropy pairs with sigmoid and softmax.
</details>

**LG3. Odds ratio interpretation.** If a fitted coefficient for "is_smoker" is 0.69, what is the odds ratio?

<details><summary>Solution</summary>

exp(0.69) ≈ 2.0. Smokers have about twice the odds of the outcome, holding other features fixed. This is an odds ratio, not a probability ratio.
</details>

---

## 6. Decision Trees

### Core concepts
- Recursively split features to reduce impurity.
- **Gini impurity**: 1 − Σ pᵢ². **Entropy**: −Σ pᵢ log pᵢ. **Information gain**: parent impurity minus weighted child impurity.
- Regression trees minimize variance (MSE) in each leaf.
- Controls: `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`, `ccp_alpha` (cost-complexity pruning).
- Greedy algorithm: locally optimal splits, not globally optimal.

### Q&A

**Q1. Gini vs entropy?**
Both measure impurity and usually give similar trees. Gini is cheaper to compute. Entropy has a more information-theoretic interpretation.

**Q2. Why do trees overfit?**
Unlimited depth creates pure leaves that memorize noise. Limit depth, require minimum leaf size, or prune.

**Q3. Do trees need feature scaling?**
No. Splits depend only on the order of values.

**Q4. Can trees handle categorical features?**
Sklearn trees need numeric encoding. Some libraries such as LightGBM and CatBoost handle categories natively.

**Q5. What is a weakness of trees?**
High variance, instability with small data changes, and poor extrapolation for regression. Axis-aligned splits struggle with diagonal boundaries.

**Q6. How does a tree predict probabilities?**
The fraction of positive training samples in the leaf.

**Q7. Why are trees popular despite weaknesses?**
Interpretable, handle mixed types and non-linearities, no scaling needed, and form strong ensembles.

### Exercises

**DT1. Find the best split threshold for one feature using Gini.**

<details><summary>Solution</summary>

```python
import numpy as np

def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return 1 - np.sum(p ** 2)

def best_split(x, y):
    best_t, best_g = None, np.inf
    for t in np.unique(x)[:-1]:          # candidate thresholds
        left, right = y[x <= t], y[x > t]
        g = (len(left) * gini(left) + len(right) * gini(right)) / len(y)
        if g < best_g:
            best_t, best_g = t, g
    return best_t, best_g

x = np.array([2.0, 3.0, 10.0, 11.0, 12.0])
y = np.array([0, 0, 1, 1, 1])
best_split(x, y)   # (3.0, 0.0)
```
</details>

**DT2. Build a depth-1 tree (decision stump) for a 2-feature problem**, searching both features.

<details><summary>Solution</summary>

```python
import numpy as np

def gini(y):
    if len(y) == 0:
        return 0.0
    _, c = np.unique(y, return_counts=True)
    p = c / len(y)
    return 1 - np.sum(p ** 2)

def fit_stump(X, y):
    best = (None, None, None, np.inf)    # feature, threshold, (left label, right label), score
    for j in range(X.shape[1]):
        for t in np.unique(X[:, j])[:-1]:
            L, R = y[X[:, j] <= t], y[X[:, j] > t]
            score = (len(L) * gini(L) + len(R) * gini(R)) / len(y)
            if score < best[3]:
                lab_l = np.bincount(L).argmax()
                lab_r = np.bincount(R).argmax()
                best = (j, t, (lab_l, lab_r), score)
    return best

def predict_stump(X, stump):
    j, t, (lab_l, lab_r), _ = stump
    return np.where(X[:, j] <= t, lab_l, lab_r)

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 2))
y = (X[:, 1] > 0.3).astype(int)
s = fit_stump(X, y)
np.mean(predict_stump(X, s) == y)    # near 1.0, since the true rule is a single split
```
</details>

**DT3. Show how a tree overfits**, with training and test accuracy at several depths.

<details><summary>Solution</summary>

```python
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

X, y = make_moons(n_samples=600, noise=0.35, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
for depth in [1, 3, 6, 12, None]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X_tr, y_tr)
    print(depth, round(t.score(X_tr, y_tr), 3), round(t.score(X_te, y_te), 3))
```
Expected: training accuracy climbs toward 1.0 with depth, while test accuracy peaks and then drops.
</details>

---

## 7. Random Forests and Gradient Boosting

### Core concepts
- **Bagging** (Random Forest): train many trees on bootstrap samples, with a random feature subset at each split. Averages reduce variance.
- **Boosting** (Gradient Boosting, XGBoost, LightGBM): train trees sequentially, each fitting the residual errors (gradients) of the current ensemble. Reduces bias.
- Random Forests are hard to overfit with enough trees. Boosting overfits more easily and needs careful tuning of learning rate, depth, and number of rounds.

### Q&A

**Q1. Bagging vs boosting?**
Bagging trains independent learners in parallel to reduce variance. Boosting trains dependent learners in sequence to reduce bias.

**Q2. Why does a Random Forest use random feature subsets?**
It decorrelates the trees. If one feature dominates, all trees look alike, and averaging helps less.

**Q3. What is out-of-bag (OOB) error?**
Each tree is trained on about 63% of the data. The remaining samples can evaluate that tree, which gives a free validation estimate.

**Q4. How does gradient boosting work?**
Start with a constant prediction. Compute the negative gradient of the loss for each sample. Fit a small tree to those gradients. Add it with a shrinkage (learning rate). Repeat.

**Q5. Key hyperparameters for gradient boosting?**
`n_estimators` and `learning_rate` (trade off together), `max_depth` or `num_leaves`, `subsample`, `colsample_bytree`, and regularization terms like `reg_lambda`.

**Q6. Why is a small learning rate with many trees usually better?**
Smaller steps reduce overfitting and make the ensemble more robust. Use early stopping to pick the number of rounds.

**Q7. Feature importance in forests?**
Impurity-based importance is biased toward continuous or high-cardinality features. Prefer permutation importance or SHAP values.

**Q8. Why might a Random Forest be preferred to XGBoost in some cases?**
Less tuning, parallel training, good out-of-the-box performance, and less risk of overfitting with small data.

**Q9. What is stacking?**
Train several base models, then train a meta-model on their out-of-fold predictions.

### Exercises

**RF1. Compare a single tree, a Random Forest, and gradient boosting** on a noisy nonlinear dataset, using cross-validation.

<details><summary>Solution</summary>

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

X, y = make_classification(n_samples=2000, n_features=20, n_informative=8,
                           flip_y=0.05, random_state=0)
models = {
    "tree": DecisionTreeClassifier(random_state=0),
    "random forest": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
    "gradient boosting": GradientBoostingClassifier(learning_rate=0.05,
                                                    n_estimators=300, max_depth=3,
                                                    random_state=0),
}
for name, m in models.items():
    scores = cross_val_score(m, X, y, cv=5, scoring="roc_auc")
    print(f"{name:20s} AUC = {scores.mean():.3f} ± {scores.std():.3f}")
```
Expected ranking: single tree is weakest. Boosting and forest are close, usually boosting slightly ahead with tuning.
</details>

**RF2. Bootstrap aggregation from scratch** with decision stumps as weak learners, showing variance reduction.

<details><summary>Solution</summary>

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier

def bagged_predict(X_tr, y_tr, X_te, n_estimators=50, seed=0):
    rng = np.random.default_rng(seed)
    votes = np.zeros((len(X_te), 2))
    for _ in range(n_estimators):
        idx = rng.integers(0, len(X_tr), len(X_tr))      # bootstrap sample
        stump = DecisionTreeClassifier(max_depth=1).fit(X_tr[idx], y_tr[idx])
        pred = stump.predict(X_te)
        votes[np.arange(len(X_te)), pred] += 1
    return votes.argmax(axis=1)

rng = np.random.default_rng(0)
X = rng.normal(size=(400, 2))
y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)   # XOR-like, needs more than one split
X_tr, X_te, y_tr, y_te = X[:300], X[300:], y[:300], y[300:]
single = DecisionTreeClassifier(max_depth=1).fit(X_tr, y_tr).predict(X_te)
print("single stump acc:", (single == y_te).mean())
print("bagged acc      :", (bagged_predict(X_tr, y_tr, X_te) == y_te).mean())
```
Expected: a single stump is near chance on XOR, and bagging with stumps still struggles. This is a good discussion point: bagging only helps when the base learners are reasonably strong.
</details>

**RF3. Early stopping with gradient boosting.**

<details><summary>Solution</summary>

```python
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=2000, n_features=20, random_state=0)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=0)

gb = GradientBoostingClassifier(n_estimators=2000, learning_rate=0.05, max_depth=3,
                                validation_fraction=0.2, n_iter_no_change=20,
                                random_state=0)
gb.fit(X_tr, y_tr)
print("rounds used:", gb.n_estimators_)
```
</details>

---

## 8. k-Nearest Neighbors

### Core concepts
- Lazy learner: `fit` stores data. Prediction finds the k nearest training points and votes (classification) or averages (regression).
- Distance metric matters: Euclidean, Manhattan, cosine.
- Requires scaling.
- Prediction is O(n·d) per query without an index. KD-trees and ball trees speed this up in low dimensions.

### Q&A

**Q1. How do you choose k?**
Small k gives high variance (noisy boundaries). Large k gives high bias (over-smoothing). Pick via cross-validation, and prefer odd k for binary classes to avoid ties.

**Q2. Why does KNN suffer in high dimensions?**
Distances concentrate, so the nearest and farthest neighbors look similar. Need much more data to cover space.

**Q3. Why is KNN slow at prediction?**
It computes distances to all training points. Use approximate nearest neighbor libraries (FAISS, Annoy) for large data.

**Q4. Weighted KNN?**
Weight votes by inverse distance, so closer neighbors matter more.

**Q5. How does KNN handle imbalanced classes?**
Majority class dominates. Use weighting, a larger k, or resampling.

**Q6. Is KNN a parametric model?**
No. It is non-parametric and memory-based.

### Exercises

**KN1. KNN from scratch**, with weighted voting option.

<details><summary>Solution</summary>

```python
import numpy as np
from collections import Counter

class KNNClassifier:
    def __init__(self, k=5, weighted=False):
        self.k, self.weighted = k, weighted

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y)
        return self

    def predict(self, Xq):
        Xq = np.asarray(Xq, dtype=float)
        d = np.sqrt(((Xq[:, None, :] - self.X[None, :, :]) ** 2).sum(-1))
        idx = np.argsort(d, axis=1)[:, :self.k]
        preds = []
        for row, drow in zip(idx, np.take_along_axis(d, idx, axis=1)):
            if self.weighted:
                w = 1 / (drow + 1e-9)
                votes = {}
                for lab, wt in zip(self.y[row], w):
                    votes[lab] = votes.get(lab, 0) + wt
                preds.append(max(votes, key=votes.get))
            else:
                preds.append(Counter(self.y[row]).most_common(1)[0][0])
        return np.array(preds)

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 2))
y = (X[:, 0] + X[:, 1] > 0).astype(int)
knn = KNNClassifier(k=5).fit(X[:150], y[:150])
print("accuracy:", np.mean(knn.predict(X[150:]) == y[150:]))
```
</details>

**KN2. Choose k by cross-validation with scaling inside a pipeline.**

<details><summary>Solution</summary>

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)
pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
grid = GridSearchCV(pipe, {"kneighborsclassifier__n_neighbors": range(1, 31, 2)},
                    cv=5, scoring="accuracy").fit(X, y)
print(grid.best_params_, round(grid.best_score_, 3))
```
Note: the pipeline keeps scaling inside each CV fold, avoiding leakage.
</details>

---

## 9. Support Vector Machines

### Core concepts
- Find the maximum-margin hyperplane separating classes.
- Soft margin: `C` controls the penalty for margin violations. Large C fits training data more tightly, small C gives a wider margin.
- **Kernel trick**: implicitly map to higher dimensions. RBF kernel: exp(−γ‖x − x′‖²).
- Support vectors are the training points that define the boundary.
- Needs feature scaling.

### Q&A

**Q1. What is the margin?**
The distance from the decision boundary to the nearest training points on either side. Larger margin generally means better generalization.

**Q2. What does C do?**
Trades margin width against misclassification. Large C: low bias, high variance. Small C: high bias, low variance.

**Q3. What does gamma do in RBF?**
Controls the reach of each support vector. Large gamma gives tight, wiggly boundaries. Small gamma gives smooth boundaries.

**Q4. Explain the kernel trick.**
Computing dot products in a high-dimensional feature space without computing the mapping explicitly. The kernel K(x, x′) equals ⟨φ(x), φ(x′)⟩.

**Q5. Why does SVM scale poorly to huge datasets?**
Kernel SVM training is roughly O(n²) to O(n³). Use linear SVM (`LinearSVC`) or SGD-based methods for large data.

**Q6. SVM vs logistic regression?**
SVM optimizes hinge loss and focuses on support vectors. Logistic regression optimizes log loss and gives probabilities naturally.

**Q7. Does SVM give probabilities?**
Not directly. `probability=True` uses Platt scaling with extra cross-validation.

### Exercises

**SV1. Compare linear and RBF SVM on non-linear data, and tune C and gamma.**

<details><summary>Solution</summary>

```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

X, y = make_moons(n_samples=500, noise=0.25, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

linear = make_pipeline(StandardScaler(), SVC(kernel="linear")).fit(X_tr, y_tr)
print("linear test acc:", round(linear.score(X_te, y_te), 3))

grid = GridSearchCV(
    make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.1, 1.0]},
    cv=5)
grid.fit(X_tr, y_tr)
print("rbf best:", grid.best_params_, "test acc:", round(grid.score(X_te, y_te), 3))
```
Expected: linear SVM is poor on moons. RBF does well.
</details>

**SV2. Hinge loss from scratch**, with subgradient descent for a linear SVM.

<details><summary>Solution</summary>

```python
import numpy as np

def fit_linear_svm(X, y01, lr=0.01, epochs=500, lam=0.01):
    y = 2 * y01 - 1                       # labels in {-1, +1}
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(epochs):
        margin = y * (X @ w + b)
        mask = margin < 1                 # samples violating the margin
        grad_w = lam * w - (X[mask].T @ y[mask]) / n
        grad_b = -np.sum(y[mask]) / n
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 2))
y = (X[:, 0] - X[:, 1] > 0).astype(int)
w, b = fit_linear_svm(X, y)
pred = (X @ w + b > 0).astype(int)
np.mean(pred == y)
```
</details>

---

## 10. Naive Bayes

### Core concepts
- Bayes' rule: P(y|x) ∝ P(x|y)P(y).
- "Naive" assumption: features are conditionally independent given the class.
- Variants: Gaussian (continuous), Multinomial (counts, text), Bernoulli (binary features).
- Fast, works well with small data and high-dimensional text, often surprisingly strong.

### Q&A

**Q1. Why is it called naive?**
The conditional independence assumption is almost never exactly true, but the classifier often works anyway because it only needs the correct ranking of class posteriors.

**Q2. How do you handle zero counts?**
Laplace (additive) smoothing: add α (often 1) to every count.

**Q3. Log-probabilities: why?**
Multiplying many small probabilities underflows. Summing logs is numerically stable.

**Q4. Naive Bayes vs logistic regression?**
Naive Bayes is generative and makes stronger assumptions. Logistic regression is discriminative and usually better with enough data. Naive Bayes can be better with very little data.

**Q5. Why is it used for spam detection?**
Fast training, handles high-dimensional sparse features, and works with word counts.

### Exercise

**NB1. Gaussian Naive Bayes from scratch.**

<details><summary>Solution</summary>

```python
import numpy as np

class GaussianNB:
    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes = np.unique(y)
        self.prior = np.array([np.mean(y == c) for c in self.classes])
        self.mu = np.array([X[y == c].mean(0) for c in self.classes])
        self.var = np.array([X[y == c].var(0) + 1e-9 for c in self.classes])
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        # log P(c) + sum_j log N(x_j | mu_cj, var_cj), shape (n_classes, n)
        ll = -0.5 * np.sum(np.log(2 * np.pi * self.var)[:, None, :]
                           + (X[None, :, :] - self.mu[:, None, :]) ** 2 / self.var[:, None, :],
                           axis=2)
        scores = np.log(self.prior)[:, None] + ll
        return self.classes[np.argmax(scores, axis=0)]

from sklearn.naive_bayes import GaussianNB as SkGNB
rng = np.random.default_rng(0)
X = np.vstack([rng.normal(0, 1, (100, 2)), rng.normal(2, 1, (100, 2))])
y = np.array([0] * 100 + [1] * 100)
mine = GaussianNB().fit(X, y).predict(X)
sk = SkGNB().fit(X, y).predict(X)
print("agreement with sklearn:", np.mean(mine == sk))
```
</details>

---

## 11. Clustering: k-Means

### Core concepts
- Minimize within-cluster sum of squares (inertia).
- Algorithm: initialize centroids, assign each point to the nearest centroid, recompute centroids, repeat until stable.
- Sensitive to initialization (use `k-means++`), scale, and outliers. Assumes roughly spherical, similar-size clusters.
- Choosing k: elbow method, silhouette score.

### Q&A

**Q1. Does k-means always converge?**
Yes, to a local minimum. Inertia never increases. Results depend on initialization.

**Q2. What is k-means++?**
Chooses initial centroids far apart with probability proportional to squared distance. Gives better starts.

**Q3. How do you choose k?**
Elbow method on inertia. Silhouette score, which measures cohesion versus separation. Domain knowledge.

**Q4. What is the silhouette score?**
For each point: (b − a) / max(a, b), where a is mean distance to its own cluster and b is the mean distance to the nearest other cluster. Ranges from −1 to 1.

**Q5. When does k-means fail?**
Non-convex shapes (rings, moons), very different cluster sizes or densities, and high-dimensional sparse data. Consider DBSCAN, Gaussian mixtures, or spectral clustering.

**Q6. Why scale features before k-means?**
It uses Euclidean distance, so features with large ranges dominate.

**Q7. How is k-means related to EM?**
It is a hard-assignment special case of Expectation-Maximization for Gaussian mixtures with equal spherical covariances.

### Exercises

**KM1. k-means from scratch.**

<details><summary>Solution</summary>

```python
import numpy as np

def kmeans(X, k, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].astype(float)
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        labels = d.argmin(axis=1)
        new_C = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j]
                          for j in range(k)])
        if np.allclose(new_C, C):
            break
        C = new_C
    inertia = ((X - C[labels]) ** 2).sum()
    return labels, C, inertia

from sklearn.datasets import make_blobs
X, _ = make_blobs(n_samples=300, centers=3, random_state=0)
labels, C, inertia = kmeans(X, 3)
print("inertia:", round(inertia, 2))
```
</details>

**KM2. Pick k with silhouette score.**

<details><summary>Solution</summary>

```python
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.datasets import make_blobs

X, _ = make_blobs(n_samples=400, centers=4, random_state=1)
scores = {}
for k in range(2, 9):
    lab = KMeans(n_clusters=k, n_init=10, random_state=1).fit_predict(X)
    scores[k] = silhouette_score(X, lab)
best_k = max(scores, key=scores.get)
print(best_k, round(scores[best_k], 3))   # expect 4
```
</details>

---

## 12. Dimensionality Reduction: PCA

### Core concepts
- Find orthogonal directions (principal components) of maximum variance.
- Computed via eigen-decomposition of the covariance matrix, or SVD of the centered data (preferred).
- Explained variance ratio tells how much variance each component keeps.
- Requires centering (and usually scaling) first.

### Q&A

**Q1. What is PCA doing geometrically?**
Rotating the coordinate system to align with the directions of greatest spread, then dropping the low-variance directions.

**Q2. Why use SVD instead of eigendecomposition of XᵀX?**
SVD is more numerically stable and avoids forming XᵀX, which squares the condition number.

**Q3. Do you scale before PCA?**
Usually yes. Otherwise the feature with the largest units dominates the components.

**Q4. PCA vs LDA?**
PCA is unsupervised and maximizes variance. LDA is supervised and maximizes class separation.

**Q5. Can PCA hurt a classifier?**
Yes. The directions of maximum variance may not be the most discriminative ones.

**Q6. How do you choose the number of components?**
Keep enough to explain about 90–95% of variance, or use a scree plot, or tune it as a hyperparameter in a pipeline.

**Q7. Is PCA linear?**
Yes. Use kernel PCA, t-SNE, or UMAP for non-linear structure, but t-SNE and UMAP are for visualization rather than feature input.

### Exercises

**PCA1. PCA from scratch using SVD, verified against sklearn.**

<details><summary>Solution</summary>

```python
import numpy as np
from sklearn.decomposition import PCA

def pca_svd(X, k):
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    components = Vt[:k]
    projected = Xc @ components.T
    explained = (S ** 2) / np.sum(S ** 2)
    return projected, components, explained[:k]

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5)) @ rng.normal(size=(5, 5))
proj, comps, ratio = pca_svd(X, 2)
sk = PCA(n_components=2).fit(X)
print(np.round(ratio, 4), np.round(sk.explained_variance_ratio_, 4))
# Components match up to sign.
print(np.allclose(np.abs(comps), np.abs(sk.components_)))
```
Note: sign flips in components are arbitrary, so compare absolute values.
</details>

**PCA2. Choose the number of components to keep 95% of variance.**

<details><summary>Solution</summary>

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

X, _ = load_digits(return_X_y=True)
X = StandardScaler().fit_transform(X)
pca = PCA().fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)
k = int(np.argmax(cum >= 0.95) + 1)
print("components for 95%:", k)
# Or let sklearn do it directly:
PCA(n_components=0.95).fit(X).n_components_
```
</details>

---

## 13. Hyperparameter Tuning and Cross-Validation

### Q&A

**Q1. Why not tune on the test set?**
It makes the test score optimistic. Use validation folds or nested CV.

**Q2. Grid search vs random search?**
Random search explores more distinct values per hyperparameter, and often finds good settings faster when only a few hyperparameters matter (Bergstra and Bengio, 2012).

**Q3. What is nested cross-validation?**
An outer loop estimates generalization error. An inner loop tunes hyperparameters. Each outer fold gets its own tuning.

**Q4. K-fold vs stratified vs group vs time-series split?**
Stratified keeps class ratios. Group keeps related samples (same patient, same user) together. Time-series split respects order so the model never trains on the future.

**Q5. How many folds?**
5 or 10 is common. Leave-one-out is expensive and high variance.

**Q6. What is a learning curve used for?**
Diagnosing whether more data would help: if train and validation scores converge at a low level, more data won't close the gap; the model needs more capacity or better features.

### Exercises

**HT1. Random search with a time-series split** for a regression model.

<details><summary>Solution</summary>

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 6))
y = X[:, 0] * 2 + np.sin(np.arange(500) / 20) + rng.normal(0, 0.3, 500)  # ordered in time

search = RandomizedSearchCV(
    RandomForestRegressor(random_state=0),
    param_distributions={"n_estimators": [100, 200, 400],
                         "max_depth": [None, 5, 10, 20],
                         "min_samples_leaf": [1, 2, 5, 10]},
    n_iter=8, cv=TimeSeriesSplit(n_splits=4),
    scoring="neg_root_mean_squared_error", random_state=0)
search.fit(X, y)
print(search.best_params_, -search.best_score_)
```
</details>

**HT2. Group-aware validation** so that rows from the same user never appear in both train and test.

<details><summary>Solution</summary>

```python
import numpy as np
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
users = np.repeat(np.arange(50), 10)               # 10 rows per user
X = rng.normal(size=(500, 4)) + users[:, None] * 0.0
y = (X[:, 0] > 0).astype(int)

scores = cross_val_score(LogisticRegression(), X, y,
                         groups=users, cv=GroupKFold(n_splits=5))
print(scores.mean())
```
</details>

---

## 14. Deep Learning Fundamentals

### Core concepts
- **Neural network**: layers of linear transformations plus non-linear activations. Universal approximation in principle.
- **Backpropagation**: chain rule applied from output to input to compute gradients.
- **Activations**: ReLU (default for hidden layers), sigmoid (binary output), softmax (multi-class output), GELU or SiLU (transformers).
- **Losses**: MSE for regression, cross-entropy for classification, Huber for robust regression.
- **Optimizers**: SGD with momentum, Adam (adaptive learning rates), AdamW (decoupled weight decay).
- **Regularization**: weight decay, dropout, early stopping, data augmentation, batch normalization (which also helps optimization).

### Q&A

**Q1. Why do we need non-linear activations?**
Without them, stacked linear layers collapse to a single linear map.

**Q2. Why ReLU?**
Cheap to compute, avoids saturation for positive inputs, and gives sparse activations. Problem: "dying ReLU" where units get stuck at zero. Leaky ReLU and GELU address this.

**Q3. Vanishing and exploding gradients?**
In deep networks, repeated multiplication of derivatives shrinks or grows gradients. Fixes: ReLU, careful initialization (He, Xavier), normalization layers, residual connections, gradient clipping.

**Q4. Xavier vs He initialization?**
Xavier suits tanh and sigmoid. He suits ReLU. Both scale the variance of weights to the number of inputs.

**Q5. What does batch normalization do?**
Normalizes activations per mini-batch, then applies a learnable scale and shift. Speeds training and adds mild regularization. Behaves differently in train and eval mode.

**Q6. What is dropout and why does it work?**
Randomly zeros activations with probability p during training, and scales the rest. It prevents units from co-adapting and acts like averaging many thinned networks. Off during evaluation.

**Q7. Adam vs SGD?**
Adam adapts the step size per parameter using running estimates of the first and second moments. Works well out of the box. SGD with momentum often generalizes slightly better when tuned well.

**Q8. Learning rate schedules?**
Step decay, cosine annealing, warmup followed by decay. Warmup avoids early instability with large learning rates.

**Q9. Batch size effects?**
Larger batches give more stable gradients and better hardware utilization, but may generalize worse. Scale learning rate with batch size, often linearly.

**Q10. What is an epoch vs iteration vs batch?**
Batch: samples used for one gradient step. Iteration: one gradient step. Epoch: one pass over the full dataset.

**Q11. What is gradient clipping?**
Limits the norm of the gradient vector to prevent exploding gradients, common in RNNs and transformers.

**Q12. CNN basics?**
Convolutions share weights across spatial positions, exploiting locality and translation equivariance. Pooling reduces resolution. Output size: `floor((H + 2P − K)/S) + 1` for kernel K, padding P, stride S.

**Q13. RNN, LSTM, GRU?**
RNNs process sequences with a hidden state, but suffer vanishing gradients. LSTM and GRU use gating to keep long-term information.

**Q14. What is transfer learning?**
Start from a model pretrained on a large dataset, then fine-tune on your task. Freeze early layers if data is small, fine-tune more layers if data is large.

**Q15. Why use embeddings for categorical data in neural networks?**
A learned dense vector per category captures similarity better than one-hot, and scales to high cardinality.

### Exercise

**DL1. Output shape check for a CNN.** Given a 28×28 grayscale image, a Conv2d with 16 filters, kernel 5, stride 1, padding 0, then MaxPool 2×2, then Conv2d with 32 filters, kernel 3, stride 1, padding 1, then MaxPool 2×2. What is the final feature map shape?

<details><summary>Solution</summary>

- After conv1: floor((28 + 0 − 5)/1) + 1 = 24, giving 16 × 24 × 24.
- After pool: 24 / 2 = 12, giving 16 × 12 × 12.
- After conv2 (padding 1 keeps size): (12 + 2 − 3)/1 + 1 = 12, giving 32 × 12 × 12.
- After pool: 6, giving 32 × 6 × 6.

Verify in PyTorch:

```python
import torch, torch.nn as nn
net = nn.Sequential(nn.Conv2d(1, 16, 5), nn.MaxPool2d(2),
                    nn.Conv2d(16, 32, 3, padding=1), nn.MaxPool2d(2))
net(torch.zeros(1, 1, 28, 28)).shape   # torch.Size([1, 32, 6, 6])
```
</details>

---

## 15. PyTorch in Practice

### Core concepts
- Tensors, autograd, `nn.Module`, optimizers, loss functions, DataLoader: covered in the earlier guide. This section adds practical interview points.
- `model.train()` and `model.eval()` toggle dropout and batch norm.
- `torch.no_grad()` or `torch.inference_mode()` for inference.
- Device management: keep model and data on the same device.
- Reproducibility: seed torch, numpy, and Python's `random`; set `torch.backends.cudnn.deterministic = True` when needed.

### Q&A

**Q1. Why `zero_grad`?**
Gradients accumulate across `backward()` calls. Zeroing them makes each step use only the current batch.

**Q2. `no_grad` vs `inference_mode`?**
Both disable gradient tracking. `inference_mode` is faster and stricter, and tensors created in it cannot be used in autograd later.

**Q3. Why `CrossEntropyLoss` with logits?**
It combines log-softmax and negative log-likelihood in one numerically stable operation.

**Q4. Why does the model in eval mode give different outputs?**
Dropout is disabled, and batch norm uses running statistics instead of batch statistics.

**Q5. How do you save and resume training?**
Save model state, optimizer state, epoch, and best metric. Restore all of them.

**Q6. `.item()` vs `.detach()` vs `.numpy()`?**
`.item()` gives a Python scalar from a single-element tensor. `.detach()` returns a tensor cut from the graph. `.numpy()` needs a CPU tensor without grad, so use `.detach().cpu().numpy()`.

**Q7. How do you debug NaN losses?**
Lower the learning rate, check input data for NaN or inf, clip gradients, check the loss function domain (log of zero), and use `torch.autograd.set_detect_anomaly(True)`.

**Q8. How do you speed up training?**
Larger batch with mixed precision (`torch.autocast`), DataLoader with `num_workers`, `pin_memory=True` for GPU, and avoid unnecessary CPU-GPU transfers.

### Exercises

**PT1. Full training loop with early stopping and best-weights restore.**

<details><summary>Solution</summary>

```python
import copy
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
X, y = make_classification(n_samples=2000, n_features=20, n_informative=10,
                           random_state=0)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)

def to_t(a, dtype):
    return torch.as_tensor(a, dtype=dtype)

tr_loader = DataLoader(TensorDataset(to_t(X_tr, torch.float32), to_t(y_tr, torch.long)),
                       batch_size=64, shuffle=True)
Xva, yva = to_t(X_va, torch.float32), to_t(y_va, torch.long)

model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 2))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()

best_val, best_state, patience, bad = float("inf"), None, 5, 0
for epoch in range(200):
    model.train()
    for xb, yb in tr_loader:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        val_loss = loss_fn(model(Xva), yva).item()
    if val_loss < best_val - 1e-4:
        best_val, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
    else:
        bad += 1
        if bad >= patience:
            print(f"early stop at epoch {epoch}, best val loss {best_val:.4f}")
            break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    acc = (model(Xva).argmax(1) == yva).float().mean().item()
print("val accuracy:", round(acc, 3))
```
</details>

**PT2. Verify your gradients with `gradcheck`** for a small custom function.

<details><summary>Solution</summary>

```python
import torch

def f(x):
    return (x ** 3).sin() + x * x

x = torch.randn(4, dtype=torch.double, requires_grad=True)  # gradcheck needs float64
print(torch.autograd.gradcheck(f, (x,)))   # True if analytic and numeric gradients agree
```
</details>

**PT3. Custom module with a learnable parameter and a custom loss.** Implement a Huber loss module and use it in a training step.

<details><summary>Solution</summary>

```python
import torch
import torch.nn as nn

class HuberLoss(nn.Module):
    def __init__(self, delta=1.0):
        super().__init__()
        self.delta = delta

    def forward(self, pred, target):
        err = pred - target
        abs_err = err.abs()
        quad = torch.clamp(abs_err, max=self.delta)
        lin = abs_err - quad
        return (0.5 * quad ** 2 + self.delta * lin).mean()

model = nn.Linear(3, 1)
loss_fn = HuberLoss(delta=1.0)
opt = torch.optim.SGD(model.parameters(), lr=0.05)

X = torch.randn(64, 3)
y = X @ torch.tensor([1.0, -2.0, 0.5]) + 5 * (torch.rand(64) < 0.05)   # some outliers
for _ in range(200):
    opt.zero_grad()
    loss = loss_fn(model(X).squeeze(1), y)
    loss.backward()
    opt.step()
print(model.weight.data)
```
</details>

**PT4. Sequence model shapes.** For an `nn.LSTM(input_size=8, hidden_size=16, num_layers=2, batch_first=True)` and an input of shape (32, 10, 8), what are the output shapes, and what is `h_n`?

<details><summary>Solution</summary>

```python
import torch
import torch.nn as nn

lstm = nn.LSTM(input_size=8, hidden_size=16, num_layers=2, batch_first=True)
x = torch.randn(32, 10, 8)
out, (h_n, c_n) = lstm(x)
out.shape    # torch.Size([32, 10, 16]): hidden state at every time step
h_n.shape    # torch.Size([2, 32, 16]): final hidden state per layer
```
Key point: with `batch_first=True`, the batch dimension comes first for input and output, but not for `h_n`.
</details>

---

## 16. Case Studies and Scenario Questions

These are open-ended. Interviewers want a structured answer: clarify, define the metric, choose a baseline, pick the model, discuss validation and leakage, then deployment and monitoring.

**CS1. Fraud detection (1% positive).**
- Clarify: cost of false positives vs false negatives, latency, labels available and delayed.
- Metric: recall at a fixed precision, or PR-AUC. Also review cost.
- Baseline: logistic regression with class weights.
- Model: gradient boosting with monotone constraints where relevant.
- Validation: time-based split, since fraud patterns shift.
- Pitfalls: leakage from chargeback fields, concept drift, feedback loops.
- Deployment: threshold chosen on a cost curve, monitoring of score distribution and alert rate.

**CS2. Customer churn prediction.**
- Define churn precisely: a time window, and prediction horizon.
- Features: recency, frequency, monetary value, support tickets, engagement trends. Avoid features that occur after the churn decision.
- Metric: lift at top decile, or recall within the intervention budget.
- Validation: snapshots at multiple points in time, not a random split.

**CS3. Demand forecasting.**
- Time-series split, not random.
- Baselines: last value, seasonal naive. Then gradient boosting with lag and calendar features, or Prophet or ARIMA-type models.
- Metric: MAPE is problematic near zero. Use MAE or WAPE.
- Features: lags of target, rolling means, holidays. Create lags only from past data.

**CS4. Recommender system with cold start.**
- Collaborative filtering (matrix factorization) for users with history.
- Content-based features for new items and users.
- Hybrid models, popularity fallback.
- Evaluation: offline ranking metrics (precision@k, NDCG), then online A/B tests.

**CS5. Text classification (support tickets).**
- Baseline: TF-IDF plus logistic regression. Strong and cheap.
- Upgrade: pretrained transformer embeddings or fine-tuning if labeled data is limited but worth it.
- Metric: macro F1 if classes are imbalanced.
- Watch for label noise and drift.

**CS6. Your model drops from 0.90 to 0.75 AUC in production. What do you check?**
- Data pipeline changes, schema changes, missing values.
- Training-serving skew: preprocessing differences, feature definitions.
- Distribution shift: compare feature distributions and score distributions.
- Label delay and changed base rates.
- Retrain on recent data, and set up monitoring.

**CS7. You have a model with high accuracy but stakeholders distrust it. What do you do?**
- Check calibration and per-segment performance for fairness.
- Use SHAP or permutation importance and partial dependence plots for explanation.
- Compare against a simple baseline the stakeholders understand.
- Run a pilot with clear success criteria.

**CS8. How do you decide between a simple and complex model?**
Start with a baseline. Increase complexity only when validation gains justify it, considering interpretability, latency, maintenance, and risk.

---

## 17. Coding Round: Implement From Scratch

These are the ML implementations most often requested in live coding. Attempt each, then compare.

### ML-1. Mini-batch gradient descent for linear regression

<details><summary>Solution</summary>

```python
import numpy as np

def minibatch_gd(X, y, lr=0.05, epochs=50, batch=32, seed=0):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    for _ in range(epochs):
        idx = rng.permutation(n)
        for start in range(0, n, batch):
            i = idx[start:start + batch]
            err = X[i] @ w + b - y[i]
            w -= lr * (2 / len(i)) * (X[i].T @ err)
            b -= lr * (2 / len(i)) * err.sum()
    return w, b

rng = np.random.default_rng(0)
X = rng.normal(size=(500, 3))
y = X @ np.array([1.0, -2.0, 0.5]) + 3 + rng.normal(0, 0.1, 500)
w, b = minibatch_gd(X, y)
print(np.round(w, 2), round(b, 2))
```
</details>

### ML-2. Decision tree regressor (one level, MSE)

<details><summary>Solution</summary>

```python
import numpy as np

def best_mse_split(x, y):
    best = (None, np.inf)
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    for i in range(1, len(xs)):
        if xs[i] == xs[i - 1]:
            continue
        left, right = ys[:i], ys[i:]
        sse = ((left - left.mean()) ** 2).sum() + ((right - right.mean()) ** 2).sum()
        if sse < best[1]:
            best = ((xs[i] + xs[i - 1]) / 2, sse)
    return best

x = np.array([1., 2., 3., 10., 11., 12.])
y = np.array([1., 1.2, 0.9, 5., 5.1, 4.9])
best_mse_split(x, y)   # threshold near 6.5
```
Discuss: this is O(n log n) per feature because of the sort. Production trees use cumulative sums to get O(n) per feature after sorting.
</details>

### ML-3. Train/validation/test split with stratification from scratch

<details><summary>Solution</summary>

```python
import numpy as np

def stratified_split(y, test_frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        cut = int(len(idx) * (1 - test_frac))
        train_idx.extend(idx[:cut])
        test_idx.extend(idx[cut:])
    return np.array(sorted(train_idx)), np.array(sorted(test_idx))

y = np.array([0]*80 + [1]*20)
tr, te = stratified_split(y)
np.bincount(y[te])    # about [16, 4]
```
</details>

### ML-4. Confusion matrix and macro F1 for multi-class

<details><summary>Solution</summary>

```python
import numpy as np

def confusion_matrix_np(y_true, y_pred, k):
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm

def macro_f1(y_true, y_pred, k):
    cm = confusion_matrix_np(y_true, y_pred, k)
    f1s = []
    for c in range(k):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return np.mean(f1s)

yt = np.array([0, 1, 2, 2, 1, 0])
yp = np.array([0, 2, 2, 2, 1, 0])
macro_f1(yt, yp, 3)
```
Check: `sklearn.metrics.f1_score(yt, yp, average="macro")` should match.
</details>

### ML-5. Softmax regression with cross-entropy, NumPy only

<details><summary>Solution</summary>

```python
import numpy as np

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def fit_softmax(X, y, k, lr=0.5, epochs=500):
    n, d = X.shape
    W = np.zeros((d, k))
    Y = np.eye(k)[y]                            # one-hot labels
    for _ in range(epochs):
        P = softmax(X @ W)
        grad = X.T @ (P - Y) / n
        W -= lr * grad
    return W

rng = np.random.default_rng(0)
X = np.vstack([rng.normal(c, 0.5, (60, 2)) for c in [(0, 0), (2, 2), (-2, 2)]])
y = np.repeat([0, 1, 2], 60)
W = fit_softmax(X, y, 3)
print("train acc:", np.mean(np.argmax(softmax(X @ W), axis=1) == y))
```
</details>

### ML-6. Bootstrap confidence interval for a model metric

<details><summary>Solution</summary>

```python
import numpy as np
from sklearn.metrics import accuracy_score

def bootstrap_metric(y_true, y_pred, metric, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = [metric(y_true[i], y_pred[i])
            for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    return np.quantile(vals, [0.025, 0.975])

rng = np.random.default_rng(1)
yt = rng.integers(0, 2, 300)
yp = np.where(rng.random(300) < 0.8, yt, 1 - yt)
bootstrap_metric(yt, yp, accuracy_score)   # about [0.75, 0.85]
```
</details>

### ML-7. Regularized logistic regression with early stopping (NumPy)

<details><summary>Solution</summary>

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def train_logreg_es(Xtr, ytr, Xva, yva, lr=0.1, lam=0.01, patience=20, max_epochs=5000):
    w, b = np.zeros(Xtr.shape[1]), 0.0
    best, best_wb, bad = np.inf, (w.copy(), b), 0
    for epoch in range(max_epochs):
        p = sigmoid(Xtr @ w + b)
        w -= lr * (Xtr.T @ (p - ytr) / len(ytr) + lam * w)
        b -= lr * np.mean(p - ytr)
        val = logloss(yva, sigmoid(Xva @ w + b))
        if val < best - 1e-6:
            best, best_wb, bad = val, (w.copy(), b), 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_wb, best
```
</details>

### ML-8. Stacking with out-of-fold predictions

<details><summary>Solution</summary>

```python
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000, random_state=0)
kf = KFold(n_splits=5, shuffle=True, random_state=0)

oof = np.zeros((len(X), 2))
for tr, va in kf.split(X):
    oof[va, 0] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    oof[va, 1] = DecisionTreeClassifier(max_depth=4).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]

meta = LogisticRegression().fit(oof, y)   # meta-model trained on out-of-fold predictions only
print(meta.coef_)
```
Discuss: at test time, base models are refit on all training data, then the meta-model is applied to their predictions. Never fit the meta-model on in-sample predictions.
</details>

---

## Quick Revision Checklist

- [ ] Bias-variance, leakage, and why the test set is used once
- [ ] Precision, recall, ROC-AUC vs PR-AUC, and threshold selection
- [ ] Scaling rules: which models need it and why
- [ ] OLS closed form, Ridge, logistic loss gradient
- [ ] Gini split, bagging vs boosting, out-of-bag error
- [ ] SVM margin, C, gamma, kernel trick
- [ ] k-means algorithm, silhouette, PCA via SVD
- [ ] PyTorch training loop, eval mode, no_grad, early stopping
- [ ] Structured answer template for case studies: clarify, metric, baseline, model, validation, deployment, monitoring
