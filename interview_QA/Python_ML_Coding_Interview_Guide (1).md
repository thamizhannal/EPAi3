# Comprehensive Python & Machine Learning Coding Interview Preparation Guide

**Target Stack:** Python 3.10+ (CPU-Only) | `numpy` | `pandas` | `scikit-learn` | `scipy` | `torch` | `joblib` | `matplotlib` | `jupyterlab`

---

## Table of Contents
1. [Pre-Interview Environment & Setup Protocol](#1-pre-interview-environment--setup-protocol)
2. [Python Core & Must-Know Data Structures](#2-python-core--must-know-data-structures)
3. [NumPy: Vectorization, Broadcasting & Linear Algebra](#3-numpy-vectorization-broadcasting--linear-algebra)
4. [Pandas: Data Wrangling, Time-Series & Feature Engineering](#4-pandas-data-wrangling-time-series--feature-engineering)
5. [Scikit-Learn, SciPy & Joblib: Leak-Free ML Pipelines](#5-scikit-learn-scipy--joblib-leak-free-ml-pipelines)
6. [PyTorch (CPU): Tensors, Custom Datasets & Training Loops](#6-pytorch-cpu-tensors-custom-datasets--training-loops)
7. [Matplotlib: Diagnostic Visualizations & Evaluation Plots](#7-matplotlib-diagnostic-visualizations--evaluation-plots)
8. [Capstone Mock Interview Challenge (End-to-End)](#8-capstone-mock-interview-challenge-end-to-end)

---

## 1. Pre-Interview Environment & Setup Protocol

During a live screen-sharing interview, smooth environment setup sets an immediate professional tone. Practice running this exact workflow in under 90 seconds.

### 1.1 Virtual Environment & CPU-Only Dependency Setup
```bash
# 1. Create and activate virtual environment (Python 3.10+)
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows PowerShell

# 2. Upgrade pip
python -m pip install --upgrade pip

# 3. Install CPU-only PyTorch first (saves ~1.5 GB disk space & downloads quickly)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 4. Install remaining core data science & ML packages
pip install numpy pandas scikit-learn scipy joblib matplotlib jupyterlab python-dotenv
```

### 1.2 Managing Configuration via `.env`
Interviewers frequently test whether you avoid hardcoding API keys, random seeds, or file paths.
```bash
# Create a .env file
cat << 'EOF' > .env
DATA_PATH=./data/dataset.csv
RANDOM_SEED=42
MODEL_OUT=./artifacts/model.joblib
EOF
```

```python
import os
from dotenv import load_dotenv

load_dotenv()  # Loads variables from .env into os.environ
SEED = int(os.getenv("RANDOM_SEED", "42"))
DATA_PATH = os.getenv("DATA_PATH", "./data/dataset.csv")
```

### 1.3 Verification One-Liner
```bash
python -c "import sys, numpy, pandas, sklearn, scipy, torch, joblib, matplotlib; print('Python:', sys.version.split()[0], '| PyTorch CPU:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
```

---

## 2. Python Core & Must-Know Data Structures

### 2.1 Master Complexity & Selection Reference

| Data Structure | Python Implementation | Average Lookup | Insert / Delete | Space | Primary Interview Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dynamic Array** | `list` | $O(1)$ by index | $O(1)$ append, $O(n)$ pop(0) | $O(n)$ | Stacks, two-pointer scans, sorting |
| **Hash Map** | `dict`, `defaultdict`, `Counter` | $O(1)$ avg, $O(n)$ worst | $O(1)$ avg | $O(n)$ | Frequency maps, caching, index lookup |
| **Ordered Hash Map** | `collections.OrderedDict` | $O(1)$ avg | $O(1)$ avg (`move_to_end`) | $O(n)$ | LRU Caches, strict order equality |
| **Hash Set** | `set`, `frozenset` | $O(1)$ avg | $O(1)$ avg | $O(n)$ | Deduplication, fast membership, set math |
| **Double-Ended Queue** | `collections.deque` | $O(n)$ by index | $O(1)$ both ends | $O(n)$ | BFS queues, sliding window max/min |
| **Min-Heap** | `heapq` (on `list`) | $O(1)$ min (`heap[0]`) | $O(\log n)$ push/pop | $O(n)$ | Top-$K$ items, merging $K$ sorted lists |
| **Thread-Safe Queue** | `queue.Queue` | N/A | $O(1)$ lock-protected | $O(n)$ | Multi-threaded producer-consumer pipelines |

---

### 2.2 Deep Dive: Hash Maps (`dict`, `defaultdict`, `Counter`, `OrderedDict`)

#### Crucial Internal Properties
* **Hashable Keys Only:** Keys must be immutable (`int`, `str`, `float`, `bool`, `tuple` of immutables). Lists, sets, and dicts raise `TypeError: unhashable type`.
* **Collision Resolution:** CPython uses **Open Addressing** with pseudo-random probing inside a compact array.
* **Resizing:** When the table reaches **~2/3 load factor**, Python allocates a larger table and rehashes keys ($O(1)$ amortized insertion).
* **Insertion Order:** Guaranteed since Python 3.7+. Use `OrderedDict` specifically when you need $O(1)$ `move_to_end()` or `popitem(last=False)` (FIFO eviction).

#### Exercise 2.1: Build an LRU Cache (Two Ways)
**Problem:** Design a Least Recently Used (LRU) cache supporting `get(key)` and `put(key, value)` in strictly $O(1)$ time.

```python
# Approach A: Using collections.OrderedDict (Cleanest for Python interviews)
from collections import OrderedDict

class LRUCacheOrderedDict:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache: OrderedDict[int, int] = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self.cache:
            return -1
        self.cache.move_to_end(key)  # Mark as most recently used
        return self.cache[key]

    def put(self, key: int, value: int) -> None:
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)  # Evict oldest (FIFO)


# Approach B: From Scratch using dict + Doubly Linked List (If built-ins are restricted)
class Node:
    def __init__(self, key: int = 0, val: int = 0):
        self.key = key
        self.val = val
        self.prev: "Node | None" = None
        self.next: "Node | None" = None

class LRUCacheScratch:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.map: dict[int, Node] = {}
        # Dummy head (LRU) and tail (MRU)
        self.head, self.tail = Node(), Node()
        self.head.next, self.tail.prev = self.tail, self.head

    def _remove(self, node: Node) -> None:
        prev_n, next_n = node.prev, node.next
        prev_n.next, next_n.prev = next_n, prev_n

    def _insert_at_tail(self, node: Node) -> None:
        prev_n = self.tail.prev
        prev_n.next = node
        node.prev = prev_n
        node.next = self.tail
        self.tail.prev = node

    def get(self, key: int) -> int:
        if key not in self.map:
            return -1
        node = self.map[key]
        self._remove(node)
        self._insert_at_tail(node)
        return node.val

    def put(self, key: int, value: int) -> None:
        if key in self.map:
            self._remove(self.map[key])
        node = Node(key, value)
        self.map[key] = node
        self._insert_at_tail(node)
        if len(self.map) > self.capacity:
            lru = self.head.next
            self._remove(lru)
            del self.map[lru.key]
```

---

### 2.3 Deep Dive: Queues (`deque`) & Heaps (`heapq`)

#### Exercise 2.2: Sliding Window Maximum ($O(N)$ Monotonic Deque)
**Problem:** Given an integer array `nums` and window size `k`, return the maximum value in every contiguous subarray of size `k`.

```python
from collections import deque

def max_sliding_window(nums: list[int], k: int) -> list[int]:
    dq: deque[int] = deque()  # Stores indices in decreasing order of values
    result: list[int] = []

    for i, num in enumerate(nums):
        # 1. Remove indices outside the current window [i - k + 1, i]
        while dq and dq[0] < i - k + 1:
            dq.popleft()

        # 2. Maintain decreasing monotonicity: pop smaller values from right
        while dq and nums[dq[-1]] <= num:
            dq.pop()

        dq.append(i)

        # 3. Record window maximum once first full window is formed
        if i >= k - 1:
            result.append(nums[dq[0]])

    return result

print(max_sliding_window([1, 3, -1, -3, 5, 3, 6, 7], k=3))  # [3, 3, 5, 5, 6, 7]
```

#### Exercise 2.3: Merge $K$ Sorted Data Streams (`heapq`)
**Problem:** Merge $K$ sorted lists of `(timestamp, event)` tuples into a single sorted stream in $O(N \log K)$ time.

```python
import heapq

def merge_sorted_streams(streams: list[list[tuple[int, str]]]) -> list[tuple[int, str]]:
    min_heap: list[tuple[int, int, int, str]] = []
    # Push first element of each non-empty stream: (timestamp, stream_idx, elem_idx, event)
    for s_idx, stream in enumerate(streams):
        if stream:
            ts, event = stream[0]
            heapq.heappush(min_heap, (ts, s_idx, 0, event))

    merged: list[tuple[int, str]] = []
    while min_heap:
        ts, s_idx, e_idx, event = heapq.heappop(min_heap)
        merged.append((ts, event))
        if e_idx + 1 < len(streams[s_idx]):
            next_ts, next_event = streams[s_idx][e_idx + 1]
            heapq.heappush(min_heap, (next_ts, s_idx, e_idx + 1, next_event))

    return merged
```

### 2.4 Most Probable Python Interview Questions
1. **Why does `heapq` only provide a min-heap?** How do you implement a max-heap in Python? *(Negate numeric keys `(-val, item)` or wrap objects with custom `__lt__`.)*
2. **Shallow Copy vs. Deep Copy (`copy.copy` vs `copy.deepcopy`):** What happens when you copy a nested list `[[1, 2], [3, 4]]` with `list.copy()`? *(Outer list is copied, inner list references are shared.)*
3. **List Multiplication Pitfall:** Why does `grid = [[0] * 3] * 3` cause bugs when setting `grid[0][0] = 1`? *(All 3 rows point to the exact same list object in memory; use `[[0] * 3 for _ in range(3)]`.)*
4. **Generators & Memory Efficiency:** Convert a batch file reader into a generator using `yield` so arbitrarily large datasets can be streamed without `MemoryError`.

---

## 3. NumPy: Vectorization, Broadcasting & Linear Algebra

### 3.1 Essential Mechanics
* **Broadcasting Alignment:** Shapes are compared trailing-dimension first (`right -> left`). Dimensions match if `dim_a == dim_b` or either is `1`.
  * Example: `(100, 1, 4)` and `(1, 5, 4)` broadcast to `(100, 5, 4)`.
* **Memory Layout (`C` vs `F` contiguous):** Slicing creates **views** (`arr[::2]` shares memory); boolean masks (`arr[arr > 0]`) and fancy integer indexing (`arr[[0, 2]]`) allocate **copies**.
* **Numerical Stability:** Always guard `log(x + eps)` and subtract `max` before `exp(x)`.

### 3.2 Practice Exercises

#### Exercise 3.1: Numerically Stable Softmax & Cross-Entropy Loss
```python
import numpy as np

def stable_softmax(logits: np.ndarray) -> np.ndarray:
    # Subtract row-wise max to prevent exp() overflow
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)

def categorical_cross_entropy(logits: np.ndarray, y_true_indices: np.ndarray) -> float:
    probs = stable_softmax(logits)
    n = logits.shape[0]
    eps = 1e-12
    # Select probability corresponding to true class for each sample
    correct_probs = probs[np.arange(n), y_true_indices]
    return float(-np.mean(np.log(np.clip(correct_probs, eps, 1.0))))

logits = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]])
targets = np.array([0, 1])
print("Probs:\n", stable_softmax(logits))
print("CE Loss:", categorical_cross_entropy(logits, targets))
```

#### Exercise 3.2: Vectorized Pairwise Cosine Similarity Matrix
**Problem:** Given matrix `A` of shape `(N, D)` and `B` of shape `(M, D)`, compute the `(N, M)` cosine similarity matrix without loops, safely handling zero-norm vectors.

```python
import numpy as np

def cosine_similarity_matrix(A: np.ndarray, B: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    # Compute L2 norms along feature axis
    norm_A = np.linalg.norm(A, axis=1, keepdims=True)  # (N, 1)
    norm_B = np.linalg.norm(B, axis=1, keepdims=True)  # (M, 1)

    A_normalized = A / np.maximum(norm_A, eps)
    B_normalized = B / np.maximum(norm_B, eps)

    return A_normalized @ B_normalized.T  # (N, M)

A = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
B = np.array([[1.0, 0.0], [1.0, 1.0]])
print(cosine_similarity_matrix(A, B))
```

#### Exercise 3.3: Implementing K-Means Clustering Step in Pure NumPy
```python
import numpy as np

def kmeans_numpy(X: np.ndarray, k: int, max_iters: int = 100, seed: int = 42):
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), size=k, replace=False)]

    for _ in range(max_iters):
        # Compute squared Euclidean distances: (N, 1, D) - (1, K, D) -> (N, K)
        dists = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=-1)
        labels = np.argmin(dists, axis=1)

        new_centroids = np.array([
            X[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
            for j in range(k)
        ])
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids

    return centroids, labels
```

### 3.3 Most Probable NumPy Interview Questions
1. **Explain `keepdims=True`:** Why is it essential when normalizing rows or subtracting row means? *(Without `keepdims=True`, `(N, D)` reduces to `(N,)`, which broadcasts across columns instead of rows or raises `ValueError: operands could not be broadcast together`.)*
2. **Matrix Multiplication (`@` / `np.matmul`) vs Element-wise (`*`) vs `np.dot`:** How do `@` and `np.dot` differ on 3D batched tensors? *(`@` performs batched 2D matrix multiplications over the last two axes; `np.dot` performs sum-product over the last axis of `A` and second-to-last axis of `B`.)*
3. **One-Hot Encoding in 1 line of NumPy:** `np.eye(num_classes)[labels]`.

---

## 4. Pandas: Data Wrangling, Time-Series & Feature Engineering

### 4.1 High-Performance Idioms
* **Vectorized Conditional Logic:** Use `np.where(cond, a, b)` for 2 branches and `np.select(cond_list, choice_list, default)` for multiple branches—never `.apply(..., axis=1)` for arithmetic.
* **Group-Aware Transformations:**
  * `df.groupby("g")["x"].agg(["mean", "std"])` -> Collapses to 1 row per group.
  * `df.groupby("g")["x"].transform("mean")` -> Returns a Series aligned to the original index (ideal for imputation and group z-scores).

### 4.2 Practice Exercises

#### Exercise 4.1: Sessionization & Rolling Window Feature Engineering
**Problem:** Given user clickstream logs (`user_id`, `timestamp`, `page`, `spend`), assign a new `session_id` whenever a user is inactive for **more than 30 minutes**, compute each event's **time since previous event**, and compute each user's **rolling 3-event average spend**.

```python
import pandas as pd
import numpy as np

df = pd.DataFrame({
    "user_id": ["u1", "u1", "u1", "u1", "u2", "u2"],
    "timestamp": pd.to_datetime([
        "2026-05-01 10:00:00",
        "2026-05-01 10:12:00",
        "2026-05-01 11:05:00",  # >30 min gap -> new session
        "2026-05-01 11:15:00",
        "2026-05-01 09:00:00",
        "2026-05-01 09:20:00",
    ]),
    "spend": [10.0, 20.0, 50.0, 30.0, 15.0, 25.0]
})

# 1. Always sort by user and timestamp first
df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

# 2. Time delta since user's previous event
df["mins_since_prev"] = (
    df.groupby("user_id")["timestamp"]
      .diff()
      .dt.total_seconds()
      .div(60.0)
)

# 3. Session boundary flag (first event or >30 mins inactivity)
new_session = (df["mins_since_prev"].isna()) | (df["mins_since_prev"] > 30)
df["user_session_id"] = new_session.groupby(df["user_id"]).cumsum()

# 4. Rolling 3-event average spend per user
df["rolling_3_spend"] = (
    df.groupby("user_id")["spend"]
      .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
)

print(df)
```

#### Exercise 4.2: Point-in-Time Join (`pd.merge_asof`) Without Future Data Leakage
**Problem:** Join each credit card `transaction` with the user's most recent `risk_score` recorded **at or before** the transaction timestamp.

```python
transactions = pd.DataFrame({
    "user_id": [1, 1, 2],
    "tx_time": pd.to_datetime(["2026-05-01 10:05", "2026-05-01 10:30", "2026-05-01 10:15"]),
    "amount": [120.0, 450.0, 80.0]
}).sort_values("tx_time")

risk_scores = pd.DataFrame({
    "user_id": [1, 1, 2],
    "score_time": pd.to_datetime(["2026-05-01 10:00", "2026-05-01 10:20", "2026-05-01 10:25"]),
    "risk_score": [0.12, 0.85, 0.40]
}).sort_values("score_time")

# Backward as-of join ensures no future leakage (user 2 at 10:15 gets NaN, not 10:25 score)
joined = pd.merge_asof(
    transactions,
    risk_scores,
    left_on="tx_time",
    right_on="score_time",
    by="user_id",
    direction="backward"
)
print(joined)
```

### 4.3 Most Probable Pandas Interview Questions
1. **What causes `SettingWithCopyWarning` and how do you fix it?** *(Chained indexing like `df[df.a > 0]["b"] = 1` may write to a temporary copy. Fix with `df.loc[df["a"] > 0, "b"] = 1` or explicit `.copy()`.)*
2. **Difference between `merge`, `join`, and `concat`:** *(`merge` joins on arbitrary columns/keys like SQL; `join` defaults to index-on-index joins; `concat` stacks DataFrames vertically `axis=0` or horizontally `axis=1`.)*
3. **Handling High-Cardinality Categoricals:** Why avoid `pd.get_dummies()` in production ML pipelines? *(Test data may lack categories seen in train or introduce unseen categories, causing column mismatch; use `sklearn.preprocessing.OneHotEncoder(handle_unknown="ignore")` instead.)*

---

## 5. Scikit-Learn, SciPy & Joblib: Leak-Free ML Pipelines

### 5.1 Core Design Principles
1. **Zero Data Leakage:** Split data (`train_test_split` or `StratifiedKFold`) **before** computing imputation statistics, scaling parameters, target encodings, or feature selection.
2. **Custom Transformers:** Inherit from `BaseEstimator` and `TransformerMixin` so custom feature engineering plugs directly into `Pipeline` and `GridSearchCV`.
3. **Imbalanced Metrics:** Accuracy is misleading on skewed datasets. Optimize **PR-AUC** (`average_precision_score`), **ROC-AUC**, or tune classification thresholds on validation folds to maximize **$F_1$** or business cost.

### 5.2 Practice Exercises

#### Exercise 5.1: Custom Transformer + `ColumnTransformer` + Threshold Tuning + `joblib`
```python
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Custom Scikit-Learn Transformer for domain ratios
class RatioFeatureAdder(BaseEstimator, TransformerMixin):
    def __init__(self, eps: float = 1e-5):
        self.eps = eps

    def fit(self, X: pd.DataFrame, y=None):
        return self  # Stateless transformer

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        X_out["debt_to_income"] = X_out["debt"] / (X_out["income"] + self.eps)
        return X_out

# 2. Generate synthetic imbalanced dataset
rng = np.random.default_rng(42)
n = 600
df = pd.DataFrame({
    "income": rng.normal(60000, 15000, n),
    "debt": rng.normal(15000, 8000, n),
    "age": rng.integers(21, 70, n).astype(float),
    "region": rng.choice(["North", "South", "East", "West"], n),
    "default": rng.choice([0, 1], size=n, p=[0.88, 0.12])
})
df.loc[rng.choice(n, 30, replace=False), "age"] = np.nan

X = df.drop(columns=["default"])
y = df["default"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3. Build unified preprocessing & model pipeline
num_features = ["income", "debt", "age", "debt_to_income"]
cat_features = ["region"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features)
    ]
)

pipeline = Pipeline([
    ("feature_eng", RatioFeatureAdder()),
    ("prep", preprocessor),
    ("clf", HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, random_state=42))
])

# 4. Out-of-fold probability predictions to tune decision threshold without leakage
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_probs = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

precisions, recalls, thresholds = precision_recall_curve(y_train, oof_probs)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
best_idx = np.argmax(f1_scores[:-1])
best_threshold = float(thresholds[best_idx])

# 5. Fit final pipeline on full training set & evaluate on test set
pipeline.fit(X_train, y_train)
test_probs = pipeline.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= best_threshold).astype(int)

print(f"Optimal Threshold: {best_threshold:.3f}")
print(f"Test PR-AUC: {average_precision_score(y_test, test_probs):.4f}")
print(f"Test F1 at Optimal Threshold: {f1_score(y_test, test_preds):.4f}")

# 6. Persist artifact with joblib
joblib.dump({"pipeline": pipeline, "threshold": best_threshold}, "temp/credit_model.joblib")
```

#### Exercise 5.2: SciPy Sparse Matrices & Statistical Hypothesis Testing
Interviews often include `scipy.sparse` (for TF-IDF / user-item matrices) and `scipy.stats` (for A/B testing or drift detection).

```python
from scipy import sparse, stats
import numpy as np

# 1. Sparse CSR matrix operations (memory efficient for high-dimensional data)
row = np.array([0, 0, 1, 2, 2])
col = np.array([0, 2, 1, 0, 2])
data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
csr = sparse.csr_matrix((data, (row, col)), shape=(3, 3))

# 2. Two-sample KS test (detecting covariate drift between train and production features)
train_feature = np.random.normal(0, 1, 1000)
prod_feature = np.random.normal(0.4, 1.2, 1000)
ks_stat, p_value = stats.ks_2samp(train_feature, prod_feature)
print(f"KS Statistic: {ks_stat:.4f}, p-value: {p_value:.4e} -> Drift detected: {p_value < 0.05}")
```

### 5.3 Most Probable Scikit-Learn & SciPy Questions
1. **Why is `joblib` preferred over Python's `pickle` for Scikit-Learn models?** *(`joblib` optimizes serialization of large internal NumPy arrays with memory mapping and compression.)*
2. **Explain L1 (Lasso) vs L2 (Ridge) regularization:** *(L1 adds $\lambda \sum |w_i|$, producing sparse weights and performing automatic feature selection; L2 adds $\lambda \sum w_i^2$, shrinking weights smoothly and handling multicollinearity.)*
3. **Bias-Variance Trade-off in Gradient Boosting vs Random Forest:** *(Random Forest builds deep independent trees in parallel to reduce variance via bagging; Gradient Boosting builds shallow trees sequentially to reduce bias by fitting residual gradients.)*

---

## 6. PyTorch (CPU): Tensors, Custom Datasets & Training Loops

### 6.1 CPU-Specific Best Practices & Autograd Rules
* **Device Agnosticism:** Always define `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` so code runs seamlessly on CPU-only interview laptops and GPU servers.
* **The Canonical 5-Step Training Loop:**
  1. `optimizer.zero_grad(set_to_none=True)` (faster than zeroing tensors in memory)
  2. `outputs = model(x)`
  3. `loss = criterion(outputs, y)`
  4. `loss.backward()`
  5. `optimizer.step()`
* **Inference Safety:** Always call `model.eval()` and wrap evaluation in `with torch.inference_mode():` (or `torch.no_grad()`).

### 6.2 Practice Exercises

#### Exercise 6.1: Custom Variable-Length Sequence Dataset with `collate_fn` Padding
**Problem:** Build a PyTorch `Dataset` and `DataLoader` for variable-length integer token sequences, padding each mini-batch dynamically to the longest sequence in that batch.

```python
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

class VariableSeqDataset(Dataset):
    def __init__(self, sequences: list[list[int]], labels: list[int]):
        self.sequences = [torch.tensor(seq, dtype=torch.long) for seq in sequences]
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.labels[idx]

def dynamic_pad_collate(batch):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    # Pad sequences to max length in this batch: shape (batch_size, max_batch_len)
    padded_seqs = pad_sequence(seqs, batch_first=True, padding_value=0)
    return padded_seqs, lengths, torch.stack(labels)

seqs = [[10, 22, 35], [4, 9], [7, 8, 12, 99, 3], [15]]
labels = [1, 0, 1, 0]

loader = DataLoader(
    VariableSeqDataset(seqs, labels),
    batch_size=2,
    shuffle=True,
    collate_fn=dynamic_pad_collate
)

for padded_x, lengths, y in loader:
    print("Padded Batch Shape:", padded_x.shape, "| Lengths:", lengths.tolist(), "| Labels:", y.tolist())
```

#### Exercise 6.2: Complete CPU Classifier with Masked Mean Pooling, Gradient Clipping & Checkpointing
```python
import torch
import torch.nn as nn

class MaskedTextClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (B, T)
        mask = (input_ids != 0).unsqueeze(-1).float()  # (B, T, 1)
        embeds = self.embedding(input_ids)             # (B, T, E)
        # Masked mean pooling ignores padding tokens
        summed = torch.sum(embeds * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        pooled = summed / counts                       # (B, E)
        return self.fc(pooled).squeeze(-1)             # (B,) raw logits

# Training snippet
torch.manual_seed(42)
device = torch.device("cpu")
model = MaskedTextClassifier(vocab_size=100, embed_dim=16, hidden_dim=32).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
criterion = nn.BCEWithLogitsLoss()

for epoch in range(5):
    model.train()
    epoch_loss = 0.0
    for padded_x, _, y in loader:
        padded_x, y = padded_x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(padded_x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        epoch_loss += loss.item() * len(y)

# Save & load weights cleanly via state_dict
torch.save(model.state_dict(), "temp/classifier_weights.pt")
model.load_state_dict(torch.load("temp/classifier_weights.pt", map_location=device, weights_only=True))
```

#### Exercise 6.3: Implementing Custom Focal Loss in PyTorch (Common ML Role Question)
```python
class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * ((1 - p_t) ** self.gamma)
        return torch.mean(focal_weight * bce)
```

### 6.3 Most Probable PyTorch Interview Questions
1. **Why save `model.state_dict()` instead of `torch.save(model)`?** *(Pickling the entire model binds it to exact directory paths and class definitions; `state_dict()` only saves parameter tensors.)*
2. **Explain `.detach()`, `.clone()`, and `.item()`:** *(`.detach()` shares memory but removes the tensor from the autograd graph; `.clone()` allocates new memory while preserving autograd; `.item()` extracts a 0D scalar tensor as a Python float/int.)*
3. **Why does `BatchNorm1d` fail with `batch_size=1` during training?** *(Batch variance across 1 sample is 0/undefined; either use `drop_last=True` in `DataLoader` or replace with `LayerNorm`.)*
4. **In-place operations error (`RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`):** *(Avoid `x += 1` or `relu_(x)` on tensors needed for backward pass.)*

---

## 7. Matplotlib: Diagnostic Visualizations & Evaluation Plots

### 7.1 Interview Standards
* Always use the **Object-Oriented API** (`fig, axes = plt.subplots(...)`), never global `plt.plot()`.
* Always call `plt.tight_layout()` and `fig.savefig(..., bbox_inches="tight")` **before** `plt.show()`.

### 7.2 Practice Exercise: 2x2 Model Diagnostics Dashboard
```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

rng = np.random.default_rng(42)
epochs = np.arange(1, 21)
train_loss = 0.9 * np.exp(-0.18 * epochs) + 0.12 + rng.normal(0, 0.01, 20)
val_loss = 0.95 * np.exp(-0.14 * epochs) + 0.18 + rng.normal(0, 0.015, 20)

y_true = rng.choice([0, 1], size=300, p=[0.8, 0.2])
y_scores = np.clip(y_true * 0.55 + rng.normal(0.25, 0.2, 300), 0.01, 0.99)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# 1. Learning Curves
axes[0, 0].plot(epochs, train_loss, marker="o", markersize=4, label="Train Loss")
axes[0, 0].plot(epochs, val_loss, marker="s", markersize=4, linestyle="--", label="Val Loss")
axes[0, 0].set_title("1. Training vs. Validation Loss")
axes[0, 0].set_xlabel("Epoch")
axes[0, 0].set_ylabel("BCE Loss")
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. ROC Curve
fpr, tpr, _ = roc_curve(y_true, y_scores)
roc_auc = auc(fpr, tpr)
axes[0, 1].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
axes[0, 1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline")
axes[0, 1].set_title("2. ROC Curve")
axes[0, 1].set_xlabel("False Positive Rate")
axes[0, 1].set_ylabel("True Positive Rate")
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Precision-Recall Curve
prec, rec, _ = precision_recall_curve(y_true, y_scores)
pr_auc = average_precision_score(y_true, y_scores)
axes[1, 0].plot(rec, prec, color="darkorange", label=f"PR-AUC = {pr_auc:.3f}")
axes[1, 0].set_title("3. Precision-Recall Curve")
axes[1, 0].set_xlabel("Recall")
axes[1, 0].set_ylabel("Precision")
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 4. Predicted Score Distribution by Class
axes[1, 1].hist(y_scores[y_true == 0], bins=20, alpha=0.6, label="Class 0 (Negative)", density=True)
axes[1, 1].hist(y_scores[y_true == 1], bins=20, alpha=0.6, label="Class 1 (Positive)", density=True)
axes[1, 1].set_title("4. Predicted Probability Separation")
axes[1, 1].set_xlabel("Predicted Probability")
axes[1, 1].set_ylabel("Density")
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig("temp/model_diagnostics.png", dpi=150, bbox_inches="tight")
plt.close(fig)
```

---

## 8. Capstone Mock Interview Challenge (End-to-End)

### Problem Statement (60-Minute Simulation)
You are given raw user activity events and fraud labels:
1. **Python DSA:** Deduplicate raw events `(event_id, user_id, timestamp, amount)` by `event_id` while preserving chronological order.
2. **Pandas:** Engineer per-user rolling 24-hour transaction count and ratio of current transaction amount to the user's historical mean amount (strictly causal—no future leakage).
3. **NumPy:** Compute pairwise cosine similarity between user behavioral feature vectors to flag accounts with near-identical patterns (`similarity > 0.98`).
4. **Scikit-Learn / PyTorch:** Train a binary classifier on CPU, evaluate PR-AUC, plot the Precision-Recall curve with Matplotlib, and save the trained model artifact with `joblib` / `torch.save`.

### Reference Solution Blueprint
```python
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, PrecisionRecallDisplay

# Step 1: O(N) Event Deduplication preserving order
def deduplicate_events(events: list[dict]) -> list[dict]:
    seen_ids: set[str] = set()
    unique_events: list[dict] = []
    for ev in events:
        if ev["event_id"] not in seen_ids:
            seen_ids.add(ev["event_id"])
            unique_events.append(ev)
    return unique_events

# Step 2: Causal Feature Engineering in Pandas
raw_events = [
    {"event_id": "e1", "user_id": "u1", "ts": "2026-06-01 08:00:00", "amount": 50.0, "is_fraud": 0},
    {"event_id": "e1", "user_id": "u1", "ts": "2026-06-01 08:00:00", "amount": 50.0, "is_fraud": 0},  # dup
    {"event_id": "e2", "user_id": "u1", "ts": "2026-06-01 09:00:00", "amount": 55.0, "is_fraud": 0},
    {"event_id": "e3", "user_id": "u1", "ts": "2026-06-01 09:30:00", "amount": 900.0, "is_fraud": 1},
    {"event_id": "e4", "user_id": "u2", "ts": "2026-06-01 10:00:00", "amount": 40.0, "is_fraud": 0},
    {"event_id": "e5", "user_id": "u2", "ts": "2026-06-01 11:00:00", "amount": 45.0, "is_fraud": 0},
    {"event_id": "e6", "user_id": "u2", "ts": "2026-06-01 11:10:00", "amount": 850.0, "is_fraud": 1},
]

df = pd.DataFrame(deduplicate_events(raw_events))
df["ts"] = pd.to_datetime(df["ts"])
df = df.sort_values(["user_id", "ts"]).reset_index(drop=True)

# Strictly causal expanding mean (shifted by 1 so current row doesn't leak into its own mean)
prior_mean = df.groupby("user_id")["amount"].transform(lambda s: s.expanding().mean().shift(1))
df["amount_to_prior_mean"] = (df["amount"] / prior_mean).fillna(1.0)

# Step 3: Train/Test Split & Scikit-Learn Pipeline
features = ["amount", "amount_to_prior_mean"]
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["is_fraud"], test_size=0.33, stratify=df["is_fraud"], random_state=42
)

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", random_state=42))
])
pipe.fit(X_train, y_train)

probs = pipe.predict_proba(X_test)[:, 1]
print("Test PR-AUC:", average_precision_score(y_test, probs))
joblib.dump(pipe, "temp/fraud_baseline.joblib")
```
