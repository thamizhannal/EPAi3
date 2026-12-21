# Python & ML Coding Interview Prep

Covers: Python data structures, NumPy, pandas, scikit-learn, PyTorch, Matplotlib.
Each section has **concepts**, **cheat-sheet code**, **exercises** (solutions in collapsible blocks), and **likely interview questions**.

Try each exercise yourself before opening the solution.

---

## 0. Environment Setup (do this first)

Requirements: Python 3.10+, about 2 GB disk (mostly PyTorch), no GPU needed.

```bash
# 1. Create and activate a virtual environment
python3.10 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) CPU-only PyTorch to save space
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`requirements.txt`:

```text
numpy
pandas
scikit-learn
scipy
torch
joblib
matplotlib
jupyterlab
python-dotenv
```

`.env` file (store secrets here, never commit it):

```bash
# .env
API_KEY=your_key_here
```

```python
# load it in code
from dotenv import load_dotenv
import os
load_dotenv()
api_key = os.getenv("API_KEY")
```

Environment check script:

```python
import sys
import numpy, pandas, sklearn, scipy, torch, matplotlib, joblib

print("Python", sys.version.split()[0])
for m in [numpy, pandas, sklearn, scipy, torch, matplotlib, joblib]:
    print(f"{m.__name__:12s} {m.__version__}")
```

---

## 1. Core Python Data Structures

### 1.1 Complexity cheat sheet

| Structure | Access | Search (`in`) | Insert/Delete | Notes |
|---|---|---|---|---|
| `list` | O(1) by index | O(n) | append O(1), insert(0) O(n) | Dynamic array |
| `tuple` | O(1) | O(n) | — | Immutable, hashable |
| `dict` | O(1) avg | O(1) avg | O(1) avg | Insertion-ordered (3.7+) |
| `set` | — | O(1) avg | O(1) avg | Unique, unordered |
| `deque` | O(1) at ends | O(n) | O(1) at ends | `collections.deque` |
| `heapq` | O(1) min | — | push/pop O(log n) | Min-heap on list |

### 1.2 Lists, slicing, comprehensions

```python
nums = [5, 3, 8, 1]
nums.append(9)           # [5, 3, 8, 1, 9]
nums.insert(0, 7)        # [7, 5, 3, 8, 1, 9]
nums.pop()               # removes last
nums[1:4]                # slice: [5, 3, 8]
nums[::-1]               # reversed copy
sorted(nums)             # returns new list
nums.sort(reverse=True)  # in place
squares = [x*x for x in range(10) if x % 2 == 0]
```

**Sorting with a key:**

```python
people = [("ann", 31), ("bob", 25)]
people.sort(key=lambda p: p[1])   # by age
```

### 1.3 Dicts

```python
from collections import defaultdict, Counter

d = {"a": 1}
d.get("z", 0)                       # safe lookup, default 0
d.setdefault("b", []).append(2)     # create-if-missing

groups = defaultdict(list)          # no KeyError
groups["x"].append(1)

c = Counter("mississippi")          # Counter({'i': 4, 's': 4, 'p': 2, 'm': 1})
c.most_common(2)                    # [('i', 4), ('s', 4)]
```

### 1.4 Sets

```python
a, b = {1, 2, 3}, {2, 3, 4}
a | b, a & b, a - b, a ^ b          # union, intersection, difference, symmetric diff
```

### 1.5 Tuples, namedtuple, dataclass

```python
from collections import namedtuple
from dataclasses import dataclass

Point = namedtuple("Point", ["x", "y"])
p = Point(1, 2); p.x

@dataclass
class Employee:
    name: str
    salary: float = 0.0
```

### 1.6 Strings

```python
s = "  Hello, World  "
s.strip().lower().split(", ")       # ['hello', 'world']
" ".join(["a", "b"])                # 'a b'
s[::-1]                             # reverse
f"{3.14159:.2f}"                    # '3.14'
```

### 1.7 deque, heapq, bisect

```python
from collections import deque
import heapq, bisect

q = deque([1, 2]); q.appendleft(0); q.pop()    # O(1) both ends

h = []
heapq.heappush(h, 5); heapq.heappush(h, 1)
heapq.heappop(h)                                  # 1 (smallest)
heapq.nlargest(3, [4, 9, 2, 7])                   # [9, 7, 4]

arr = [1, 3, 5, 7]
bisect.bisect_left(arr, 5)                        # 2 (insertion index)
```

### 1.8 Functions, generators, misc

```python
def f(*args, **kwargs):
    return args, kwargs

def gen(n):                  # generator: lazy, memory-efficient
    for i in range(n):
        yield i * i

sum(gen(5))                  # 0+1+4+9+16 = 30

list(map(lambda x: x+1, [1,2]))
list(filter(lambda x: x > 1, [1,2,3]))
```

**Mutable default argument trap:**

```python
def bad(x, acc=[]):     # the list is shared across calls
    acc.append(x)
    return acc

def good(x, acc=None):
    if acc is None:
        acc = []
    acc.append(x)
    return acc
```

**Shallow vs deep copy:**

```python
import copy
a = [[1, 2], [3]]
b = a.copy()            # shallow: inner lists shared
c = copy.deepcopy(a)    # fully independent
```

---

### 1.9 Python exercises

**Ex 1. Two Sum.** Return indices of the two numbers that add to `target`. Aim for O(n).

<details><summary>Solution</summary>

```python
def two_sum(nums, target):
    seen = {}                       # value -> index
    for i, x in enumerate(nums):
        if target - x in seen:
            return [seen[target - x], i]
        seen[x] = i
    return []

two_sum([2, 7, 11, 15], 9)          # [0, 1]
```
Time O(n), space O(n).
</details>

**Ex 2. Remove duplicates, keep order.**

<details><summary>Solution</summary>

```python
def dedupe(xs):
    return list(dict.fromkeys(xs))   # dicts keep insertion order

dedupe([3, 1, 3, 2, 1])               # [3, 1, 2]
```
</details>

**Ex 3. Group anagrams.** `["eat","tea","tan","ate","nat","bat"]` → groups.

<details><summary>Solution</summary>

```python
from collections import defaultdict

def group_anagrams(words):
    groups = defaultdict(list)
    for w in words:
        groups["".join(sorted(w))].append(w)
    return list(groups.values())
```
Time O(n · k log k), where k is the max word length.
</details>

**Ex 4. Top-k frequent elements.**

<details><summary>Solution</summary>

```python
from collections import Counter

def top_k_frequent(nums, k):
    return [x for x, _ in Counter(nums).most_common(k)]
```
Follow-up: do it in O(n log k) with `heapq.nlargest`, or O(n) with bucket sort.
</details>

**Ex 5. Valid parentheses.** `"()[]{}"` → True, `"(]"` → False.

<details><summary>Solution</summary>

```python
def is_valid(s):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for c in s:
        if c in pairs:
            if not stack or stack.pop() != pairs[c]:
                return False
        else:
            stack.append(c)
    return not stack
```
</details>

**Ex 6. Sliding window maximum.** Max of every window of size k, in O(n).

<details><summary>Solution</summary>

```python
from collections import deque

def max_sliding_window(nums, k):
    dq, out = deque(), []           # dq holds indices, values decreasing
    for i, x in enumerate(nums):
        while dq and dq[0] <= i - k:    # drop index that left the window
            dq.popleft()
        while dq and nums[dq[-1]] <= x:  # drop smaller values
            dq.pop()
        dq.append(i)
        if i >= k - 1:
            out.append(nums[dq[0]])
    return out

max_sliding_window([1,3,-1,-3,5,3,6,7], 3)  # [3,3,5,5,6,7]
```
</details>

**Ex 7. Merge k sorted lists** using a heap.

<details><summary>Solution</summary>

```python
import heapq

def merge_k_sorted(lists):
    heap = []
    for i, lst in enumerate(lists):
        if lst:
            heapq.heappush(heap, (lst[0], i, 0))  # (value, list idx, element idx)
    out = []
    while heap:
        val, i, j = heapq.heappop(heap)
        out.append(val)
        if j + 1 < len(lists[i]):
            heapq.heappush(heap, (lists[i][j + 1], i, j + 1))
    return out

merge_k_sorted([[1,4,5],[1,3,4],[2,6]])   # [1,1,2,3,4,4,5,6]
```
Time O(N log k).
</details>

**Ex 8. Reverse a singly linked list.**

<details><summary>Solution</summary>

```python
class Node:
    def __init__(self, val, nxt=None):
        self.val, self.next = val, nxt

def reverse_list(head):
    prev = None
    while head:
        # RHS is evaluated first using the old values, so this is safe
        head.next, prev, head = prev, head, head.next
    return prev
```
</details>

**Ex 9. BFS shortest path in an unweighted graph** (adjacency dict).

<details><summary>Solution</summary>

```python
from collections import deque

def bfs_shortest_path(graph, start, goal):
    q = deque([(start, [start])])
    seen = {start}
    while q:
        node, path = q.popleft()
        if node == goal:
            return path
        for nb in graph.get(node, []):
            if nb not in seen:
                seen.add(nb)
                q.append((nb, path + [nb]))
    return None

g = {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}
bfs_shortest_path(g, "A", "D")     # ['A', 'B', 'D']
```
</details>

**Ex 10. Longest consecutive sequence** in an unsorted list, O(n).

<details><summary>Solution</summary>

```python
def longest_consecutive(nums):
    s = set(nums)
    best = 0
    for x in s:
        if x - 1 not in s:          # only start counting at sequence beginnings
            length = 1
            while x + length in s:
                length += 1
            best = max(best, length)
    return best

longest_consecutive([100,4,200,1,3,2])   # 4
```
</details>

### 1.10 Python interview questions

1. What is the difference between `list` and `tuple`? When would you use each?
2. `is` vs `==`? Give an example where they differ. (Hint: small int caching, `None` checks.)
3. How does a dict work internally? What is average vs worst-case lookup?
4. Why are mutable default arguments dangerous?
5. Shallow vs deep copy. Show an example.
6. What is a generator? Why use it over a list for large data?
7. What is the GIL, and how does it affect threading vs multiprocessing?
8. What are `*args` and `**kwargs`?
9. What makes an object hashable? Why must dict keys be hashable?
10. Explain list comprehensions vs `map`/`filter`. Which is more Pythonic?
11. What is a decorator? Write a timing decorator.
12. How do you handle exceptions and context managers (`with`)? Write a custom context manager.

---

## 2. NumPy

### 2.1 Core concepts

- `ndarray` is a homogeneous, contiguous block of memory with `shape` and `dtype`.
- **Vectorization**: operate on whole arrays, avoid Python loops.
- **Broadcasting**: shapes are aligned from the right; a dimension of size 1 stretches to match.
- **Views vs copies**: basic slicing returns a view (shares memory). Boolean/fancy indexing returns a copy.
- **Axis**: `axis=0` reduces over rows (per column), `axis=1` reduces over columns (per row).

### 2.2 Cheat sheet

```python
import numpy as np

a = np.array([[1, 2, 3], [4, 5, 6]])
a.shape, a.dtype, a.ndim          # (2, 3), int64, 2
np.zeros((2, 3)); np.ones((2,2)); np.eye(3)
np.arange(0, 10, 2); np.linspace(0, 1, 5)
np.random.default_rng(42).normal(size=(3, 3))   # modern RNG API

a.reshape(3, 2)                   # -1 means infer: a.reshape(-1, 2)
a.T; a.flatten(); a.ravel()       # ravel may return a view

a[a > 2]                          # boolean mask -> 1-D copy
np.where(a > 2, a, 0)             # conditional
a.sum(axis=0); a.mean(axis=1); a.max(); a.argmax()

# Broadcasting
a + np.array([10, 20, 30])        # adds row-wise
a[:, None] + np.array([1, 2])     # outer-style via new axis

# Linear algebra
A = np.array([[3., 1.], [1., 2.]])
b = np.array([9., 8.])
np.linalg.solve(A, b)             # solves Ax = b
A @ A.T                           # matrix multiply
np.linalg.inv(A); np.linalg.norm(b)

np.unique(a, return_counts=True)
np.argsort(x); np.argpartition(x, k)   # argpartition: fast top-k indices
np.einsum("ij,jk->ik", A, A)      # flexible tensor contraction
```

**Views vs copies:**

```python
x = np.arange(5)
y = x[1:4]       # view
y[0] = 99        # changes x too
z = x[x > 2]     # copy
z[0] = -1        # x unchanged
```

### 2.3 NumPy exercises

**Ex 1. Standardize each column** (z-score) of a matrix `X` of shape (n, d) without loops.

<details><summary>Solution</summary>

```python
def standardize(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)
```
Watch out: guard against zero std if the data can contain constant columns.
</details>

**Ex 2. Pairwise Euclidean distances** between `A` (m, d) and `B` (n, d), giving an (m, n) matrix, no loops.

<details><summary>Solution</summary>

```python
def pairwise_dist(A, B):
    diff = A[:, None, :] - B[None, :, :]     # (m, n, d) via broadcasting
    return np.sqrt((diff ** 2).sum(axis=-1))

# Faster and more memory-friendly alternative:
# ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
def pairwise_dist_fast(A, B):
    sq = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.sqrt(np.maximum(sq, 0))        # clip tiny negatives from rounding
```
</details>

**Ex 3. Cosine similarity matrix** for row vectors.

<details><summary>Solution</summary>

```python
def cosine_sim(X):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    return Xn @ Xn.T
```
</details>

**Ex 4. One-hot encoding** of integer labels `y` with `k` classes.

<details><summary>Solution</summary>

```python
def one_hot(y, k):
    return np.eye(k)[y]

one_hot(np.array([0, 2, 1]), 3)
# [[1,0,0],[0,0,1],[0,1,0]]
```
</details>

**Ex 5. Moving average** with window `k`.

<details><summary>Solution</summary>

```python
def moving_average(x, k):
    return np.convolve(x, np.ones(k) / k, mode="valid")

# Alternative via cumulative sum (O(n))
def moving_average_cs(x, k):
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[k:] - c[:-k]) / k
```
</details>

**Ex 6. Numerically stable softmax**, row-wise, for a 2-D array.

<details><summary>Solution</summary>

```python
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))   # subtract max to avoid overflow
    return e / e.sum(axis=1, keepdims=True)
```
</details>

**Ex 7. Closed-form linear regression** with a bias term, using the normal equation.

<details><summary>Solution</summary>

```python
def fit_linear(X, y):
    Xb = np.hstack([np.ones((X.shape[0], 1)), X])   # add bias column
    # Solve (X^T X) w = X^T y. Prefer solve over inv for stability.
    w = np.linalg.solve(Xb.T @ Xb, Xb.T @ y)
    return w                                          # w[0] = intercept

def predict_linear(X, w):
    return np.hstack([np.ones((X.shape[0], 1)), X]) @ w
```
</details>

**Ex 8. Top-k indices** of a large array, without a full sort.

<details><summary>Solution</summary>

```python
def top_k_idx(x, k):
    idx = np.argpartition(-x, k)[:k]     # unordered top-k in O(n)
    return idx[np.argsort(-x[idx])]      # sort just those k
```
</details>

**Ex 9. Gradient descent** on mean squared error for linear regression (vectorized).

<details><summary>Solution</summary>

```python
def gd_linear(X, y, lr=0.1, epochs=500):
    n, d = X.shape
    w = np.zeros(d)
    for _ in range(epochs):
        grad = (2 / n) * X.T @ (X @ w - y)   # gradient of MSE
        w -= lr * grad
    return w
```
</details>

### 2.4 NumPy interview questions

1. What is broadcasting? Give the rules and an example that fails.
2. What is the difference between a view and a copy? How can you tell? (`np.shares_memory`, `.base`)
3. What does `axis=0` vs `axis=1` mean in `sum`?
4. Why is NumPy faster than a Python loop? (Contiguous memory, C loops, SIMD, no boxing.)
5. `np.linalg.solve` vs `np.linalg.inv`: which and why?
6. `np.dot` vs `*` vs `@`?
7. How would you vectorize an `if/else` per element? (`np.where`, `np.select`)
8. What is `dtype` overflow? Example: `np.uint8` wrapping at 255.
9. Why is `np.argpartition` useful?
10. What is the memory layout (C vs Fortran order), and why does it matter?

---

## 3. pandas

### 3.1 Core concepts

- **Series**: 1-D labeled array. **DataFrame**: 2-D table of Series sharing an index.
- `loc` is label-based. `iloc` is integer position-based.
- Prefer **vectorized** operations and `groupby`/`merge` over row-wise `apply` or `iterrows`.
- Avoid chained indexing (`df[df.a>1]['b'] = 0`). Use `df.loc[mask, 'b'] = 0`.

### 3.2 Cheat sheet

```python
import pandas as pd
import numpy as np

df = pd.read_csv("data.csv", parse_dates=["date"])
df = pd.DataFrame({"name": ["Ann", "Bob", "Cy"],
                   "dept": ["HR", "IT", "IT"],
                   "salary": [50000, 72000, np.nan]})

df.head(); df.info(); df.describe(include="all")
df.shape; df.columns; df.dtypes; df.isna().sum()

df.loc[df["salary"] > 55000, ["name", "salary"]]
df.iloc[0:2, 1:3]
df["bonus"] = df["salary"] * 0.1            # new column, vectorized
df.rename(columns={"salary": "pay"})
df.drop(columns=["bonus"])
df.sort_values(["dept", "salary"], ascending=[True, False])

# Missing data
df["salary"].fillna(df["salary"].median())
df.dropna(subset=["salary"])

# Group / aggregate
df.groupby("dept")["salary"].agg(["mean", "max", "count"])
df.groupby("dept").agg(avg=("salary", "mean"), n=("name", "size"))

# Merge (SQL-style joins)
pd.merge(left, right, on="id", how="left")   # inner/left/right/outer

# Reshape
pd.pivot_table(df, index="dept", values="salary", aggfunc="mean")
pd.get_dummies(df, columns=["dept"])
pd.concat([df1, df2], axis=0, ignore_index=True)

# Value counts and uniques
df["dept"].value_counts(normalize=True)

# Time series
ts = df.set_index("date").sort_index()
ts["value"].resample("D").sum()
ts["value"].rolling(7).mean()

# Strings and categories
df["name"].str.lower().str.contains("an")
df["dept"] = df["dept"].astype("category")
```

### 3.3 pandas exercises

Use this sample data for the exercises:

```python
df = pd.DataFrame({
    "emp": ["A","B","C","D","E","F"],
    "dept": ["HR","IT","IT","HR","Sales","IT"],
    "salary": [50, 80, 75, np.nan, 60, 90],
    "start": pd.to_datetime(["2020-01-05","2021-03-01","2019-07-15",
                             "2022-06-10","2020-11-20","2018-02-02"]),
})
```

**Ex 1. Top 2 earners per department.**

<details><summary>Solution</summary>

```python
top2 = (df.sort_values("salary", ascending=False)
          .groupby("dept")
          .head(2))
```
</details>

**Ex 2. Impute missing salary with the department median** (not the global median).

<details><summary>Solution</summary>

```python
df["salary"] = df["salary"].fillna(
    df.groupby("dept")["salary"].transform("median")
)
```
`transform` returns a Series aligned to the original index, which makes this a clean one-liner.
</details>

**Ex 3. Per-department z-score of salary.**

<details><summary>Solution</summary>

```python
df["z"] = df.groupby("dept")["salary"].transform(
    lambda s: (s - s.mean()) / s.std()
)
```
</details>

**Ex 4. Anti-join: customers with no orders.**

<details><summary>Solution</summary>

```python
customers = pd.DataFrame({"cid": [1, 2, 3]})
orders = pd.DataFrame({"cid": [1, 1, 3], "amt": [10, 20, 5]})

merged = customers.merge(orders, on="cid", how="left", indicator=True)
no_orders = merged.loc[merged["_merge"] == "left_only", "cid"]
# cid 2
```
</details>

**Ex 5. Pivot table: total sales by region and month.**

<details><summary>Solution</summary>

```python
sales = pd.DataFrame({
    "region": ["N","N","S","S","N"],
    "month":  ["Jan","Feb","Jan","Feb","Jan"],
    "sales":  [100, 150, 80, 90, 20],
})
pt = pd.pivot_table(sales, index="region", columns="month",
                    values="sales", aggfunc="sum", fill_value=0)
```
</details>

**Ex 6. Resample daily data to weekly sums, then 3-week rolling mean.**

<details><summary>Solution</summary>

```python
idx = pd.date_range("2024-01-01", periods=28, freq="D")
ts = pd.Series(np.arange(28), index=idx, name="v")

weekly = ts.resample("W").sum()
rolling = weekly.rolling(3).mean()
```
</details>

**Ex 7. Remove duplicate rows by `emp`, keeping the most recent `start`.**

<details><summary>Solution</summary>

```python
dedup = (df.sort_values("start")
           .drop_duplicates(subset=["emp"], keep="last"))
```
</details>

**Ex 8. Count employees by tenure bucket** (years since start as of 2024-01-01).

<details><summary>Solution</summary>

```python
years = (pd.Timestamp("2024-01-01") - df["start"]).dt.days / 365.25
bucket = pd.cut(years, bins=[0, 2, 5, np.inf],
                labels=["<2y", "2-5y", "5y+"], right=False)
counts = bucket.value_counts().sort_index()
```
</details>

**Ex 9. Fix a `SettingWithCopyWarning` correctly.**

<details><summary>Solution</summary>

```python
# Wrong: df[df.salary > 60]["bonus"] = 1   (chained assignment)
# Right:
df.loc[df["salary"] > 60, "bonus"] = 1
```
</details>

### 3.4 pandas interview questions

1. `loc` vs `iloc`? What does `df[df.a > 1]` do internally? (Boolean mask.)
2. `apply` vs vectorized operations: why is vectorization faster?
3. `merge` vs `join` vs `concat`: when do you use each?
4. Explain `groupby` split-apply-combine. What does `transform` do differently from `agg`?
5. How do you handle missing values? When would you drop vs impute?
6. What is `SettingWithCopyWarning`, and how do you avoid it?
7. How do you reduce memory? (`category` dtype, downcasting ints, `usecols`, chunked reading.)
8. How would you find duplicated rows, and how would you remove them?
9. `value_counts` vs `groupby().size()`: any difference?
10. How do you parse dates and resample time series?
11. How do you detect outliers with pandas? (IQR, z-score, `quantile`.)

---

## 4. scikit-learn

### 4.1 Core concepts

- **Estimator API**: every model has `fit(X, y)`, `predict(X)`, and `transform(X)` (transformers) or `predict_proba(X)`.
- **Never fit preprocessing on the full dataset.** Fit scalers and imputers on training data only. This prevents **data leakage**.
- **Pipeline + ColumnTransformer** wrap preprocessing and the model, which makes cross-validation leak-free.
- **Bias-variance trade-off**: underfitting (high bias) vs overfitting (high variance). Use cross-validation and regularization.
- **Stratify** splits for imbalanced classification.

### 4.2 Cheat sheet

```python
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, mean_squared_error, r2_score)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                          stratify=y, random_state=42)

# Preprocessing pipeline
num_cols, cat_cols = ["age", "income"], ["city"]
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

clf = Pipeline([("pre", pre),
                ("model", LogisticRegression(max_iter=1000, C=1.0))])

clf.fit(X_tr, y_tr)
proba = clf.predict_proba(X_te)[:, 1]
print(classification_report(y_te, clf.predict(X_te)))
roc_auc_score(y_te, proba)

# Hyperparameter search (note the double underscore to reach a step)
grid = GridSearchCV(clf, {"model__C": [0.1, 1, 10]},
                    cv=5, scoring="roc_auc", n_jobs=-1)
grid.fit(X_tr, y_tr)
grid.best_params_, grid.best_score_

cross_val_score(clf, X_tr, y_tr, cv=5).mean()

# Unsupervised
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
labels = km.labels_
pca = PCA(n_components=0.95)         # keep 95% of variance
X_red = pca.fit_transform(X)

# Save and load
import joblib
joblib.dump(clf, "model.joblib")
clf2 = joblib.load("model.joblib")
```

### 4.3 Metrics reference

| Metric | Use when | Formula idea |
|---|---|---|
| Accuracy | Balanced classes | correct / total |
| Precision | False positives are costly | TP / (TP+FP) |
| Recall | False negatives are costly | TP / (TP+FN) |
| F1 | Balance of P and R | harmonic mean |
| ROC-AUC | Ranking quality, threshold-free | area under TPR vs FPR |
| PR-AUC | Heavy class imbalance | area under precision vs recall |
| RMSE / MAE | Regression error | sqrt(mean sq) / mean abs |
| R² | Variance explained | 1 − SS_res / SS_tot |

### 4.4 scikit-learn exercises

**Ex 1. Leak-free evaluation.** Given `X, y`, build a model that imputes, scales, and fits logistic regression, then report test accuracy. Make sure no information from the test set is used during fitting.

<details><summary>Solution</summary>

```python
from sklearn.datasets import make_classification
X, y = make_classification(n_samples=500, n_features=5, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                          stratify=y, random_state=0)

model = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("sc", StandardScaler()),
    ("lr", LogisticRegression(max_iter=1000)),
])
model.fit(X_tr, y_tr)                 # scaler/imputer fit on train only
print(accuracy_score(y_te, model.predict(X_te)))
```
</details>

**Ex 2. Tune the regularization strength C** of logistic regression using 5-fold CV, maximizing ROC-AUC.

<details><summary>Solution</summary>

```python
pipe = Pipeline([("sc", StandardScaler()),
                 ("lr", LogisticRegression(max_iter=1000))])
grid = GridSearchCV(pipe, {"lr__C": np.logspace(-3, 2, 6)},
                    cv=5, scoring="roc_auc")
grid.fit(X_tr, y_tr)
print(grid.best_params_, grid.best_score_)
```
</details>

**Ex 3. Explain and fix a leakage bug:**

```python
# Buggy
X_scaled = StandardScaler().fit_transform(X)      # uses test data stats
X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y)
```

<details><summary>Solution</summary>

Scaling before splitting lets test-set mean and variance influence training features. Split first, then fit the scaler inside a Pipeline on the training fold only:

```python
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression())])
pipe.fit(X_tr, y_tr)            # scaler is fit on X_tr only
pipe.score(X_te, y_te)
```
</details>

**Ex 4. Imbalanced classes.** A dataset is 95% class 0 and 5% class 1. A model that always predicts 0 gets 95% accuracy. Compute a more meaningful evaluation and make the model learn the minority class.

<details><summary>Solution</summary>

```python
rng = np.random.default_rng(0)
y = (rng.random(1000) < 0.05).astype(int)
X = rng.normal(size=(1000, 4)) + y[:, None] * 0.8

X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=0)
clf = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X_tr, y_tr)
pred = clf.predict(X_te)

print("accuracy:", accuracy_score(y_te, pred))
print("recall  :", recall_score(y_te, pred))
print("f1      :", f1_score(y_te, pred))
print("ROC-AUC :", roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))
```
Other options: resampling (SMOTE from `imbalanced-learn`), threshold tuning, PR-AUC.
</details>

**Ex 5. KMeans clustering with elbow method.**

<details><summary>Solution</summary>

```python
from sklearn.datasets import make_blobs
X, _ = make_blobs(n_samples=300, centers=4, random_state=1)

inertias = []
for k in range(1, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=1).fit(X)
    inertias.append(km.inertia_)
# Plot inertias vs k and pick the "elbow"
```
</details>

**Ex 6. Regression with regularization.** Compare Ridge (L2) and Lasso (L1) on data where only 2 of 20 features matter. Which one zeroes out coefficients?

<details><summary>Solution</summary>

```python
from sklearn.linear_model import Lasso
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 20))
w_true = np.zeros(20); w_true[:2] = [3, -2]
y = X @ w_true + rng.normal(scale=0.5, size=200)

ridge = Ridge(alpha=1.0).fit(X, y)
lasso = Lasso(alpha=0.1).fit(X, y)
print("ridge zeros:", np.sum(ridge.coef_ == 0))   # usually 0
print("lasso zeros:", np.sum(lasso.coef_ == 0))   # most of the 18 noise features
```
Lasso produces sparse solutions. Ridge shrinks coefficients but rarely sets them exactly to zero.
</details>

### 4.5 scikit-learn interview questions

1. What is data leakage? Give three examples.
2. Why `fit_transform` on training data but only `transform` on test data?
3. Why use a `Pipeline`? What problem does it solve during cross-validation?
4. Precision vs recall: which would you optimize for spam detection? Fraud detection? Medical screening?
5. Why is ROC-AUC misleading on heavily imbalanced data, and what would you use instead?
6. L1 vs L2 regularization: what does each do to coefficients?
7. Which models need feature scaling? (Linear/logistic regression, SVM, KNN, neural nets, PCA.) Which don't? (Tree-based models.)
8. What is cross-validation, and why is it better than one train/test split?
9. How does `GridSearchCV` avoid tuning on the test set?
10. Bagging vs boosting: what is the difference, and how do Random Forest and Gradient Boosting differ?
11. How do you choose `k` in KMeans? What are its weaknesses? (Assumes spherical clusters, sensitive to init.)
12. Why does PCA need scaling? What does `explained_variance_ratio_` tell you?
13. How do you handle categorical variables? When would `OneHotEncoder` cause problems? (High cardinality.)
14. Overfitting: how do you detect it and what can you do about it?

---

## 5. PyTorch

### 5.1 Core concepts

- **Tensor**: like a NumPy array, but it can live on a GPU and track gradients.
- **Autograd**: with `requires_grad=True`, PyTorch records operations and `loss.backward()` computes gradients into `.grad`.
- **Training loop** (memorize this order): `zero_grad → forward → loss → backward → step`.
- **`nn.Module`**: define layers in `__init__` and the computation in `forward`.
- **Loss functions expect raw logits.** `nn.CrossEntropyLoss` applies softmax internally, so do not add softmax to the model output.
- **`model.train()` vs `model.eval()`** toggles dropout and batch-norm behavior. Use `torch.no_grad()` for inference.

### 5.2 Cheat sheet

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Tensors
x = torch.tensor([[1., 2.], [3., 4.]])
x.shape, x.dtype, x.device
torch.zeros(3, 4); torch.randn(2, 3); torch.arange(5)
x.view(-1); x.reshape(4, 1); x.T
x @ x; x * 2; x.sum(dim=0); x.mean()
x.numpy()             # CPU tensor -> ndarray (shares memory)
torch.from_numpy(arr) # ndarray -> tensor (shares memory)
x.to(device)

# Autograd
w = torch.tensor(2.0, requires_grad=True)
loss = (w ** 2 + 3 * w)
loss.backward()
w.grad                # 2*w + 3 = 7.0

# Model
class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(d_hidden, n_classes),   # logits, no softmax here
        )
    def forward(self, x):
        return self.net(x)

model = MLP(10, 32, 3).to(device)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# Dataset and loader
class MyData(Dataset):
    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.X[i], self.y[i]

loader = DataLoader(MyData(X, y), batch_size=32, shuffle=True)

# Training loop
for epoch in range(10):
    model.train()
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()                    # 1. clear old gradients
        logits = model(xb)                 # 2. forward
        loss = loss_fn(logits, yb)         # 3. loss
        loss.backward()                    # 4. backward
        opt.step()                         # 5. update

# Evaluation
model.eval()
with torch.no_grad():
    preds = model(torch.as_tensor(X_test, dtype=torch.float32).to(device)).argmax(dim=1)

# Save and load
torch.save(model.state_dict(), "model.pt")
model.load_state_dict(torch.load("model.pt", map_location=device))
```

### 5.3 PyTorch exercises

**Ex 1. Autograd by hand.** Compute the gradient of `f(x, y) = x*y + sin(x)` at `x=1.0, y=2.0` and verify against the analytic answer `y + cos(x)`.

<details><summary>Solution</summary>

```python
x = torch.tensor(1.0, requires_grad=True)
y = torch.tensor(2.0, requires_grad=True)
f = x * y + torch.sin(x)
f.backward()
print(x.grad, y.grad)          # x.grad = y + cos(x) ≈ 2.5403, y.grad = x = 1.0
assert torch.isclose(x.grad, y + torch.cos(x))
```
</details>

**Ex 2. Linear regression from scratch** with a manual gradient-descent loop, then the same with `nn.Linear` and `optim.SGD`.

<details><summary>Solution</summary>

```python
torch.manual_seed(0)
X = torch.randn(200, 3)
true_w = torch.tensor([2.0, -1.0, 0.5])
y = X @ true_w + 0.1 * torch.randn(200)

# Manual version
w = torch.zeros(3, requires_grad=True)
for _ in range(300):
    loss = ((X @ w - y) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= 0.1 * w.grad
        w.grad.zero_()
print("manual:", w.detach())

# nn.Module version
model = nn.Linear(3, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = nn.MSELoss()
for _ in range(300):
    opt.zero_grad()
    loss = loss_fn(model(X).squeeze(1), y)
    loss.backward()
    opt.step()
print("module:", model.weight.data)
```
Note the `with torch.no_grad()` block in the manual version. The update itself must not be tracked by autograd, and gradients must be zeroed before the next backward pass.
</details>

**Ex 3. Multi-class MLP.** Train an MLP on a 3-class synthetic dataset and report accuracy on a held-out set.

<details><summary>Solution</summary>

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=1000, n_features=10, n_informative=6,
                           n_classes=3, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                          stratify=y, random_state=0)

Xtr = torch.tensor(X_tr, dtype=torch.float32)
ytr = torch.tensor(y_tr, dtype=torch.long)
Xte = torch.tensor(X_te, dtype=torch.float32)
yte = torch.tensor(y_te, dtype=torch.long)

model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 3))
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(100):
    model.train()
    opt.zero_grad()
    loss = loss_fn(model(Xtr), ytr)
    loss.backward()
    opt.step()

model.eval()
with torch.no_grad():
    acc = (model(Xte).argmax(1) == yte).float().mean().item()
print("test acc:", acc)
```
</details>

**Ex 4. Custom Dataset + DataLoader** for a list of variable-length sequences, with padding in a `collate_fn`.

<details><summary>Solution</summary>

```python
from torch.nn.utils.rnn import pad_sequence

class SeqData(Dataset):
    def __init__(self, seqs, labels):
        self.seqs = [torch.as_tensor(s, dtype=torch.float32) for s in seqs]
        self.labels = torch.as_tensor(labels, dtype=torch.long)
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, i):
        return self.seqs[i], self.labels[i]

def collate(batch):
    seqs, labels = zip(*batch)
    padded = pad_sequence(seqs, batch_first=True)   # (B, T_max, ...)
    return padded, torch.stack(labels)

loader = DataLoader(SeqData([[1,2],[3,4,5],[6]], [0,1,0]),
                    batch_size=2, collate_fn=collate)
```
</details>

**Ex 5. Fix the bug.** Explain what is wrong with this code:

```python
for epoch in range(5):
    for xb, yb in loader:
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
```

<details><summary>Solution</summary>

Missing `opt.zero_grad()`. Gradients accumulate across batches, so each update uses the sum of the current and all previous gradients. Also, the model should be in `train()` mode, and the loss call should use logits for `CrossEntropyLoss`. Correct version:

```python
for epoch in range(5):
    model.train()
    for xb, yb in loader:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
```
</details>

### 5.4 PyTorch interview questions

1. Why do you need `optimizer.zero_grad()` each step? (Gradients accumulate by default.)
2. What does `torch.no_grad()` do, and when should you use it? (Inference, manual parameter updates.)
3. What is the difference between `model.train()` and `model.eval()`? (Dropout and BatchNorm.)
4. Why does `CrossEntropyLoss` take logits instead of probabilities? (Numerically stable log-softmax built in.)
5. What does `.detach()` do? When would you use it?
6. `view` vs `reshape`? (`view` needs contiguous memory and shares storage. `reshape` copies if needed.)
7. What is a device mismatch error, and how do you fix it? (Move model and tensors with `.to(device)`.)
8. How do you save and load a model correctly? (`state_dict`, not the whole pickled model.)
9. Explain the backprop chain rule in one sentence. How does autograd build the graph?
10. How would you handle overfitting in a neural net? (Dropout, weight decay, early stopping, data augmentation, smaller model.)
11. What is the difference between `nn.Module` and `nn.functional`? (Stateful layers vs stateless functions.)
12. Why initialize weights carefully? What are vanishing and exploding gradients?

---

## 6. Matplotlib

### 6.1 Core concepts

- Use the **object-oriented API**: create a `fig, ax` (or `fig, axes`) and call methods on them. Avoid relying on the implicit `plt.` state machine.
- A **Figure** contains one or more **Axes**. Each Axes has the plot, labels, and legend.
- `plt.show()` is for interactive use. In scripts, save with `fig.savefig(...)`.

### 6.2 Cheat sheet

```python
import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(0, 10, 100)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, np.sin(x), label="sin", color="tab:blue", linestyle="--")
ax.scatter(x[::10], np.cos(x[::10]), label="cos points", marker="o")
ax.set_title("Trig")
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("trig.png", dpi=150)

# Multiple subplots
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
axes[0].hist(np.random.randn(1000), bins=30, alpha=0.7)
axes[1].boxplot([np.random.randn(100), np.random.randn(100) + 1])

# Twin axis
ax2 = ax.twinx()
ax2.plot(x, x, color="tab:red")

# Annotation and log scale
ax.annotate("peak", xy=(np.pi/2, 1), xytext=(3, 1.2),
            arrowprops=dict(arrowstyle="->"))
ax.set_yscale("log")
```

**Training curves** (a very common interview task):

```python
def plot_history(train_loss, val_loss, train_acc, val_acc):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(train_loss, label="train")
    ax1.plot(val_loss, label="val")
    ax1.set_title("Loss"); ax1.set_xlabel("epoch"); ax1.legend()

    ax2.plot(train_acc, label="train")
    ax2.plot(val_acc, label="val")
    ax2.set_title("Accuracy"); ax2.set_xlabel("epoch"); ax2.legend()
    fig.tight_layout()
    return fig
```

**Confusion matrix heatmap:**

```python
from sklearn.metrics import confusion_matrix

def plot_cm(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots()
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    return fig
```

### 6.3 Matplotlib exercises

**Ex 1.** Plot the histogram of 5,000 samples from a normal distribution, with the mean marked as a vertical line and the title showing the sample mean to 2 decimals.

<details><summary>Solution</summary>

```python
rng = np.random.default_rng(0)
data = rng.normal(loc=5, scale=2, size=5000)

fig, ax = plt.subplots()
ax.hist(data, bins=40, edgecolor="black", alpha=0.7)
ax.axvline(data.mean(), color="red", linestyle="--", label="mean")
ax.set_title(f"Sample mean = {data.mean():.2f}")
ax.legend()
fig.savefig("hist.png")
```
</details>

**Ex 2.** Given two models' ROC curves (FPR and TPR arrays), plot both with AUC in the legend and a diagonal reference line.

<details><summary>Solution</summary>

```python
from sklearn.metrics import roc_curve, roc_auc_score

def plot_roc(models):   # models: dict name -> (y_true, y_score)
    fig, ax = plt.subplots()
    for name, (y_true, y_score) in models.items():
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="chance")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    return fig
```
</details>

**Ex 3.** Make a 2×2 grid of subplots that share the x-axis, with a different plot type in each, and a single shared legend.

<details><summary>Solution</summary>

```python
fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex=True)
x = np.arange(20)
axes[0, 0].plot(x, x, label="line")
axes[0, 1].bar(x, np.random.rand(20), label="bar")
axes[1, 0].scatter(x, np.random.rand(20), label="scatter")
axes[1, 1].hist(np.random.randn(500), bins=20, label="hist")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right")
fig.tight_layout()
```
</details>

### 6.4 Matplotlib interview questions

1. What is the difference between the `Figure` and `Axes` objects? Why prefer `fig, ax = plt.subplots()`?
2. How do you save a figure at high resolution? (`savefig(dpi=...)`, `bbox_inches="tight"`.)
3. How do you plot a learning curve with train and validation loss? (Probably the most common question.)
4. How would you visualize a confusion matrix? (`imshow` plus text annotations, or `sklearn.metrics.ConfusionMatrixDisplay`.)
5. When would you use a log scale?
6. How would you visualize the distribution of a feature by class? (Histograms or KDE by hue, boxplots.)
7. Why does `plt.show()` sometimes do nothing in a script? (No GUI backend. Use `savefig`, or `%matplotlib inline` in Jupyter.)

---

## 7. Final Mock Round: Mixed Questions

These mix several topics the way a live interview often does.

1. **Read a CSV, drop rows where the target is missing, one-hot encode a categorical column, and split with stratification.** Write the code.
2. **Given a list of dicts representing transactions, compute the total amount per user, sorted descending.** Use `collections` or pandas, and mention complexity.
3. **Train a RandomForest, report the top 5 feature importances, and plot them as a horizontal bar chart.**
4. **You have a model with 99% accuracy on a fraud dataset. Why might this be meaningless, and what would you check?**
5. **Write a PyTorch training loop with early stopping on validation loss.**
6. **Implement KNN from scratch in NumPy** (predict by majority vote of the k nearest training points).
7. **Given an unsorted array, find the k-th largest element.** (`heapq` or `np.partition`, mention quickselect.)
8. **Find all pairs in a sorted array that sum to a target in O(n)** (two pointers).
9. **Explain the difference between `train_test_split` and cross-validation, and when you'd use each.**
10. **Find and fix the bug in a pandas chain that silently produces NaNs after a merge.** (Likely key dtype mismatch, or duplicate keys causing row explosion.)

<details><summary>Hint for Q6 (KNN from scratch)</summary>

```python
from collections import Counter

class KNN:
    def __init__(self, k=3):
        self.k = k
    def fit(self, X, y):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y)
        return self
    def predict(self, Xq):
        Xq = np.asarray(Xq, dtype=float)
        d = np.sqrt(((Xq[:, None, :] - self.X[None, :, :]) ** 2).sum(-1))
        nn_idx = np.argsort(d, axis=1)[:, :self.k]
        return np.array([Counter(self.y[row]).most_common(1)[0][0] for row in nn_idx])
```
</details>

<details><summary>Hint for Q7 (k-th largest)</summary>

```python
import heapq
def kth_largest(nums, k):
    return heapq.nlargest(k, nums)[-1]        # O(n log k)

import numpy as np
def kth_largest_np(nums, k):
    return np.partition(np.asarray(nums), -k)[-k]   # average O(n)
```
</details>

<details><summary>Hint for Q8 (two-sum on sorted array)</summary>

```python
def pairs_sum_sorted(arr, target):
    i, j, out = 0, len(arr) - 1, []
    while i < j:
        s = arr[i] + arr[j]
        if s == target:
            out.append((arr[i], arr[j])); i += 1; j -= 1
        elif s < target:
            i += 1
        else:
            j -= 1
    return out
```
</details>

---

## 8. Last-Day Checklist

- [ ] `.venv` activates and `requirements.txt` installs cleanly
- [ ] Environment check script prints all library versions
- [ ] You can write from memory: a list/dict comprehension, `defaultdict`, `Counter`, `heapq`, and a deque-based BFS
- [ ] You can write a broadcasting expression, a boolean mask, and a groupby without looking anything up
- [ ] You can build a `Pipeline` + `ColumnTransformer` + `GridSearchCV` from memory
- [ ] You can write the 5-step PyTorch training loop from memory (`zero_grad`, forward, loss, backward, step)
- [ ] You can make a two-panel train/val curve plot from memory
- [ ] You can explain: leakage, precision vs recall, view vs copy, `no_grad`, `train()` vs `eval()`
- [ ] You can screen-share in your IDE or Jupyter and run cells without fumbling

### Interview habits that score points

- **Talk while you code.** Say what you are about to do and why, and state the complexity at the end.
- **Start with a brute-force solution**, then optimize. Interviewers value a clear path more than a perfect first try.
- **Test with small examples** and edge cases: empty input, single element, duplicates, NaN values.
- **Ask clarifying questions** about input size, data types, and missing values before coding.
- **Vectorize first in NumPy and pandas.** Mention when you would fall back to a loop.
- **Say which metric you'd trust** and why, not just the number you got.
