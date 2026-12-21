# Python Coding Interview Preparation: Data Structures, NumPy, pandas, scikit-learn, SciPy, PyTorch and Matplotlib

**Target:** Python 3.10+ CPU-only live coding interview\
**Goal:** Be able to explain, implement, test, debug and reason about
common data-processing and ML tasks while screen sharing.

This guide prioritizes practical coding patterns over memorizing every
library API. The questions are especially relevant to an applied ML / AI
security engineering interview: processing event data, building
features, evaluating models, handling imbalanced data, and making code
reliable.

------------------------------------------------------------------------

## 1. How to prepare

### Priority order

  -----------------------------------------------------------------------
  Priority                Area                    What you should be able
                                                  to do
  ----------------------- ----------------------- -----------------------
  P0                      Core Python and data    Implement common
                          structures              algorithms without
                                                  help; explain
                                                  complexity

  P0                      NumPy                   Vectorize operations,
                                                  reshape arrays, handle
                                                  missing values and
                                                  broadcasting

  P0                      pandas                  Clean, join, group,
                                                  aggregate and transform
                                                  tabular data

  P0                      scikit-learn            Build leakage-safe
                                                  pipelines, split data,
                                                  train and evaluate
                                                  classifiers

  P1                      Python engineering      Write functions,
                                                  validate inputs, handle
                                                  exceptions, use
                                                  environments and tests

  P1                      PyTorch                 Create tensors,
                                                  implement a small
                                                  training loop,
                                                  understand autograd and
                                                  shapes

  P1                      SciPy                   Use statistics,
                                                  distances and sparse
                                                  matrices where
                                                  appropriate

  P1                      Matplotlib              Plot distributions,
                                                  model metrics and
                                                  training curves

  P1                      joblib / JupyterLab     Persist models safely
                                                  and work reproducibly
                                                  in notebooks
  -----------------------------------------------------------------------

### A useful live-coding routine

1.  Restate the problem and clarify input/output assumptions.
2.  Start with a correct straightforward solution.
3.  State time and space complexity.
4.  Test normal, empty, duplicate, missing and boundary inputs.
5.  Improve performance only after correctness.
6.  Explain why the approach is appropriate for the data size and
    constraints.

### Suggested three-day split

-   **Day 1:** Python data structures, algorithms, functions,
    exceptions, NumPy.
-   **Day 2:** pandas, SciPy, scikit-learn, evaluation and data leakage.
-   **Day 3:** PyTorch, joblib, Matplotlib, integrated exercises and
    mock interview.

------------------------------------------------------------------------

# 2. Core Python data structures

Know the properties, operations, use cases and complexity of each
structure. Average-case hash-table operations are usually O(1), but
worst-case behavior can be O(n).

## 2.1 List

A list is an ordered, mutable, dynamic array. It allows duplicates and
mixed types, although interview code should generally use consistent
types.

``` python
values = [10, 20, 30]
values.append(40)          # [10, 20, 30, 40]
values.extend([50, 60])    # add multiple values
values.insert(1, 15)
values.remove(30)          # remove first matching value
last = values.pop()        # remove and return last item
part = values[1:3]
```

**Typical complexity**

  Operation                               Average complexity
  ------------------------------------- --------------------
  `items[i]`                                            O(1)
  append / pop at end                         O(1) amortized
  insert / pop at beginning or middle                   O(n)
  search with `in`                                      O(n)
  sort                                            O(n log n)
  slicing of k elements                                 O(k)

**Important concepts** - Lists are mutable; assignment such as `b = a`
creates an alias, not a copy. - `a.copy()` is shallow. Nested mutable
objects remain shared. - `copy.deepcopy(a)` recursively copies nested
objects. - List comprehensions are concise, but avoid building a huge
list if a generator is sufficient.

``` python
squares = [x * x for x in range(10)]
evens = [x for x in values if x % 2 == 0]
```

**Exercise 1 --- Remove duplicates while preserving order**

Input: `[4, 2, 4, 1, 2, 3]`\
Output: `[4, 2, 1, 3]`

``` python
def unique_in_order(items):
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
```

Expected complexity: O(n) average time and O(n) extra space, assuming
hashable elements.

**Exercise 2 --- Find the second-largest distinct number**

``` python
def second_largest(nums):
    first = second = None
    for x in nums:
        if first is None or x > first:
            if x != first:
                second = first
            first = x
        elif x != first and (second is None or x > second):
            second = x
    if second is None:
        raise ValueError("Need at least two distinct values")
    return second
```

Test with `[5, 5, 2, 9, 9, 7]` → `7`. Also test empty input, one
distinct value and negative numbers.

## 2.2 Tuple

A tuple is ordered and immutable. It can be used as a dictionary key if
all its elements are hashable.

``` python
point = (10, 20)
x, y = point
coordinates = {(0, 0): "origin"}
```

Know: - Tuple immutability is shallow: a tuple can contain a mutable
list. - Use tuples for fixed records and dictionary keys. - A
one-element tuple requires a comma: `(5,)`.

**Exercise --- Count coordinate occurrences**

Given a list of `(x, y)` tuples, return a dictionary mapping each
coordinate to its frequency. Use a dictionary or `collections.Counter`.

## 2.3 Dictionary

A dictionary stores key-value pairs and preserves insertion order in
modern Python. Keys must be hashable.

``` python
event = {"src_ip": "10.0.0.1", "port": 443}
event["protocol"] = "TCP"
port = event.get("port", 0)
event.update({"severity": "high"})
```

**Typical complexity:** lookup, insertion and deletion are O(1) average;
iteration is O(n).

Useful patterns:

``` python
# Frequency count
from collections import defaultdict, Counter

counts = {}
for item in ["a", "b", "a"]:
    counts[item] = counts.get(item, 0) + 1

counts2 = Counter(["a", "b", "a"])
groups = defaultdict(list)
groups["10.0.0.1"].append({"port": 443})
```

**Exercise --- Aggregate bytes by source IP**

``` python
def bytes_by_ip(events):
    totals = {}
    for event in events:
        ip = event["src_ip"]
        totals[ip] = totals.get(ip, 0) + event.get("bytes", 0)
    return totals
```

Input:

``` python
events = [
    {"src_ip": "A", "bytes": 100},
    {"src_ip": "B", "bytes": 50},
    {"src_ip": "A", "bytes": 25},
]
```

Expected: `{"A": 125, "B": 50}`.

**Exercise --- Top-k frequent values**

Use `Counter(nums).most_common(k)`. Be ready to explain the simpler full
sort approach O(n log n), and a heap-based approach O(n log k).

## 2.4 Set

A set is an unordered collection of unique hashable elements.

``` python
a = {1, 2, 3}
b = {3, 4, 5}
a | b  # union
a & b  # intersection
a - b  # difference
a ^ b  # symmetric difference
```

Average membership test: O(1).

**Exercise --- Find common IP addresses**

Given two lists of IPs, return the unique IPs present in both. Convert
one list to a set and use intersection. Expected average time: O(n + m).

## 2.5 String

Strings are immutable sequences of Unicode characters.

``` python
text = "Threat Detection"
text.lower()
text.strip()
text.split()
"-".join(["agent", "security"])
text.replace(" ", "_")
```

Repeated string concatenation in a loop can be inefficient. Collect
pieces and use `"".join(parts)`.

**Exercise --- Check whether two strings are anagrams**

Normalize case and whitespace if the problem requires it. Compare
character-frequency counters.

``` python
from collections import Counter

def are_anagrams(a, b):
    a = "".join(a.lower().split())
    b = "".join(b.lower().split())
    return Counter(a) == Counter(b)
```

## 2.6 Stack and queue

A stack is last-in, first-out (LIFO). A queue is first-in, first-out
(FIFO).

``` python
stack = []
stack.append("open")
top = stack.pop()

from collections import deque
queue = deque()
queue.append("event-1")
first = queue.popleft()
```

Use `deque` rather than repeatedly calling `list.pop(0)`, which is O(n).

**Exercise --- Balanced brackets**

``` python
def balanced(text):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for ch in text:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack
```

Test `"([]{})"` → True, `"([)]"` → False, `""` → True.

**Exercise --- Sliding window maximum**

Given a list and window size k, return the maximum for every contiguous
window. A strong solution uses a monotonic `deque` and runs in O(n). Be
able to explain why indices are removed when they fall outside the
window and why smaller trailing values can be discarded.

## 2.7 Heap / priority queue

Python's `heapq` implements a min-heap.

``` python
import heapq

heap = []
heapq.heappush(heap, 5)
heapq.heappush(heap, 2)
smallest = heapq.heappop(heap)  # 2
```

For a max-heap in common interview patterns, push negative values. For
top-k largest values, `heapq.nlargest(k, values)` is convenient.

**Exercise --- Top 3 highest-severity events**

Represent each event with a numeric severity score. Return the top
three. Discuss tie-breaking and whether the input can be streamed.

## 2.8 Other structures and concepts

-   **Linked list:** O(1) insertion/deletion when the node is known,
    O(n) search and indexing. Know reversal and cycle detection
    conceptually.
-   **Tree / binary search tree:** Know traversal (inorder, preorder,
    postorder), height and balanced versus unbalanced behavior.
-   **Graph:** Represent with adjacency lists; BFS uses a queue and DFS
    uses recursion or a stack.
-   **Deque:** Efficient append and pop at both ends.
-   **`collections.Counter`:** Frequency counting.
-   **`collections.defaultdict`:** Automatic default values.
-   **`dataclasses`:** Structured records with less boilerplate.
-   **Generator:** Lazy iteration; useful for large event streams.
-   **Iterator:** An object that supplies values through `__next__`.

### Core Python questions to practise

1.  List versus tuple versus set versus dictionary?
2.  Why is dictionary lookup usually O(1)? What is hashing?
3.  What makes an object hashable? Why should a mutable list not be a
    dictionary key?
4.  Shallow copy versus deep copy?
5.  `is` versus `==`?
6.  Mutable default argument: why is `def f(items=[])` dangerous?
7.  List comprehension versus generator expression?
8.  `append()` versus `extend()`?
9.  `sort()` versus `sorted()`?
10. `yield` versus `return`?
11. What are `*args` and `**kwargs`?
12. Explain exception handling and `finally`.
13. What is a context manager? Why use `with open(...)`?
14. Explain GIL at a high level and when multiprocessing may help.
15. How would you process a 10-GB log file without loading it all into
    memory?

### Python engineering exercises

**Exercise A --- Safe event parser**

Write a function that accepts a list of dictionaries and returns valid
normalized events. Validate required keys, convert timestamps, reject
invalid ports and count rejected records. Do not silently hide malformed
data: return both valid events and rejection statistics.

**Exercise B --- Read a large file**

Use a `with open(...)` block and iterate line by line. Parse each JSON
line with `json.loads`, handle `JSONDecodeError`, and aggregate counts
without retaining every record.

**Exercise C --- Unit tests**

Write tests for a function that calculates a mean. Include empty input,
one value, negative values and non-numeric values. Decide whether empty
input should raise an exception or return `None`, and document the
contract.

------------------------------------------------------------------------

# 3. NumPy

NumPy provides efficient n-dimensional arrays and vectorized numerical
operations. Understand dimensions, shapes, dtypes, axes, broadcasting
and views.

## 3.1 Creating arrays

``` python
import numpy as np

a = np.array([1, 2, 3])
matrix = np.array([[1, 2], [3, 4]], dtype=np.float32)
zeros = np.zeros((2, 3))
ones = np.ones((2, 3))
seq = np.arange(0, 10, 2)
points = np.linspace(0, 1, 5)
identity = np.eye(3)
```

Key properties:

``` python
matrix.shape
matrix.ndim
matrix.size
matrix.dtype
matrix.itemsize
```

A shape `(100, 5)` means 100 rows and 5 columns. For ML data,
conventionally `X.shape = (n_samples, n_features)` and
`y.shape = (n_samples,)` or `(n_samples, n_outputs)`.

## 3.2 Indexing, slicing and masking

``` python
x = np.array([[1, 2, 3], [4, 5, 6]])

x[0, 1]       # 2
x[:, 0]       # first column
x[1, :]       # second row
x[x > 3]      # boolean mask
x[:, 1:3]     # columns 1 and 2
```

Basic slices often create **views**, not copies. Modifying a view can
modify the original array. Use `.copy()` when independent storage is
required.

## 3.3 Vectorization and aggregation

``` python
x = np.array([1, 2, 3])
y = x * 10 + 1

np.sum(x)
np.mean(x)
np.std(x)
np.min(x)
np.max(x)
np.argmax(x)
np.argsort(x)
```

Axis is crucial:

``` python
m = np.array([[1, 2, 3], [4, 5, 6]])
np.sum(m, axis=0)  # column sums: [5, 7, 9]
np.sum(m, axis=1)  # row sums: [6, 15]
```

Remember: `axis=0` reduces rows and leaves one result per column;
`axis=1` reduces columns and leaves one result per row.

## 3.4 Reshape, transpose and concatenate

``` python
x = np.arange(12)
m = x.reshape(3, 4)
m.T
np.concatenate([m, m], axis=0)
np.concatenate([m, m], axis=1)
np.vstack([m, m])
np.hstack([m, m])
```

The total element count must remain unchanged during reshape. Use `-1`
to infer one dimension, e.g. `x.reshape(-1, 1)`.

## 3.5 Broadcasting

Broadcasting allows compatible shapes to operate without manually
copying data. Compare dimensions from the right: dimensions must be
equal or one of them must be 1.

``` python
X = np.array([[1., 2.], [3., 4.], [5., 6.]])  # (3, 2)
mean = X.mean(axis=0)                          # (2,)
centered = X - mean                            # (3, 2)
```

Common interview trap: `(n, 1)` and `(n,)` can broadcast to `(n, n)`,
not `(n, 1)`. Inspect shapes before arithmetic.

## 3.6 Missing values and numerical stability

``` python
x = np.array([1.0, np.nan, 3.0])
np.isnan(x)
np.nanmean(x)
np.nan_to_num(x, nan=0.0)
```

Avoid blindly replacing all missing values with zero; choose a strategy
based on feature meaning and training data. For stable softmax, subtract
the maximum first:

``` python
def softmax(z, axis=-1):
    z = z - np.max(z, axis=axis, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=axis, keepdims=True)
```

## 3.7 NumPy exercises

**Exercise 1 --- Normalize each feature**

Given `X` with shape `(samples, features)`, calculate column-wise
z-score normalization:

\[ X' = `\frac{X-\mu}{\sigma}`{=tex} \]

Use `mean(axis=0)` and `std(axis=0)`. Handle zero standard deviation
safely. Explain why statistics must be learned on training data only in
a predictive workflow.

**Exercise 2 --- Pairwise Euclidean distance**

Given `A` of shape `(n, d)` and `B` of shape `(m, d)`, return an
`(n, m)` distance matrix. One vectorized approach:

``` python
def pairwise_distances(A, B):
    diff = A[:, None, :] - B[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=2))
```

Discuss memory cost: the intermediate array has shape `(n, m, d)`. For
very large inputs, compute in chunks or use
`scipy.spatial.distance.cdist`.

**Exercise 3 --- Confusion matrix from scratch**

Given integer arrays `y_true` and `y_pred` with labels 0 and 1,
calculate TP, TN, FP and FN using boolean masks. Then derive precision,
recall and F1, handling zero denominators.

**Exercise 4 --- Outlier clipping**

For each feature, clip values to the 1st and 99th percentiles. Use
`np.percentile(X, [1, 99], axis=0)` and broadcasting. Explain why
percentile thresholds should be fit on training data and reused on
validation/test data.

**Exercise 5 --- Mini-batch generation**

Shuffle sample indices and return batches of size 32. Decide whether to
include the final incomplete batch. Ensure X and y remain aligned.

### NumPy likely interview questions

1.  Python list versus NumPy array?
2.  What is vectorization and why is it faster?
3.  Explain `shape`, `ndim`, `dtype` and `axis`.
4.  Difference between a view and a copy?
5.  Explain broadcasting with an example.
6.  What does `keepdims=True` do?
7.  How do you handle NaN values?
8.  How do you calculate row-wise and column-wise means?
9.  Why can a reshape fail?
10. How do you avoid numerical overflow in softmax?
11. How would you process a large array without excessive memory use?

------------------------------------------------------------------------

# 4. pandas

pandas is used for tabular data manipulation. Know `Series`,
`DataFrame`, indexing, missing values, grouping, joining, sorting and
time handling.

## 4.1 Create and inspect a DataFrame

``` python
import pandas as pd

df = pd.DataFrame({
    "src_ip": ["A", "B", "A"],
    "bytes": [100, 50, 25],
    "label": [0, 1, 0],
})

df.head()
df.tail()
df.shape
df.columns
df.dtypes
df.info()
df.describe(include="all")
df["src_ip"]
df[["src_ip", "bytes"]]
```

A `Series` is one-dimensional; a `DataFrame` is two-dimensional.

## 4.2 Select and filter

``` python
df.loc[0, "bytes"]        # label-based
df.iloc[0, 1]             # integer-position-based
df[df["bytes"] > 50]
df.loc[df["bytes"] > 50, ["src_ip", "bytes"]]
df.query("bytes > 50")
```

Use `.loc` for labels and boolean conditions, `.iloc` for positional
indexing. Avoid chained assignment such as
`df[df["bytes"] > 50]["flag"] = 1`; use `.loc`.

## 4.3 Missing data

``` python
df.isna().sum()
df.dropna(subset=["src_ip"])
df["bytes"] = df["bytes"].fillna(df["bytes"].median())
df["category"] = df["category"].fillna("unknown")
```

Do not compute imputation statistics from the full dataset before
splitting. Fit them on training data using a pipeline.

## 4.4 Transform and create features

``` python
df["bytes_kb"] = df["bytes"] / 1024
df["is_large"] = (df["bytes"] > 1000).astype("int8")
df["src_ip"] = df["src_ip"].str.strip()
df["hour"] = pd.to_datetime(df["timestamp"], errors="coerce").dt.hour
```

Use `.map()` for mapping one column, `.apply()` for flexible functions,
and vectorized pandas operations when possible. `apply(axis=1)` can be
slow on large data.

## 4.5 GroupBy and aggregation

``` python
summary = (
    df.groupby("src_ip", as_index=False)
      .agg(total_bytes=("bytes", "sum"),
           mean_bytes=("bytes", "mean"),
           event_count=("bytes", "size"))
)
```

Understand: - `count()` counts non-null values. - `size()` counts rows,
including rows with nulls in other columns. - `transform()` returns a
result aligned to the original index. - `agg()` reduces groups to
summary rows.

**Exercise --- Identify high-volume source IPs**

Aggregate total bytes and event count by source IP. Flag IPs above the
95th percentile of total bytes. Explain whether the percentile is global
or computed within a time window.

## 4.6 Merge, join and concatenate

``` python
events = pd.DataFrame({"ip": ["A", "B"], "bytes": [100, 50]})
intel = pd.DataFrame({"ip": ["A", "C"], "reputation": ["bad", "unknown"]})

merged = events.merge(intel, on="ip", how="left")
combined = pd.concat([events, events], ignore_index=True)
```

Know `inner`, `left`, `right`, and `outer` joins. Check join keys for
duplicates because duplicate keys can multiply rows. Use
`validate="many_to_one"` or another appropriate validation mode when
useful.

## 4.7 Sorting, duplicates and types

``` python
df.sort_values("bytes", ascending=False)
df.drop_duplicates(subset=["src_ip"], keep="last")
df["bytes"] = pd.to_numeric(df["bytes"], errors="coerce")
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
```

For timestamps, think about timezone consistency, invalid values and
chronological sorting.

## 4.8 pandas exercises

**Exercise 1 --- Clean network event data**

Given columns `timestamp`, `src_ip`, `dst_ip`, `bytes`, `protocol`: -
Parse timestamp as UTC; invalid timestamps become `NaT`. - Remove rows
missing source IP or destination IP. - Convert bytes to numeric; invalid
values become missing. - Fill missing bytes with zero only if that is an
agreed data rule. - Normalize protocol strings to uppercase. - Remove
exact duplicate records. - Report how many rows were removed at each
stage.

**Exercise 2 --- Per-IP rolling traffic**

Sort events by timestamp, group by source IP and calculate a rolling
5-event mean of bytes. Be careful with index alignment after
`groupby().rolling()`.

**Exercise 3 --- Join threat intelligence**

Join events to an IP reputation table. Explain why a left join is
appropriate if all events must be retained. Report unmatched IP count.

**Exercise 4 --- Label imbalance**

Calculate the number and percentage of each class. Use `value_counts()`
and `value_counts(normalize=True)`.

**Exercise 5 --- Time-based aggregation**

Resample timestamped events into 5-minute buckets and calculate event
count and total bytes. Ensure timestamp is a datetime index or use an
appropriate `on=` argument.

### pandas likely interview questions

1.  Series versus DataFrame?
2.  `.loc` versus `.iloc`?
3.  `merge` versus `concat`?
4.  `groupby().agg()` versus `transform()`?
5.  `count()` versus `size()`?
6.  How do you detect and handle missing values?
7.  How do you avoid chained assignment?
8.  How do you handle duplicate join keys?
9.  How do you parse and resample timestamps?
10. Why is `apply(axis=1)` often slower than vectorized operations?
11. How do you process data larger than RAM?
12. How do you prevent data leakage during preprocessing?

------------------------------------------------------------------------

# 5. SciPy

SciPy builds on NumPy and provides scientific algorithms. You may not
need every module, but understand common uses.

## 5.1 Statistics

``` python
from scipy import stats

values = np.array([1, 2, 2, 3, 10])
stats.zscore(values)
stats.median_abs_deviation(values)
stats.ttest_ind([1, 2, 3], [2, 3, 4], equal_var=False)
```

Know the difference between mean, median, standard deviation, variance,
percentiles and robust statistics. A z-score is sensitive to outliers
because it uses mean and standard deviation; median absolute deviation
is more robust.

## 5.2 Distance calculations

``` python
from scipy.spatial.distance import cdist, cosine, euclidean

A = np.array([[0, 0], [1, 1]])
B = np.array([[1, 0], [2, 2]])
distances = cdist(A, B, metric="euclidean")
```

Know Euclidean, Manhattan and cosine distance. Cosine distance is useful
when vector direction matters more than magnitude.

## 5.3 Sparse matrices

Sparse matrices store non-zero values efficiently. They are useful for
high-dimensional, mostly-zero features such as one-hot encoded text
features.

``` python
from scipy.sparse import csr_matrix

dense = np.array([[0, 1, 0], [2, 0, 0]])
sparse = csr_matrix(dense)
```

Know CSR (efficient row operations) and CSC (efficient column
operations) at a high level. Avoid converting a large sparse matrix to
dense unless memory is known to be sufficient.

### SciPy exercises

1.  Compute Euclidean distances between a set of event feature vectors
    and known centroids using `cdist`.
2.  Calculate z-scores and identify values with absolute z-score above
    3; discuss why this can fail for skewed distributions.
3.  Compare mean/std outlier detection with median/MAD.
4.  Convert a one-hot-like matrix to CSR and compare its stored non-zero
    count with total elements.
5.  Run a two-sample Welch t-test and explain the null hypothesis and
    limitations. Do not treat statistical significance as proof of
    practical importance.

### SciPy likely questions

-   NumPy versus SciPy?
-   Dense versus sparse matrix?
-   CSR versus CSC?
-   Euclidean versus cosine distance?
-   What is a z-score?
-   Why are robust statistics useful for network traffic?

------------------------------------------------------------------------

# 6. scikit-learn

scikit-learn is a standard library for classical ML. Interviewers often
care more about correct methodology and evaluation than about memorizing
estimator parameters.

## 6.1 Standard workflow

``` python
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)
print(classification_report(y_test, pred))
```

Why a pipeline? - Preprocessing is fitted only on training folds. - It
reduces leakage risk. - It keeps transformations and estimator
together. - It makes cross-validation and deployment more consistent.

## 6.2 Train, validation and test

-   **Training set:** Fit model parameters.
-   **Validation set / cross-validation:** Choose model and
    hyperparameters.
-   **Test set:** Final unbiased estimate; do not repeatedly tune
    against it.

For time-dependent network data, random splitting can leak future
patterns into training. Consider chronological splitting. For repeated
entities (e.g., the same host or user), consider group-based splitting.

## 6.3 Preprocessing

``` python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

numeric_features = ["bytes", "duration"]
categorical_features = ["protocol"]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocess = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features),
])
```

Scaling is often important for distance-based and gradient-based models,
but not generally required for tree-based models. One-hot encoding is
common for nominal categories. Never use an arbitrary numeric mapping
for unordered categories unless its meaning is justified.

## 6.4 Algorithms to recognize

  --------------------------------------------------------------------------
  Algorithm               Basic idea                 Typical considerations
  ----------------------- -------------------------- -----------------------
  Logistic Regression     Linear decision boundary   Scaling,
                          with probabilistic output  regularization,
                                                     interpretable baseline

  Decision Tree           Recursive feature splits   Nonlinear,
                                                     interpretable, can
                                                     overfit

  Random Forest           Ensemble of randomized     Robust baseline, less
                          trees                      scaling-sensitive

  Gradient Boosting       Sequentially improves      Strong tabular
                          errors                     performance, tuning
                                                     matters

  k-NN                    Predicts from nearby       Scaling and distance
                          samples                    matter; prediction can
                                                     be costly

  SVM                     Finds a margin-based       Scaling important;
                          boundary                   kernel choice and scale
                                                     matter

  Naive Bayes             Uses                       Fast baseline, often
                          conditional-independence   useful for text
                          assumption                 

  Isolation Forest        Isolates unusual           Unsupervised anomaly
                          observations               detection;
                                                     contamination is a
                                                     parameter
  --------------------------------------------------------------------------

## 6.5 Classification metrics

Confusion matrix:

                      Predicted positive   Predicted negative
  ----------------- -------------------- --------------------
  Actual positive                     TP                   FN
  Actual negative                     FP                   TN

\[ Precision = `\frac{TP}{TP+FP}`{=tex} `\qquad`{=tex} Recall =
`\frac{TP}{TP+FN}`{=tex} \]

\[ F1 = 2
`\cdot `{=tex}`\frac{Precision \cdot Recall}{Precision+Recall}`{=tex} \]

-   **Accuracy:** Overall fraction correct; can be misleading on
    imbalanced data.
-   **Precision:** Of predicted alerts, how many are real? Important
    when false positives are expensive.
-   **Recall:** Of real attacks, how many were detected? Important when
    missed attacks are expensive.
-   **F1:** Harmonic mean of precision and recall.
-   **PR-AUC:** Often informative for rare positive classes.
-   **ROC-AUC:** Measures ranking quality across thresholds; can look
    optimistic with severe imbalance.
-   **Confusion matrix:** Shows the types of errors.

For a security detector, discuss operational costs: false positives
create analyst workload; false negatives allow threats to pass. Select a
threshold based on the use case, not automatically 0.5.

## 6.6 Cross-validation and tuning

``` python
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(
    pipe, X_train, y_train, cv=cv,
    scoring=["precision", "recall", "f1", "roc_auc"]
)

search = GridSearchCV(
    pipe,
    param_grid={"model__C": [0.01, 0.1, 1, 10]},
    scoring="f1",
    cv=cv,
    n_jobs=-1,
)
search.fit(X_train, y_train)
```

For rare attacks, stratification helps preserve class proportions. For
temporal data, use time-aware validation instead of shuffled folds.
Hyperparameter tuning must happen without touching the final test set.

## 6.7 Class imbalance

Options include: - `class_weight="balanced"` for supported estimators. -
Threshold tuning based on precision/recall trade-offs. - Resampling
techniques applied only inside training folds. - Collecting more
representative minority-class examples. - Using PR-AUC, recall,
precision and per-class metrics rather than accuracy alone.

Do not oversample before splitting; duplicates or synthetic samples can
leak into validation/test data.

## 6.8 Feature importance and explainability

Tree feature importance can be biased toward features with many possible
split points. Permutation importance measures score reduction when a
feature is shuffled. Correlated features can make importance hard to
interpret. Explain the difference between correlation, importance and
causation.

## 6.9 Model persistence

``` python
import joblib

joblib.dump(pipe, "model.joblib")
loaded = joblib.load("model.joblib")
predictions = loaded.predict(X_test)
```

Only load model artifacts from trusted sources. Pickle/joblib
deserialization can execute code; do not load untrusted files. Record
the Python and library versions used to train the artifact.

## 6.10 scikit-learn exercises

**Exercise 1 --- Build a baseline attack classifier**

Use a tabular dataset with numeric features and a binary label: 1.
Inspect class distribution. 2. Split train/test with stratification. 3.
Build imputation + scaling + logistic regression pipeline. 4. Evaluate
precision, recall, F1, ROC-AUC and confusion matrix. 5. Explain which
metric matters most for the product and why.

**Exercise 2 --- Compare models**

Compare logistic regression, decision tree and random forest using the
same split and cross-validation folds. Report mean and standard
deviation of F1 and recall. Avoid selecting a model from one lucky
split.

**Exercise 3 --- Tune threshold**

Use `predict_proba` and calculate precision/recall at thresholds 0.2,
0.4, 0.6 and 0.8. Explain how the alert volume and missed-attack rate
change.

**Exercise 4 --- Avoid leakage**

Create a pipeline that imputes missing values and scales features.
Explain why fitting a scaler on the full dataset before splitting is
leakage.

**Exercise 5 --- Time-based evaluation**

Sort events by time. Train on earlier data and evaluate on later data.
Explain why random splitting may overestimate performance when traffic
patterns evolve.

**Exercise 6 --- Anomaly detection**

Train `IsolationForest` on mostly normal traffic. Inspect anomaly scores
and evaluate against labels if available. Explain why unsupervised
anomaly detection does not automatically identify malicious activity.

### scikit-learn likely interview questions

1.  What is the difference between fit, transform, fit_transform and
    predict?
2.  Why use a pipeline?
3.  What is data leakage? Give a concrete example.
4.  Why stratify a split?
5.  Random split versus time-based split?
6.  Precision versus recall? Which matters for an NDR detector?
7.  Why is accuracy misleading for rare attacks?
8.  ROC-AUC versus PR-AUC?
9.  What is regularization? L1 versus L2?
10. Overfitting versus underfitting?
11. Bias-variance trade-off?
12. What is cross-validation?
13. How do you tune a decision threshold?
14. How do you handle categorical and missing features?
15. How do you deal with class imbalance?
16. How do you interpret feature importance?
17. How do you persist and reload a model safely?
18. What changes when data is time-dependent or grouped by host/user?

------------------------------------------------------------------------

# 7. PyTorch

PyTorch is a tensor and deep-learning framework. For a CPU-only
interview, focus on tensor shapes, autograd, modules, loss functions,
optimizers and a clean training/evaluation loop.

## 7.1 Tensors

``` python
import torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
zeros = torch.zeros((2, 3))
rand = torch.randn((4, 5))
x.shape
x.dtype
x.device
x.reshape(4)
x.unsqueeze(0)
x.squeeze()
```

A tensor is a multi-dimensional array. Check shape, dtype and device
when debugging. Model parameters and inputs must be compatible.

## 7.2 Autograd

``` python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2 + 3 * x
y.backward()
print(x.grad)  # derivative: 2*x + 3 = 7
```

Autograd records operations and calculates gradients during
backpropagation. Gradients accumulate by default, so clear them before
the next optimizer step.

## 7.3 Dataset and DataLoader

``` python
from torch.utils.data import TensorDataset, DataLoader

X = torch.randn(100, 4)
y = torch.randint(0, 2, (100,))
dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=16, shuffle=True)
```

A `Dataset` defines how samples are retrieved. A `DataLoader` batches
and optionally shuffles them.

## 7.4 Define a small model

``` python
import torch.nn as nn

class BinaryClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.network(x)
```

For binary classification, a final raw logit with `BCEWithLogitsLoss` is
numerically preferable to applying sigmoid in the model and then using
`BCELoss`.

## 7.5 Training loop

``` python
model = BinaryClassifier(input_dim=4)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(10):
    model.train()
    total_loss = 0.0

    for xb, yb in loader:
        yb = yb.float().view(-1, 1)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * xb.size(0)

    print(f"epoch={epoch + 1}, loss={total_loss / len(dataset):.4f}")
```

Be able to explain: 1. `model.train()` enables training behavior such as
dropout. 2. `zero_grad()` clears accumulated gradients. 3. Forward pass
produces predictions/logits. 4. Loss compares output with targets. 5.
`backward()` computes gradients. 6. `step()` updates parameters.

## 7.6 Evaluation and inference

``` python
model.eval()
all_probs = []

with torch.no_grad():
    for xb, _ in loader:
        logits = model(xb)
        probs = torch.sigmoid(logits)
        all_probs.append(probs)
```

`eval()` changes modules such as dropout and batch normalization.
`torch.no_grad()` disables gradient tracking to save memory and
computation. They do different things and are commonly used together for
inference.

## 7.7 Save and load

``` python
torch.save(model.state_dict(), "model.pt")

model2 = BinaryClassifier(input_dim=4)
state = torch.load("model.pt", map_location="cpu", weights_only=True)
model2.load_state_dict(state)
model2.eval()
```

Prefer saving a `state_dict` for model weights. Keep model
architecture/configuration and preprocessing metadata as well. Only load
trusted artifacts and follow the installed PyTorch version's
serialization guidance.

## 7.8 PyTorch exercises

**Exercise 1 --- Tensor shape operations**

Given `x` of shape `(32, 10)`, produce: - `(32, 10, 1)` with
`unsqueeze(-1)`. - `(1, 32, 10)` with `unsqueeze(0)`. - A flat vector of
320 elements with `reshape(-1)`.

Explain batch dimension and feature dimension.

**Exercise 2 --- Linear layer dimensions**

Given input `(batch_size, 12)` and `nn.Linear(12, 5)`, what is the
output shape? Answer: `(batch_size, 5)`. Explain weight and bias
dimensions.

**Exercise 3 --- Implement a training loop**

Train a small binary classifier on synthetic data. Print average loss
per epoch. Confirm that loss generally trends downward, but explain why
it need not decrease at every individual batch.

**Exercise 4 --- Fix a shape bug**

A model outputs `(batch, 1)` but labels have shape `(batch,)`. Align the
shapes deliberately using `view(-1, 1)` or an equivalent method. Do not
rely on accidental broadcasting.

**Exercise 5 --- Compare loss functions**

Explain: - `CrossEntropyLoss`: multi-class logits; target usually
integer class indices. - `BCEWithLogitsLoss`: binary or multi-label
logits; targets are floating-point values in `[0, 1]`. - `MSELoss`:
regression-style squared error.

Do not apply softmax before `CrossEntropyLoss` or sigmoid before
`BCEWithLogitsLoss` during training.

**Exercise 6 --- Detect overfitting**

Plot training and validation loss across epochs. Explain early stopping,
regularization, dropout and the need for a separate test set.

### PyTorch likely interview questions

1.  NumPy array versus PyTorch tensor?
2.  What does `requires_grad=True` mean?
3.  Explain forward pass and backpropagation.
4.  Why call `optimizer.zero_grad()`?
5.  What do `model.train()` and `model.eval()` do?
6.  `torch.no_grad()` versus `model.eval()`?
7.  What is a batch and an epoch?
8.  What is a learning rate?
9.  What is the role of an optimizer?
10. Why use `BCEWithLogitsLoss`?
11. `CrossEntropyLoss` input and target shapes?
12. What causes a tensor shape mismatch?
13. What are Dataset and DataLoader?
14. How do you save and reload model weights?
15. How would you debug NaN loss or exploding gradients?

------------------------------------------------------------------------

# 8. Matplotlib

Matplotlib is used to inspect data, communicate model performance and
debug training.

## 8.1 Basic plots

``` python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4))
plt.plot([1, 2, 3], [0.8, 0.6, 0.4], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training loss")
plt.grid(True)
plt.tight_layout()
plt.show()
```

Know: - `plot`: line plot. - `scatter`: relationship between two
variables. - `hist`: distribution. - `bar`: category comparison. -
`imshow`: matrix/heatmap-like visualization. - `subplots`: multiple axes
in one figure. - `savefig`: save a figure.

## 8.2 Useful ML plots

``` python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hist(df["bytes"].dropna(), bins=30)
axes[0].set_title("Bytes distribution")

axes[1].scatter(df["duration"], df["bytes"], alpha=0.5)
axes[1].set_xlabel("Duration")
axes[1].set_ylabel("Bytes")
plt.tight_layout()
plt.show()
```

A confusion matrix can be displayed with `imshow`, labels and a
colorbar. For a production report, include class labels and counts
rather than relying on color alone.

## 8.3 Matplotlib exercises

1.  Plot a histogram of network-flow byte counts. Try a logarithmic
    x-axis if values are heavily skewed.
2.  Plot benign and malicious score distributions on the same axes.
3.  Plot training and validation loss by epoch and identify possible
    overfitting.
4.  Plot precision and recall against classification threshold.
5.  Display a confusion matrix with axis labels and numeric annotations.
6.  Plot a time series of event count per five-minute interval.

### Matplotlib likely questions

-   Line plot versus scatter plot?
-   Histogram versus bar chart?
-   How do you create multiple subplots?
-   How do you label axes and add a legend?
-   How do you save a plot?
-   Why might a log scale help with network traffic distributions?
-   How would you visualize an imbalanced classifier?

------------------------------------------------------------------------

# 9. joblib, JupyterLab and environment setup

## 9.1 Create a virtual environment

**Windows PowerShell**

``` powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux / macOS**

``` bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Check:

``` bash
python --version
python -m pip --version
```

If PowerShell blocks activation, use the environment's Python directly
or follow your organization's approved execution-policy guidance. Do not
change system-wide policy unnecessarily.

## 9.2 Example requirements.txt

``` text
numpy
pandas
scipy
scikit-learn
torch
joblib
matplotlib
jupyterlab
pytest
```

For a reproducible project, pin versions after testing in the target
environment. PyTorch installation commands can vary by operating system
and CPU/CUDA needs; use the official selector for the appropriate wheel.
A CPU-only wheel is sufficient for these exercises.

Install:

``` bash
python -m pip install -r requirements.txt
```

Start JupyterLab:

``` bash
jupyter lab
```

## 9.3 Environment variables and .env

A `.env` file stores local configuration values. Do not commit secrets
to Git.

Example `.env`:

``` text
APP_ENV=development
LOG_LEVEL=INFO
MODEL_PATH=models/model.joblib
API_TOKEN=replace_with_local_test_value
```

Read it with `python-dotenv` if that package is installed:

``` bash
python -m pip install python-dotenv
```

``` python
import os
from dotenv import load_dotenv

load_dotenv()
app_env = os.getenv("APP_ENV", "development")
model_path = os.getenv("MODEL_PATH", "model.joblib")
```

Add `.env` to `.gitignore`. Commit a `.env.example` containing
placeholder values, not real secrets. For production, use a managed
secrets store rather than a checked-in file.

## 9.4 joblib

``` python
import joblib

joblib.dump({"threshold": 0.7}, "config.joblib")
config = joblib.load("config.joblib")
```

For ML models, save the full fitted scikit-learn pipeline so inference
uses the same preprocessing. Treat joblib files as trusted executable
artifacts, not harmless data files.

## 9.5 Jupyter habits

-   Restart kernel and run all cells to verify reproducibility.
-   Keep imports and configuration near the top.
-   Set random seeds where reproducibility matters.
-   Avoid hidden dependencies on variables created by running cells out
    of order.
-   Move reusable logic into `.py` modules and test it.
-   Do not expose API keys in notebook output.

------------------------------------------------------------------------

# 10. Integrated interview exercises

These combine multiple libraries and are closer to realistic live-coding
tasks.

## Exercise A --- Network event feature engineering

**Input:** A DataFrame containing `timestamp`, `src_ip`, `dst_ip`,
`bytes`, `duration`, `protocol` and `label`.

**Tasks** 1. Validate required columns. 2. Parse timestamp and numeric
fields. 3. Remove invalid rows and report rejection counts. 4. Create
hour-of-day and bytes-per-second features. 5. Aggregate event count and
total bytes by source IP. 6. Create a binary label distribution report.
7. Plot the bytes distribution. 8. Explain how you would split the data
without temporal leakage.

**What the interviewer is testing:** pandas fluency, validation, feature
engineering, edge cases and awareness of leakage.

## Exercise B --- Train and evaluate an imbalanced detector

**Tasks** 1. Split data into train and test with stratification (or
chronologically if time-dependent). 2. Build an imputation + scaling +
logistic regression pipeline. 3. Train the model. 4. Report confusion
matrix, precision, recall, F1 and PR-AUC. 5. Tune the threshold using
validation data. 6. Save the complete pipeline using joblib. 7. Reload
it and verify predictions.

**What the interviewer is testing:** scikit-learn workflow, metrics,
imbalance, thresholding and reproducibility.

## Exercise C --- Implement anomaly scoring

**Tasks** 1. Create a NumPy feature matrix. 2. Normalize using
training-set statistics. 3. Calculate distance to a normal-traffic
centroid. 4. Rank events by distance. 5. Use a percentile threshold to
flag anomalies. 6. Plot score distribution. 7. Discuss why distance
alone does not prove maliciousness.

**What the interviewer is testing:** NumPy broadcasting, scaling,
distance metrics and sound interpretation.

## Exercise D --- Implement a PyTorch binary classifier

**Tasks** 1. Convert NumPy arrays to float tensors. 2. Create a Dataset
and DataLoader. 3. Build a two-layer neural network. 4. Train using
`BCEWithLogitsLoss` and Adam. 5. Evaluate using `eval()` and
`no_grad()`. 6. Convert probabilities to predictions using a threshold.
7. Plot training loss and discuss overfitting.

**What the interviewer is testing:** tensor shapes, gradients, model
lifecycle and evaluation discipline.

## Exercise E --- Secure model-serving design discussion

Describe a small inference API for a trained model: - Validate request
schema and feature types. - Reject missing, extra or malformed fields
according to an explicit contract. - Load a trusted model artifact at
startup. - Keep secrets outside source code. - Apply authentication and
authorization. - Add request size limits, timeouts and rate limits. -
Log request IDs and safe operational metadata; avoid logging credentials
or sensitive payloads. - Version the model and feature schema
together. - Monitor latency, errors, prediction distribution and
drift. - Define fallback behavior if the model is unavailable.

This is a design discussion, not a requirement to build a full API
unless asked.

------------------------------------------------------------------------

# 11. High-probability live-coding prompts

Practise implementing these from a blank editor, without autocomplete.
The exact questions cannot be predicted, but these are common patterns
for the stated prerequisites.

## Python fundamentals and algorithms

1.  Count frequencies of values in a list.
2.  Find the first non-repeating character.
3.  Remove duplicates while preserving order.
4.  Find two numbers that sum to a target.
5.  Find the second-largest distinct value.
6.  Check balanced parentheses.
7.  Merge two sorted lists.
8.  Find the top-k frequent items.
9.  Group events by source IP.
10. Implement a sliding-window sum or maximum.
11. Find duplicate records using a key.
12. Parse JSON lines and handle malformed records.

## NumPy

13. Normalize each column of a matrix.
14. Calculate row-wise and column-wise statistics.
15. Implement softmax stably.
16. Calculate pairwise distances.
17. Implement a confusion matrix and F1 score.
18. Replace or impute NaNs.
19. Clip outliers by percentile.
20. Create mini-batches from arrays without misaligning labels.

## pandas

21. Clean a DataFrame with invalid numeric values and missing
    timestamps.
22. Group by IP and aggregate bytes/counts.
23. Merge events with an intelligence table.
24. Calculate rolling statistics by entity.
25. Find top IPs by traffic volume.
26. Detect class imbalance.
27. Resample events into time windows.
28. Find duplicate rows and explain the chosen key.

## ML / PyTorch

29. Build a leakage-safe scikit-learn pipeline.
30. Compare precision, recall and F1 for an imbalanced detector.
31. Explain and demonstrate data leakage.
32. Tune a classification threshold.
33. Train a simple logistic regression model.
34. Train a small PyTorch binary classifier.
35. Debug a tensor shape mismatch.
36. Save and reload a fitted model.

------------------------------------------------------------------------

# 12. Answer framework for common conceptual questions

Use a concise structure: **definition → why it matters → example →
caveat**.

### Example: What is data leakage?

Data leakage occurs when information unavailable at prediction time
influences model training or evaluation. For example, fitting a scaler
or imputer on the full dataset before splitting allows test-set
statistics to influence training. Use a pipeline and fit preprocessing
only on training folds. In time-dependent security data, random
splitting can also leak future behavior into training.

### Example: Precision or recall for an attack detector?

Recall measures the fraction of actual attacks detected; precision
measures the fraction of generated alerts that are genuine. High recall
reduces missed attacks but can create many false alerts. High precision
reduces analyst workload but may miss attacks. The right operating point
depends on threat severity, analyst capacity and the cost of false
negatives.

### Example: Why NumPy instead of Python lists?

NumPy arrays use homogeneous dtypes and contiguous or structured memory
layouts, enabling vectorized operations implemented in optimized native
code. Python lists hold references to Python objects and typically incur
more per-element overhead. NumPy is usually preferable for numerical
matrices, while lists and dictionaries are convenient for
general-purpose structures.

### Example: Why use a scikit-learn Pipeline?

It packages preprocessing and the estimator into one object, ensuring
transformations are fitted consistently inside each training fold. It
reduces leakage risk, makes cross-validation safer and simplifies
deployment because the same preprocessing is applied at inference time.

### Example: Why `model.eval()` and `torch.no_grad()`?

`model.eval()` changes the behavior of modules such as dropout and batch
normalization. `torch.no_grad()` disables gradient tracking. During
ordinary inference, use both; neither is a replacement for the other.

------------------------------------------------------------------------

# 13. Final readiness checklist

You are ready for a practical interview when you can do the following
without looking up basic syntax:

-   [ ] Explain list, tuple, set, dictionary, stack, queue and heap.
-   [ ] Implement frequency counting, deduplication, top-k and
    sliding-window patterns.
-   [ ] State time and space complexity for your solution.
-   [ ] Use NumPy shape, axis, broadcasting, masking and vectorization
    correctly.
-   [ ] Explain view versus copy and avoid accidental broadcasting.
-   [ ] Clean, filter, group, merge and resample a pandas DataFrame.
-   [ ] Handle missing values and malformed input deliberately.
-   [ ] Build a scikit-learn Pipeline with preprocessing and a
    classifier.
-   [ ] Explain leakage, stratification, cross-validation and time-based
    splits.
-   [ ] Evaluate an imbalanced classifier using precision, recall, F1
    and PR-AUC.
-   [ ] Explain and implement a PyTorch training loop.
-   [ ] Debug tensor shape and dtype problems.
-   [ ] Use Matplotlib for distributions, confusion matrices and
    learning curves.
-   [ ] Save and reload a trusted model artifact with joblib or a
    PyTorch state dictionary.
-   [ ] Create and activate a virtual environment and install
    requirements.
-   [ ] Explain how to protect `.env` values and avoid committing
    secrets.
-   [ ] Write readable code with input validation and meaningful tests.

## Recommended final mock interview

Set a 60-minute timer: - 10 min: Python data structure problem. - 15
min: NumPy or pandas transformation. - 20 min: scikit-learn model
pipeline and metric interpretation. - 10 min: PyTorch
tensor/training-loop question. - 5 min: explain complexity, edge cases
and production considerations.

**Most important advice:** Do not try to memorize every function.
Practise writing small, correct functions, inspecting shapes, handling
edge cases, explaining trade-offs and testing your output. In an applied
AI/security interview, sound data handling and evaluation methodology
are just as important as model code.
