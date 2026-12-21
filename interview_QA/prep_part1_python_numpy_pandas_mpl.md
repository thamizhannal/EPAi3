# Interview Prep, Part 1: Python Data Structures, NumPy, pandas, Matplotlib

Each section has: **core concepts**, a **Q&A bank** (the questions interviewers ask most), and **exercises** with full solutions in collapsible blocks.

Part 2 covers scikit-learn, PyTorch, and ML questions with exercises.

---

## Table of Contents

1. [Lists](#1-lists)
2. [Tuples](#2-tuples)
3. [Dictionaries](#3-dictionaries)
4. [Sets](#4-sets)
5. [Strings](#5-strings)
6. [collections module](#6-collections-module)
7. [Heaps (heapq)](#7-heaps-heapq)
8. [Binary search (bisect)](#8-binary-search-bisect)
9. [Stacks and Queues](#9-stacks-and-queues)
10. [Linked Lists](#10-linked-lists)
11. [Trees and BSTs](#11-trees-and-bsts)
12. [Graphs](#12-graphs)
13. [2D Grids / Matrices](#13-2d-grids--matrices)
14. [Iterators, Generators, itertools](#14-iterators-generators-itertools)
15. [Python OOP, Decorators, Context Managers](#15-python-oop-decorators-context-managers)
16. [NumPy](#16-numpy)
17. [pandas](#17-pandas)
18. [Matplotlib](#18-matplotlib)

---

## 1. Lists

### Core concepts
- A list is a **dynamic array** of references to objects.
- `append` is amortized **O(1)** because the list over-allocates capacity.
- `insert(0, x)` and `pop(0)` are **O(n)** because every element shifts.
- `x in list` is **O(n)**.
- `list.sort()` uses **Timsort**: O(n log n), stable, in place. `sorted()` returns a new list.

| Operation | Complexity |
|---|---|
| `a[i]`, `a[i]=x` | O(1) |
| `append`, `pop()` (end) | O(1) amortized |
| `insert(i,x)`, `pop(i)`, `del a[i]` | O(n) |
| `x in a`, `a.index(x)`, `a.remove(x)` | O(n) |
| `a[i:j]` (slice) | O(j−i) |
| `sort()` | O(n log n) |

### Q&A

**Q1. How is a Python list implemented?**
A dynamic array of pointers to objects, not a linked list. Random access is O(1). Appends are amortized O(1) because growth happens in chunks.

**Q2. What is the difference between `append`, `extend`, and `+`?**
`append(x)` adds one element as a single item. `extend(it)` adds each element of an iterable in place. `a + b` creates a new list of length len(a)+len(b), which is O(n+m), and does not modify either operand.

**Q3. What is wrong with `grid = [[0]*3]*3`?**
`*3` copies references, so all three rows are the same list object. Use `[[0]*3 for _ in range(3)]`.

**Q4. How do you remove items while iterating?**
Don't remove from a list while iterating over it, because indices shift and items get skipped. Build a new list with a comprehension, or iterate over a copy, or iterate backwards by index.

**Q5. `remove` vs `pop` vs `del`?**
`remove(value)` deletes the first match and raises `ValueError` if missing. `pop(i)` removes and returns the item at index `i`, default last. `del a[i]` or `del a[i:j]` deletes without returning.

**Q6. Is `sort` stable? Why does it matter?**
Yes. Equal elements keep their original relative order. This matters when you sort by one key and then by another. Sorting by age and then stable-sorting by name keeps age order within each name.

**Q7. What is the cost of `list` membership vs `set` membership?**
List membership is O(n) because it scans. Set membership is O(1) on average. Convert a list to a set first when you do many lookups.

**Q8. What are the trade-offs of a list versus `array.array` or a NumPy array?**
Lists hold any mixed object types and are flexible, but they use more memory and are slow for numeric loops. `array.array` and NumPy store raw typed values in contiguous memory, so they are compact and fast for numeric work.

**Q9. How does slicing work and what does it cost?**
`a[i:j:k]` creates a new list containing copies of the references, so it costs O(j−i). Assigning to a slice can change the length: `a[1:3] = [9]` shortens the list.

**Q10. How do you get the index and the value together?**
Use `enumerate`: `for i, x in enumerate(a):`.

### Exercises

**L1. Rotate a list right by k positions in place-equivalent O(n) time.**
Example: `[1,2,3,4,5,6,7]`, k=3 → `[5,6,7,1,2,3,4]`.

<details><summary>Solution</summary>

```python
def rotate(a, k):
    n = len(a)
    if n == 0:
        return a
    k %= n
    return a[n - k:] + a[:n - k]   # k=0 gives a[n:] + a[:n] = a

rotate([1,2,3,4,5,6,7], 3)   # [5, 6, 7, 1, 2, 3, 4]
```
Q: Can you do it in O(1) extra space? A: Yes, with three reversals: reverse the whole list, reverse the first k, then reverse the rest.
</details>

**L2. Move all zeros to the end, keeping the order of non-zero items, in place.**

<details><summary>Solution</summary>

```python
def move_zeros(a):
    w = 0                          # next write position for a non-zero
    for x in a:
        if x != 0:
            a[w] = x
            w += 1
    for i in range(w, len(a)):
        a[i] = 0
    return a

move_zeros([0,1,0,3,12])   # [1, 3, 12, 0, 0]
```
Time O(n), space O(1).
</details>

**L3. Flatten a nested list of arbitrary depth.**

<details><summary>Solution</summary>

```python
def flatten(x):
    for item in x:
        if isinstance(item, list):
            yield from flatten(item)
        else:
            yield item

list(flatten([1, [2, [3, 4]], 5]))   # [1, 2, 3, 4, 5]
```
Q: What if recursion depth is a concern? A: Use an explicit stack: push the iterator and pop when exhausted.
</details>

**L4. Merge overlapping intervals.** Example: `[[1,3],[2,6],[8,10],[15,18]]` → `[[1,6],[8,10],[15,18]]`.

<details><summary>Solution</summary>

```python
def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
```
Time O(n log n) from the sort.
</details>

**L5. Maximum subarray sum (Kadane's algorithm).**

<details><summary>Solution</summary>

```python
def max_subarray(a):
    best = cur = a[0]
    for x in a[1:]:
        cur = max(x, cur + x)      # extend the run or start a new one at x
        best = max(best, cur)
    return best

max_subarray([-2,1,-3,4,-1,2,1,-5,4])   # 6
```
</details>

**L6. Product of array except self, without division.**

<details><summary>Solution</summary>

```python
def product_except_self(a):
    n = len(a)
    out = [1] * n
    p = 1
    for i in range(n):            # prefix products
        out[i] = p
        p *= a[i]
    p = 1
    for i in range(n - 1, -1, -1):  # suffix products
        out[i] *= p
        p *= a[i]
    return out

product_except_self([1,2,3,4])   # [24, 12, 8, 6]
```
</details>

---

## 2. Tuples

### Core concepts
- **Immutable** sequence. Can be a dict key or set member if all its items are hashable.
- Slightly lighter and faster than lists, and signals intent: fixed-structure records.
- Packing and unpacking: `a, b = 1, 2`. Extended unpacking: `first, *rest = t`.
- A one-element tuple needs a comma: `(5,)`. `(5)` is just the integer 5.

### Q&A

**Q1. Why are tuples hashable but lists are not?**
Hashing requires a fixed hash value for the lifetime of the object. A list can change, so its hash could change. Tuples can be hashed only if every item is hashable: `hash((1, [2]))` raises `TypeError`.

**Q2. Tuple vs list: when do you choose each?**
Tuples for fixed-length heterogeneous records (like `(x, y)` or `(name, age)`), dictionary keys, and return values. Lists for homogeneous collections that change over time.

**Q3. Is a tuple truly immutable?**
The tuple's references are fixed, but a mutable object inside it can still change. `t = ([1], 2); t[0].append(3)` works.

**Q4. What is the difference between `(1,2) + (3,)` and `t.append`?**
Tuples have no `append`. Concatenation creates a new tuple in O(n+m).

**Q5. How do you swap two variables in Python?**
`a, b = b, a`. The right side is built as a tuple first, then unpacked.

**Q6. What is `namedtuple` and when would you use it?**
A tuple subclass with named fields: `Point = namedtuple("Point", "x y")`. Use it for readable, lightweight records. `dataclass` is the more feature-rich alternative.

**Q7. How do you return multiple values from a function?**
Return a tuple, which Python unpacks at the call site: `return q, r` and then `q, r = divmod(a, b)`.

### Exercises

**T1. Count unique unordered pairs in a list of (a, b) pairs.** Treat `(1,2)` and `(2,1)` as the same.

<details><summary>Solution</summary>

```python
def unique_unordered_pairs(pairs):
    return len({tuple(sorted(p)) for p in pairs})

unique_unordered_pairs([(1,2),(2,1),(3,4)])   # 2
```
</details>

**T2. Given `first, *middle, last = [1,2,3,4,5]`, what are the values?**

<details><summary>Solution</summary>

`first=1`, `middle=[2,3,4]` (a list, not a tuple), `last=5`. Starred targets always produce a list.
</details>

**T3. Use tuples as keys to store grid values sparsely.**

<details><summary>Solution</summary>

```python
grid = {}
grid[(0, 0)] = "start"
grid[(2, 5)] = "wall"
grid.get((1, 1), ".")   # "." because it is missing
```
Sparse dict keyed by coordinates saves memory when most cells are empty.
</details>

---

## 3. Dictionaries

### Core concepts
- Hash table. Average **O(1)** get, set, delete, and membership. Worst case O(n) under heavy collisions.
- Keys must be hashable. Values can be anything.
- **Insertion-ordered** since Python 3.7.
- Views: `keys()`, `values()`, `items()` are live and cheap.
- Merging: `{**a, **b}` or `a | b` (3.9+). Later keys win.

### Q&A

**Q1. How does a dict work internally?**
It hashes the key to an index in an array of slots, then probes on collision. Python uses open addressing with a compact entries array, which also keeps insertion order.

**Q2. Why must dict keys be immutable or hashable?**
The hash must stay constant. If a key changed after insertion, the dict would look in the wrong slot and lose the entry.

**Q3. What happens if you modify a dict while iterating over it?**
Adding or removing keys during iteration raises `RuntimeError: dictionary changed size during iteration`. Changing values for existing keys is allowed. Iterate over `list(d)` if you need to change keys.

**Q4. `d[k]` vs `d.get(k)` vs `d.setdefault(k, v)`?**
`d[k]` raises `KeyError` if missing. `get` returns `None` (or a default) without raising. `setdefault` returns the existing value or inserts the default and returns it.

**Q5. What does `defaultdict` do that `setdefault` doesn't?**
It calls a factory on missing keys automatically, so `groups[k].append(x)` works without checks. Clean code for grouping and counting.

**Q6. How do you merge two dicts? Which one wins on conflicts?**
`{**a, **b}` or `a | b`. Keys in `b` override `a`.

**Q7. Does dict lookup depend on insertion order?**
No. Order is only for iteration. Lookup is hash-based.

**Q8. How would you invert a dict?**
`{v: k for k, v in d.items()}`. Fails silently for duplicate values, so mention this trade-off.

**Q9. Dict vs `Counter` vs `defaultdict`?**
`Counter` is a dict subclass for counting, with `most_common`. `defaultdict` gives a default value for missing keys. Use the one that matches the intent.

**Q10. Memory considerations?**
Dicts have overhead per entry. For millions of small records, consider `__slots__`, tuples, or NumPy arrays.

### Exercises

**D1. Length of the longest substring without repeating characters.** Example: `"abcabcbb"` → 3.

<details><summary>Solution</summary>

```python
def length_of_longest_substring(s):
    last = {}              # char -> last index seen
    left = best = 0
    for right, ch in enumerate(s):
        if ch in last and last[ch] >= left:
            left = last[ch] + 1       # jump the window past the duplicate
        last[ch] = right
        best = max(best, right - left + 1)
    return best

length_of_longest_substring("abcabcbb")   # 3
```
Time O(n).
</details>

**D2. Are two strings isomorphic?** `"egg"` and `"add"` yes. `"foo"` and `"bar"` no.

<details><summary>Solution</summary>

```python
def is_isomorphic(s, t):
    if len(s) != len(t):
        return False
    m1, m2 = {}, {}
    for a, b in zip(s, t):
        if m1.get(a, b) != b or m2.get(b, a) != a:
            return False
        m1[a] = b
        m2[b] = a
    return True
```
Both mappings must be one-to-one, so check in both directions.
</details>

**D3. Count subarrays whose sum equals k** (values can be negative).

<details><summary>Solution</summary>

```python
from collections import defaultdict

def subarray_sum_equals_k(nums, k):
    count = 0
    prefix = 0
    seen = defaultdict(int)
    seen[0] = 1                     # empty prefix
    for x in nums:
        prefix += x
        count += seen[prefix - k]   # earlier prefixes that make sum k
        seen[prefix] += 1
    return count

subarray_sum_equals_k([1, 1, 1], 2)   # 2
```
Time O(n). A sliding window would fail here because of negatives.
</details>

**D4. Implement an LRU cache with O(1) get and put.**

<details><summary>Solution</summary>

```python
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity):
        self.cap = capacity
        self.od = OrderedDict()

    def get(self, key):
        if key not in self.od:
            return -1
        self.od.move_to_end(key)          # mark as most recently used
        return self.od[key]

    def put(self, key, value):
        if key in self.od:
            self.od.move_to_end(key)
        self.od[key] = value
        if len(self.od) > self.cap:
            self.od.popitem(last=False)   # evict least recently used
```
Q: How would you build it without OrderedDict? A: A dict plus a doubly linked list. The dict gives O(1) lookup and the list gives O(1) reordering.
</details>

**D5. Top-k words by frequency, ties broken alphabetically.**

<details><summary>Solution</summary>

```python
from collections import Counter

def top_k_words(words, k):
    counts = Counter(words)
    return sorted(counts, key=lambda w: (-counts[w], w))[:k]

top_k_words(["i","love","leetcode","i","love","coding"], 2)   # ['i', 'love']
```
</details>

---

## 4. Sets

### Core concepts
- Hash set: unique elements, **O(1)** average membership, add, and remove.
- Unordered, no indexing.
- Set algebra: `|` union, `&` intersection, `-` difference, `^` symmetric difference. Also `issubset`, `issuperset`, `isdisjoint`.
- `frozenset` is an immutable, hashable set, so it can be a dict key.
- Elements must be hashable.

### Q&A

**Q1. When do you use a set?**
Deduplication, fast membership tests, and set algebra. Typical interview use: "have I seen this value before?"

**Q2. Why can't a list be a set element?**
Lists are mutable and unhashable. Use a tuple or `frozenset`.

**Q3. Set vs dict?**
Both are hash tables. A set stores keys only. A dict stores key-value pairs.

**Q4. What does `set(list)` cost?**
O(n) to build.

**Q5. Are sets ordered?**
Not guaranteed. Don't rely on iteration order for logic.

**Q6. How do you remove an element safely?**
`discard(x)` does nothing if missing. `remove(x)` raises `KeyError`. `pop()` removes an arbitrary element.

**Q7. How do you check if two lists share any element?**
`not set(a).isdisjoint(b)`, or `bool(set(a) & set(b))`.

### Exercises

**S1. Contains duplicate:** return True if any value appears at least twice.

<details><summary>Solution</summary>

```python
def contains_duplicate(nums):
    return len(set(nums)) != len(nums)
```
</details>

**S2. Intersection of two arrays, unique values.**

<details><summary>Solution</summary>

```python
def intersection(a, b):
    return list(set(a) & set(b))     # order is not guaranteed
```
Follow-up: if the arrays are sorted and you need O(1) extra space, use two pointers.
</details>

**S3. Happy number:** repeatedly replace n with the sum of squares of its digits. Return True if it reaches 1, False if it cycles.

<details><summary>Solution</summary>

```python
def is_happy(n):
    seen = set()
    while n != 1 and n not in seen:
        seen.add(n)
        n = sum(int(d) ** 2 for d in str(n))
    return n == 1

is_happy(19)   # True
```
Q: Can you do it without extra memory? A: Floyd's cycle detection with slow and fast pointers.
</details>

---

## 5. Strings

### Core concepts
- Strings are **immutable**. Each "change" creates a new string.
- Build large strings with `"".join(parts)`, not `+=` in a loop, which is O(n²) in the worst case.
- Unicode: `len` counts code points. Byte length depends on encoding.
- Useful: `split`, `join`, `strip`, `replace`, `find`, `startswith`, `isalnum`, `ord`, `chr`, f-strings.

### Q&A

**Q1. Why is `s += x` in a loop slow?**
Strings are immutable, so each `+=` may copy the whole string. CPython has an optimization for some cases, but don't rely on it. Use a list and `join`.

**Q2. `split()` vs `split(' ')`?**
`split()` with no argument splits on any whitespace run and drops empty strings. `split(' ')` keeps empty strings for consecutive spaces.

**Q3. How do you check if a string is a palindrome, ignoring non-alphanumeric characters?**
Filter to alphanumeric lowercase, then compare with its reverse, or use two pointers.

**Q4. How do you check if two strings are anagrams?**
Sort both and compare (O(n log n)), or compare `Counter`s (O(n)).

**Q5. What is `ord` and `chr` used for?**
Convert between a character and its code point. Useful for `ord(c) - ord('a')` as an index into a 26-slot count array.

**Q6. `str.find` vs `str.index`?**
`find` returns -1 if missing. `index` raises `ValueError`.

**Q7. What is string interning?**
CPython caches some strings (short identifiers and literals). Don't use `is` to compare strings. Use `==`.

**Q8. How do you handle encoding in I/O?**
Specify `encoding="utf-8"` when opening text files. Bytes and str are separate types.

### Exercises

**ST1. Reverse the words in a sentence, collapsing extra spaces.** `"  the sky  is blue "` → `"blue is sky the"`.

<details><summary>Solution</summary>

```python
def reverse_words(s):
    return " ".join(reversed(s.split()))
```
</details>

**ST2. Longest palindromic substring (expand around each center).**

<details><summary>Solution</summary>

```python
def longest_palindrome(s):
    if not s:
        return ""
    best = s[0]

    def expand(l, r):
        while l >= 0 and r < len(s) and s[l] == s[r]:
            l -= 1
            r += 1
        return s[l + 1:r]

    for i in range(len(s)):
        for cand in (expand(i, i), expand(i, i + 1)):   # odd and even centers
            if len(cand) > len(best):
                best = cand
    return best

longest_palindrome("babad")   # "bab" (or "aba")
```
Time O(n²), space O(1).
</details>

**ST3. String compression:** `"aaabbc"` → `"a3b2c1"`. Return the original if the result is not shorter.

<details><summary>Solution</summary>

```python
def compress(s):
    out = []
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append(f"{s[i]}{j - i}")
        i = j
    res = "".join(out)
    return res if len(res) < len(s) else s
```
</details>

**ST4. First non-repeating character index, or -1.**

<details><summary>Solution</summary>

```python
from collections import Counter

def first_unique(s):
    c = Counter(s)
    for i, ch in enumerate(s):
        if c[ch] == 1:
            return i
    return -1
```
</details>

---

## 6. collections module

### Key classes

| Class | Purpose | Key methods |
|---|---|---|
| `Counter` | multiset counting | `most_common(k)`, `+`, `-`, `elements()` |
| `defaultdict(factory)` | auto-default missing keys | — |
| `deque` | fast double-ended queue | `append`, `appendleft`, `pop`, `popleft`, `rotate` |
| `namedtuple` | tuple with named fields | `_replace`, `_asdict` |
| `OrderedDict` | dict with `move_to_end` | `move_to_end`, `popitem(last=False)` |
| `ChainMap` | view over multiple dicts | — |

### Q&A

**Q1. Why is `deque` faster than a list for queues?**
`popleft` on a list is O(n) because items shift. `deque` is a doubly linked list of blocks, so both ends are O(1).

**Q2. What is `Counter` arithmetic?**
`c1 + c2` adds counts. `c1 - c2` subtracts and drops non-positive counts. `c1 & c2` takes the min and `c1 | c2` takes the max.

**Q3. Can `Counter` hold negative counts?**
Yes if you assign them directly. `-` and `subtract` can produce negatives too. `+` and `-` keep only positive results.

**Q4. Why use `defaultdict(int)` instead of `Counter`?**
`Counter` has `most_common`, and it doesn't raise on missing keys. Both work for counting. `defaultdict` is more general, for example `defaultdict(list)`.

**Q5. How do you do a sliding window with a deque?**
Append indices on one end, drop expired indices from the other end, and keep the deque monotonic if you need a window max or min.

**Q6. What is `OrderedDict` still used for, given dicts are ordered?**
`move_to_end` and `popitem(last=False)`. These make LRU caches easy.

**Q7. What is `deque(maxlen=k)`?**
A fixed-size window. Appending beyond `maxlen` silently drops from the other side. Good for "last k values."

### Exercises

**C1. Rolling average of the last k values from a stream.**

<details><summary>Solution</summary>

```python
from collections import deque

class MovingAverage:
    def __init__(self, size):
        self.win = deque(maxlen=size)
        self.total = 0.0

    def next(self, val):
        if len(self.win) == self.win.maxlen:
            self.total -= self.win[0]     # about to be dropped
        self.win.append(val)
        self.total += val
        return self.total / len(self.win)

m = MovingAverage(3)
[m.next(x) for x in [1, 10, 3, 5]]   # [1.0, 5.5, 4.67, 6.0]
```
</details>

**C2. Rotate a deque right by k and print it.**

<details><summary>Solution</summary>

```python
from collections import deque
d = deque([1, 2, 3, 4, 5])
d.rotate(2)     # right rotation by 2
print(d)        # deque([4, 5, 1, 2, 3])
```
</details>

**C3. Most common character in a string, and how many times.**

<details><summary>Solution</summary>

```python
from collections import Counter
Counter("mississippi").most_common(1)   # [('i', 4)]
```
</details>

---

## 7. Heaps (heapq)

### Core concepts
- `heapq` implements a **min-heap** in a plain list. The smallest item is at index 0.
- Push and pop: **O(log n)**. Peek the min: **O(1)**. Build from a list with `heapify`: **O(n)**.
- No built-in max-heap. Negate numbers, or wrap them in a class with reversed `__lt__`.
- For heap entries with ties, use tuples: `(priority, counter, item)`. The counter avoids comparing items that may not support `<`.

### Q&A

**Q1. How do you get a max-heap in Python?**
Push `-x` and negate on pop. Or use `heapq.nlargest` for a one-off top-k.

**Q2. Complexity of top-k?**
Maintaining a heap of size k over n items is O(n log k). Sorting is O(n log n). Use the heap when k is small.

**Q3. What does `heapify` do?**
Converts a list into a heap in place in O(n), faster than n pushes.

**Q4. Can you update a priority in a heap?**
`heapq` has no decrease-key. Common approach: push the new entry and mark the old one as stale (lazy deletion).

**Q5. Why does Dijkstra use a heap?**
It always expands the node with the smallest tentative distance. The heap gives that in O(log V) per operation.

**Q6. What is a "two heaps" median stream?**
A max-heap holds the lower half and a min-heap holds the upper half. The median is at the tops. This gives O(log n) insert and O(1) median.

**Q7. Heap vs sorted list?**
A heap is best for repeated min or max extraction. A sorted list is better when you need arbitrary search or range queries.

### Exercises

**H1. Kth largest element in an unsorted array.**

<details><summary>Solution</summary>

```python
import heapq

def kth_largest(nums, k):
    heap = []
    for x in nums:
        heapq.heappush(heap, x)
        if len(heap) > k:
            heapq.heappop(heap)     # keep only the k largest
    return heap[0]                  # smallest of the k largest

kth_largest([3, 2, 1, 5, 6, 4], 2)   # 5
```
Time O(n log k). Quickselect gives average O(n).
</details>

**H2. Median from a data stream.**

<details><summary>Solution</summary>

```python
import heapq

class MedianFinder:
    def __init__(self):
        self.lo = []    # max-heap via negation
        self.hi = []    # min-heap

    def add(self, x):
        heapq.heappush(self.lo, -x)
        heapq.heappush(self.hi, -heapq.heappop(self.lo))   # balance
        if len(self.hi) > len(self.lo):
            heapq.heappush(self.lo, -heapq.heappop(self.hi))

    def median(self):
        if len(self.lo) > len(self.hi):
            return float(-self.lo[0])
        return (-self.lo[0] + self.hi[0]) / 2

m = MedianFinder()
for x in [5, 15, 1, 3]:
    m.add(x)
m.median()   # 4.0
```
</details>

**H3. Dijkstra's shortest path on a weighted graph.**

<details><summary>Solution</summary>

```python
import heapq

def dijkstra(graph, src):
    # graph: {u: [(v, w), ...]}
    dist = {src: 0}
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue                 # stale entry (lazy deletion)
        for v, w in graph.get(u, []):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist

g = {"A": [("B", 1), ("C", 4)], "B": [("C", 2), ("D", 5)], "C": [("D", 1)], "D": []}
dijkstra(g, "A")   # {'A': 0, 'B': 1, 'C': 3, 'D': 4}
```
Q: Why does it fail with negative edges? A: Once a node is popped, Dijkstra assumes its distance is final. A later negative edge can break that. Use Bellman-Ford.
</details>

**H4. Merge k sorted lists.** (See Part 1 of the earlier guide for full code; the same heap pattern applies.)

---

## 8. Binary Search (bisect)

### Core concepts
- The list must already be sorted.
- `bisect_left(a, x)`: first index where `x` could be inserted (before equal items).
- `bisect_right(a, x)`: insertion index after equal items.
- `insort(a, x)`: insert while keeping order, O(n) due to shifting.
- Python 3.10+ accepts a `key=` argument.

### Q&A

**Q1. What does `bisect_left` return for a value that is present?**
The index of its first occurrence.

**Q2. How do you count elements in a range `[lo, hi]` in a sorted list?**
`bisect_right(a, hi) - bisect_left(a, lo)`.

**Q3. How do you write binary search from scratch?**
Maintain `lo` and `hi`, compute `mid`, compare, and shrink the range. Mention integer overflow is not an issue in Python.

**Q4. Binary search on the answer: what is it?**
When the answer is monotonic in some parameter, search over the parameter space. Example: minimum capacity to ship in D days.

**Q5. Why does `insort` not give O(log n) insertion?**
Finding the spot is O(log n), but inserting into a Python list shifts elements, which is O(n).

### Exercises

**B1. Search in a rotated sorted array** (no duplicates) in O(log n).

<details><summary>Solution</summary>

```python
def search_rotated(nums, target):
    lo, hi = 0, len(nums) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] == target:
            return mid
        if nums[lo] <= nums[mid]:               # left half is sorted
            if nums[lo] <= target < nums[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:                                   # right half is sorted
            if nums[mid] < target <= nums[hi]:
                lo = mid + 1
            else:
                hi = mid - 1
    return -1

search_rotated([4,5,6,7,0,1,2], 0)   # 4
```
</details>

**B2. Minimum capacity to ship all packages within D days** (packages must ship in order).

<details><summary>Solution</summary>

```python
def min_capacity(weights, days):
    def can_ship(cap):
        d, load = 1, 0
        for w in weights:
            if load + w > cap:
                d += 1
                load = 0
            load += w
        return d <= days

    lo, hi = max(weights), sum(weights)
    while lo < hi:
        mid = (lo + hi) // 2
        if can_ship(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo

min_capacity([1,2,3,4,5,6,7,8,9,10], 5)   # 15
```
</details>

**B3. Count how many values in a sorted list are within `[lo, hi]`.**

<details><summary>Solution</summary>

```python
import bisect

def count_in_range(a, lo, hi):
    return bisect.bisect_right(a, hi) - bisect.bisect_left(a, lo)

count_in_range([1, 2, 4, 4, 7, 9], 4, 7)   # 3
```
</details>

---

## 9. Stacks and Queues

### Core concepts
- **Stack (LIFO)**: use a list, with `append` and `pop`. Both O(1).
- **Queue (FIFO)**: use `deque`, with `append` and `popleft`. Both O(1).
- **Monotonic stack**: keep elements in increasing or decreasing order to answer "next greater" style questions in O(n).

### Q&A

**Q1. Why not use a list as a queue?**
`pop(0)` is O(n). Use `deque`.

**Q2. What is a monotonic stack and when do you use it?**
A stack that keeps items sorted. Use it for next greater element, daily temperatures, histogram area, and similar problems.

**Q3. How do you implement a queue with two stacks?**
Push onto an input stack. For pops, move everything to an output stack when it is empty, then pop from it. Amortized O(1).

**Q4. How do you implement a min-stack?**
Keep a parallel stack of current minimums.

**Q5. How do you check balanced brackets?**
Push openers, pop on closers, and check they match.

**Q6. What is the difference between a stack and a call stack?**
The call stack is the runtime's record of active function calls. Recursion uses it, which is why deep recursion causes `RecursionError`.

### Exercises

**SQ1. Daily temperatures:** for each day, the number of days until a warmer day (0 if none).

<details><summary>Solution</summary>

```python
def daily_temperatures(temps):
    ans = [0] * len(temps)
    stack = []                       # indices with decreasing temperatures
    for i, t in enumerate(temps):
        while stack and temps[stack[-1]] < t:
            j = stack.pop()
            ans[j] = i - j
        stack.append(i)
    return ans

daily_temperatures([73,74,75,71,69,72,76,73])   # [1,1,4,2,1,1,0,0]
```
</details>

**SQ2. Min stack with O(1) getMin.**

<details><summary>Solution</summary>

```python
class MinStack:
    def __init__(self):
        self.s = []
        self.mins = []

    def push(self, x):
        self.s.append(x)
        self.mins.append(min(x, self.mins[-1]) if self.mins else x)

    def pop(self):
        self.mins.pop()
        return self.s.pop()

    def get_min(self):
        return self.mins[-1]
```
</details>

**SQ3. Evaluate a Reverse Polish expression.** `["2","1","+","3","*"]` → 9.

<details><summary>Solution</summary>

```python
def eval_rpn(tokens):
    st = []
    ops = {"+": lambda a, b: a + b, "-": lambda a, b: a - b,
           "*": lambda a, b: a * b, "/": lambda a, b: int(a / b)}  # truncate toward zero
    for t in tokens:
        if t in ops:
            b, a = st.pop(), st.pop()
            st.append(ops[t](a, b))
        else:
            st.append(int(t))
    return st[0]
```
</details>

---

## 10. Linked Lists

### Core concepts
- Each node holds a value and a pointer to the next node.
- Insert or delete at a known node: O(1). Access by index: O(n).
- Use a **dummy head** node to simplify edge cases.
- Two-pointer techniques: fast/slow for middle or cycle detection.

### Q&A

**Q1. Linked list vs Python list?**
Python lists are arrays, with O(1) indexing and cache-friendly memory. Linked lists have O(1) insertion at a known node but O(n) indexing.

**Q2. How do you detect a cycle?**
Floyd's algorithm: slow moves 1 step, fast moves 2. If they meet, there is a cycle.

**Q3. How do you find where the cycle starts?**
After they meet, reset one pointer to the head and move both one step at a time. They meet at the start of the cycle.

**Q4. Why use a dummy head?**
It handles removing or inserting the first node without special cases.

**Q5. How do you find the middle node?**
Fast/slow pointers. When fast reaches the end, slow is at the middle.

**Q6. How do you remove the n-th node from the end in one pass?**
Advance a fast pointer n steps ahead, then move both until fast reaches the end. Slow is before the target.

### Exercises

**LL1. Detect a cycle and return its start node.**

<details><summary>Solution</summary>

```python
class ListNode:
    def __init__(self, val=0, nxt=None):
        self.val, self.next = val, nxt

def detect_cycle_start(head):
    slow = fast = head
    while fast and fast.next:
        slow, fast = slow.next, fast.next.next
        if slow is fast:
            ptr = head
            while ptr is not slow:
                ptr, slow = ptr.next, slow.next
            return ptr
    return None
```
</details>

**LL2. Merge two sorted linked lists.**

<details><summary>Solution</summary>

```python
def merge_two(l1, l2):
    dummy = tail = ListNode()
    while l1 and l2:
        if l1.val <= l2.val:
            tail.next, l1 = l1, l1.next
        else:
            tail.next, l2 = l2, l2.next
        tail = tail.next
    tail.next = l1 or l2
    return dummy.next
```
</details>

**LL3. Remove the n-th node from the end.**

<details><summary>Solution</summary>

```python
def remove_nth_from_end(head, n):
    dummy = ListNode(0, head)
    fast = slow = dummy
    for _ in range(n + 1):
        fast = fast.next
    while fast:
        fast, slow = fast.next, slow.next
    slow.next = slow.next.next
    return dummy.next
```
</details>

---

## 11. Trees and BSTs

### Core concepts
- A **binary tree** node has up to two children. A **BST** has left < node < right for every node.
- Traversals: **inorder** (left, node, right) yields sorted order for a BST. **preorder** (node, left, right) copies or serializes a tree. **postorder** (left, right, node) computes things bottom-up. **level order** uses BFS with a queue.
- Balanced BST operations are O(log n). Skewed trees degrade to O(n).
- Most tree problems are solved recursively: solve for left and right, combine.

### Q&A

**Q1. What is the height of a tree vs its depth?**
Height is the longest path from a node down to a leaf. Depth is the distance from the root to a node.

**Q2. When is inorder traversal useful?**
It gives sorted output for a BST, which makes "k-th smallest" and "validate BST" easy.

**Q3. How do you validate a BST?**
Pass down allowed bounds. Each node must lie strictly between `lo` and `hi`. Checking only parent-child relationships is a common mistake.

**Q4. Recursive vs iterative traversal?**
Recursion is cleaner, but deep trees can hit Python's recursion limit (about 1000 by default). Iterative versions use an explicit stack.

**Q5. What is the lowest common ancestor (LCA)?**
For a BST, walk down from the root: if both values are smaller, go left; if both larger, go right; otherwise the current node is the LCA.

**Q6. What is a balanced tree?**
A tree where the height of the two subtrees of any node differs by at most a fixed amount (AVL: 1). Keeps operations O(log n).

**Q7. How do you serialize a tree?**
Preorder with markers for None. Deserialize by reading tokens in the same order.

### Exercises

```python
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val, self.left, self.right = val, left, right
```

**TR1. Maximum depth of a binary tree.**

<details><summary>Solution</summary>

```python
def max_depth(root):
    if root is None:
        return 0
    return 1 + max(max_depth(root.left), max_depth(root.right))
```
</details>

**TR2. Level-order traversal, returning a list per level.**

<details><summary>Solution</summary>

```python
from collections import deque

def level_order(root):
    if not root:
        return []
    out, q = [], deque([root])
    while q:
        level = []
        for _ in range(len(q)):          # process exactly one level
            node = q.popleft()
            level.append(node.val)
            if node.left:
                q.append(node.left)
            if node.right:
                q.append(node.right)
        out.append(level)
    return out
```
</details>

**TR3. Validate a BST.**

<details><summary>Solution</summary>

```python
def is_valid_bst(root, lo=float("-inf"), hi=float("inf")):
    if root is None:
        return True
    if not (lo < root.val < hi):
        return False
    return (is_valid_bst(root.left, lo, root.val) and
            is_valid_bst(root.right, root.val, hi))
```
</details>

**TR4. Diameter of a binary tree** (longest path in edges between any two nodes).

<details><summary>Solution</summary>

```python
def diameter(root):
    best = 0
    def height(node):
        nonlocal best
        if not node:
            return 0
        l, r = height(node.left), height(node.right)
        best = max(best, l + r)          # path through this node
        return 1 + max(l, r)
    height(root)
    return best
```
</details>

**TR5. Lowest common ancestor in a BST.**

<details><summary>Solution</summary>

```python
def lca_bst(root, p, q):
    node = root
    while node:
        if p < node.val and q < node.val:
            node = node.left
        elif p > node.val and q > node.val:
            node = node.right
        else:
            return node
```
</details>

**TR6. Invert a binary tree.**

<details><summary>Solution</summary>

```python
def invert(root):
    if root:
        root.left, root.right = invert(root.right), invert(root.left)
    return root
```
</details>

---

## 12. Graphs

### Core concepts
- **Representations**: adjacency list `dict[node, list[neighbors]]` (most common, O(V+E) space). Adjacency matrix (O(V²) space, fast edge lookup).
- **BFS** (queue): shortest path in unweighted graphs, level exploration.
- **DFS** (stack or recursion): connectivity, cycle detection, topological ordering.
- **Topological sort**: possible only for DAGs. Kahn's algorithm uses in-degree counts.
- **Union-Find (Disjoint Set)**: near O(1) union and find with path compression and union by rank.

### Q&A

**Q1. Adjacency list vs matrix: when do you choose each?**
Use a list for sparse graphs, which is most real data. Use a matrix for dense graphs or when you need O(1) edge checks.

**Q2. BFS vs DFS: what is each good for?**
BFS finds shortest paths in unweighted graphs. DFS is simpler for connectivity, cycles, and backtracking.

**Q3. How do you detect a cycle in a directed graph?**
DFS with three colors (unvisited, visiting, done). Revisiting a "visiting" node means a cycle. Or use Kahn's algorithm: if not all nodes are output, there is a cycle.

**Q4. How do you detect a cycle in an undirected graph?**
DFS, tracking the parent. A visited neighbor that is not the parent indicates a cycle. Or union-find: an edge joining two nodes already in the same set is a cycle.

**Q5. What is topological sort used for?**
Task scheduling and dependency resolution, such as build order or course prerequisites.

**Q6. What is union-find's complexity?**
With path compression and union by rank, nearly O(α(n)), which is effectively constant.

**Q7. Dijkstra vs BFS vs Bellman-Ford?**
BFS: unweighted. Dijkstra: non-negative weights, O((V+E) log V) with a heap. Bellman-Ford: handles negative edges, O(VE), and detects negative cycles.

**Q8. Why does DFS on a large graph risk a stack overflow?**
Recursive DFS uses the call stack. Use an explicit stack for very deep graphs.

### Exercises

**G1. Number of connected components in an undirected graph given n nodes and edge list.**

<details><summary>Solution</summary>

```python
def count_components(n, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]   # path halving
            x = parent[x]
        return x

    comps = n
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            comps -= 1
    return comps

count_components(5, [[0,1],[1,2],[3,4]])   # 2
```
</details>

**G2. Course schedule: can all courses be finished given prerequisite pairs (a, b) meaning b must come before a?**

<details><summary>Solution</summary>

```python
from collections import deque, defaultdict

def can_finish(num_courses, prereqs):
    graph = defaultdict(list)
    indeg = [0] * num_courses
    for a, b in prereqs:
        graph[b].append(a)
        indeg[a] += 1
    q = deque(i for i in range(num_courses) if indeg[i] == 0)
    done = 0
    while q:
        u = q.popleft()
        done += 1
        for v in graph[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return done == num_courses

can_finish(2, [[1, 0]])        # True
can_finish(2, [[1,0],[0,1]])   # False (cycle)
```
</details>

**G3. Shortest path in a grid with walls** (0 = open, 1 = wall), 4-directional moves. Return steps or -1.

<details><summary>Solution</summary>

```python
from collections import deque

def shortest_grid_path(grid, start, goal):
    R, C = len(grid), len(grid[0])
    q = deque([(start[0], start[1], 0)])
    seen = {start}
    while q:
        r, c, d = q.popleft()
        if (r, c) == goal:
            return d
        for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] == 0 and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc, d + 1))
    return -1

shortest_grid_path([[0,0,1],[0,0,0],[1,0,0]], (0,0), (2,2))   # 4
```
</details>

**G4. Redundant connection:** given edges of a tree plus one extra edge, return the last edge that creates a cycle.

<details><summary>Solution</summary>

```python
def find_redundant(edges):
    n = len(edges)
    parent = list(range(n + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra == rb:
            return [a, b]
        parent[ra] = rb
    return []

find_redundant([[1,2],[1,3],[2,3]])   # [2, 3]
```
</details>

---

## 13. 2D Grids / Matrices

### Core concepts
- Index as `grid[r][c]`. Rows are the outer list.
- Four neighbors: `(1,0), (-1,0), (0,1), (0,-1)`. Eight neighbors add the diagonals.
- Bounds check before every access: `0 <= r < R and 0 <= c < C`.
- Rotation of an N×N matrix 90° clockwise: transpose, then reverse each row.

### Q&A

**Q1. How do you rotate a matrix 90 degrees in place?**
Transpose it, then reverse each row. Both steps are in place for square matrices.

**Q2. How do you avoid revisiting cells in a flood fill?**
Mark visited cells in a set, or overwrite them with a sentinel value.

**Q3. DFS vs BFS on a grid?**
Both are O(R·C). DFS is simpler for counting regions. BFS gives shortest distance.

**Q4. What about memory for a large grid?**
Use NumPy arrays for dense numeric grids. Use a set of coordinates for sparse ones.

### Exercises

**M1. Number of islands** (1 = land, 0 = water).

<details><summary>Solution</summary>

```python
def num_islands(grid):
    if not grid:
        return 0
    R, C = len(grid), len(grid[0])
    count = 0

    def sink(r, c):
        stack = [(r, c)]
        grid[r][c] = "0"                    # mark visited in place
        while stack:
            x, y = stack.pop()
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < R and 0 <= ny < C and grid[nx][ny] == "1":
                    grid[nx][ny] = "0"
                    stack.append((nx, ny))

    for r in range(R):
        for c in range(C):
            if grid[r][c] == "1":
                count += 1
                sink(r, c)
    return count

num_islands([["1","1","0"],["0","1","0"],["0","0","1"]])   # 2
```
Note: this mutates the input. Mention it, and copy first if needed.
</details>

**M2. Rotate an N×N matrix 90° clockwise in place.**

<details><summary>Solution</summary>

```python
def rotate_matrix(m):
    n = len(m)
    for i in range(n):
        for j in range(i + 1, n):          # transpose
            m[i][j], m[j][i] = m[j][i], m[i][j]
    for row in m:                           # reverse each row
        row.reverse()
    return m

rotate_matrix([[1,2,3],[4,5,6],[7,8,9]])   # [[7,4,1],[8,5,2],[9,6,3]]
```
</details>

**M3. Spiral order traversal.**

<details><summary>Solution</summary>

```python
def spiral_order(m):
    out = []
    while m:
        out += m.pop(0)                             # top row
        m = [list(r) for r in zip(*m)][::-1]        # rotate remaining counter-clockwise
    return out

spiral_order([[1,2,3],[4,5,6],[7,8,9]])   # [1,2,3,6,9,8,7,4,5]
```
</details>

**M4. Set matrix zeroes:** if an element is 0, set its whole row and column to 0. Use O(1) extra space beyond the matrix (or O(R+C) if you prefer clarity).

<details><summary>Solution</summary>

```python
def set_zeroes(m):
    R, C = len(m), len(m[0])
    rows, cols = set(), set()
    for r in range(R):
        for c in range(C):
            if m[r][c] == 0:
                rows.add(r)
                cols.add(c)
    for r in range(R):
        for c in range(C):
            if r in rows or c in cols:
                m[r][c] = 0
    return m
```
</details>

---

## 14. Iterators, Generators, itertools

### Core concepts
- An **iterable** has `__iter__`. An **iterator** also has `__next__`.
- A **generator function** uses `yield` and produces values lazily, one at a time. Constant memory.
- Generator expression: `(x*x for x in data)` (parentheses, not brackets).
- `yield from` delegates to a sub-generator.
- `itertools` gives efficient building blocks.

### Q&A

**Q1. Generator vs list: when do you choose each?**
Generators for large or infinite streams and single-pass processing. Lists when you need random access, multiple passes, or `len`.

**Q2. What does `StopIteration` do?**
Signals the end of iteration. `for` loops catch it automatically.

**Q3. What is `itertools.groupby` and what is its gotcha?**
It groups consecutive equal keys. Data must be sorted by the key first if you want global groups.

**Q4. What do `chain`, `islice`, `product`, `combinations`, `permutations`, `accumulate` do?**
`chain` joins iterables. `islice` takes a slice of an iterator, including infinite ones. `product` gives a Cartesian product. `combinations` and `permutations` give subsets and orderings. `accumulate` gives running totals.

**Q5. How do you make an object iterable?**
Implement `__iter__` (returning an iterator, often a generator) and optionally `__next__`.

**Q6. Can a generator be reused?**
No. It is exhausted after one pass.

### Exercises

**IT1. Chunk a sequence into lists of size n, lazily.**

<details><summary>Solution</summary>

```python
def chunks(it, n):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf

list(chunks(range(7), 3))   # [[0,1,2],[3,4,5],[6]]
```
</details>

**IT2. Infinite Fibonacci generator, first 10 values.**

<details><summary>Solution</summary>

```python
from itertools import islice

def fib():
    a, b = 0, 1
    while True:
        yield a
        a, b = b, a + b

list(islice(fib(), 10))   # [0,1,1,2,3,5,8,13,21,34]
```
</details>

**IT3. Group consecutive equal characters, e.g. `"aaabcc"` → `[("a",3),("b",1),("c",2)]`.**

<details><summary>Solution</summary>

```python
from itertools import groupby

[(k, len(list(g))) for k, g in groupby("aaabcc")]
# [('a', 3), ('b', 1), ('c', 2)]
```
</details>

---

## 15. Python OOP, Decorators, Context Managers

### Core concepts
- Class attributes are shared. Instance attributes belong to each object.
- Dunder methods: `__init__`, `__repr__`, `__eq__`, `__lt__`, `__len__`, `__getitem__`, `__iter__`, `__enter__`, `__exit__`.
- `@property` exposes a method as an attribute.
- `@dataclass` generates `__init__`, `__repr__`, and `__eq__`.
- Decorators wrap functions. Context managers handle setup and teardown with `with`.

### Q&A

**Q1. Class attribute vs instance attribute?**
A class attribute is shared by all instances. Setting `self.x` creates an instance attribute that shadows it. Mutable class attributes such as lists cause surprises.

**Q2. What is `__repr__` vs `__str__`?**
`__repr__` is the developer-facing form, ideally valid Python. `__str__` is the readable form for `print`. If only `__repr__` is defined, `str` falls back to it.

**Q3. What is a decorator?**
A function that takes a function and returns a new function. `@dec` is shorthand for `f = dec(f)`.

**Q4. How do you write a decorator that keeps the original function's metadata?**
Use `functools.wraps`.

**Q5. How do you write a context manager?**
Implement `__enter__` and `__exit__`, or use `@contextlib.contextmanager` with `yield`.

**Q6. What is a closure?**
An inner function that remembers variables from its enclosing scope. Use `nonlocal` to rebind them.

**Q7. How do you raise and handle custom exceptions?**
Subclass `Exception`. Use `try/except/else/finally`. Catch specific exceptions, not bare `except`.

**Q8. What is `*args` vs `**kwargs`?**
`*args` collects positional arguments into a tuple. `**kwargs` collects keyword arguments into a dict.

### Exercises

**OP1. Memoization decorator.**

<details><summary>Solution</summary>

```python
import functools

def memo(func):
    cache = {}
    @functools.wraps(func)
    def wrapper(*args):
        if args not in cache:
            cache[args] = func(*args)
        return cache[args]
    return wrapper

@memo
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)

fib(50)   # fast because each value is computed once
```
Built-in alternative: `functools.lru_cache`.
</details>

**OP2. Timing context manager.**

<details><summary>Solution</summary>

```python
import time
from contextlib import contextmanager

@contextmanager
def timer(label="block"):
    start = time.perf_counter()
    try:
        yield
    finally:
        print(f"{label}: {time.perf_counter() - start:.4f}s")

with timer("sum"):
    sum(range(10**6))
```
</details>

**OP3. A simple class with dunder methods.** Build a `Vector2` class that supports `+`, `==`, `len`-like `norm`, and a readable `repr`.

<details><summary>Solution</summary>

```python
import math

class Vector2:
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __add__(self, other):
        return Vector2(self.x + other.x, self.y + other.y)

    def __eq__(self, other):
        return isinstance(other, Vector2) and (self.x, self.y) == (other.x, other.y)

    def norm(self):
        return math.hypot(self.x, self.y)

    def __repr__(self):
        return f"Vector2({self.x}, {self.y})"

Vector2(1, 2) + Vector2(2, 2)   # Vector2(3, 4)
```
</details>

---

## 16. NumPy

### Core concepts
- `ndarray`: contiguous, homogeneous, typed. Vectorized operations run in C.
- **Broadcasting** rules: align shapes from the right. Each dimension must be equal or 1 (or missing). Size-1 dims stretch.
- **Views vs copies**: basic slicing gives a view that shares memory. Boolean and fancy indexing give copies. `.copy()` forces a copy.
- **Axis**: the axis you reduce over disappears from the shape. `axis=0` reduces rows.
- Memory layout: C-order (row-major) by default. Contiguous access along the last axis is fastest.

### Q&A

**Q1. Explain broadcasting with an example that works and one that fails.**
Works: shapes (3,4) and (4,). The vector stretches across rows. Fails: (3,4) and (3,). Last dims are 4 and 3, which differ and neither is 1. Fix with `b[:, None]`, giving shape (3,1).

**Q2. How can you tell if two arrays share memory?**
`np.shares_memory(a, b)` or `np.may_share_memory`. `a.base` shows the base object for views.

**Q3. Why is NumPy faster than Python loops?**
Typed, contiguous memory, no per-element Python object overhead, and C loops with SIMD vectorization.

**Q4. `dtype` pitfalls?**
Integer overflow wraps silently (`np.uint8` at 255 + 1 is 0). Integer division by zero gives inf or warnings. Mixed int and float upcasts. Check `arr.dtype`.

**Q5. `np.dot`, `np.matmul`, `@`, `*`?**
`*` is elementwise. `@` and `np.matmul` do matrix multiplication with broadcasting over batch dims. `np.dot` matches `@` for 2-D input.

**Q6. `np.where` vs boolean indexing?**
`np.where(cond, x, y)` returns an array with elementwise choices. `arr[cond]` returns the selected elements only. `np.select` handles multiple conditions.

**Q7. Why use `np.argpartition` instead of `np.sort` for top-k?**
It is O(n) on average, versus O(n log n) for a full sort. Only the k-th partition is guaranteed to be in place.

**Q8. `np.linalg.solve` vs `inv`?**
`solve` is faster and more numerically stable for solving `Ax = b`. Only use `inv` if you truly need the inverse.

**Q9. How do random number generators work now?**
Use `rng = np.random.default_rng(seed)`, then `rng.normal`, `rng.integers`, etc. It is the modern, reproducible API. Legacy `np.random.seed` still works but is discouraged.

**Q10. What does `keepdims=True` do?**
Keeps the reduced axis as size 1, so results broadcast back against the original array. Common in normalization and softmax.

**Q11. What is `einsum` good for?**
Expressing tensor contractions concisely, for example `np.einsum("ij,jk->ik", A, B)` for matmul, `"ii->"` for trace, `"bij,bjk->bik"` for batched matmul.

**Q12. Why might a NumPy operation be slow even when vectorized?**
Creating large temporaries, non-contiguous memory access (transposes), or mixing dtypes. Use `out=` parameters, check memory layout, or use in-place operators like `+=`.

### Exercises

**N1. Batched matrix multiply check.** Given `A` of shape (B, n, m) and `W` of shape (m, k), compute `(B, n, k)` without loops.

<details><summary>Solution</summary>

```python
import numpy as np
A = np.random.default_rng(0).normal(size=(4, 3, 5))
W = np.random.default_rng(1).normal(size=(5, 2))
out = A @ W                     # broadcasts W over the batch
out.shape                       # (4, 3, 2)
```
</details>

**N2. Normalize images:** input `X` of shape (N, H, W, C) uint8. Return float32 scaled to [0,1] and then standardized per channel using channel means and stds.

<details><summary>Solution</summary>

```python
def normalize_images(X):
    X = X.astype(np.float32) / 255.0
    mean = X.mean(axis=(0, 1, 2), keepdims=True)   # shape (1,1,1,C)
    std = X.std(axis=(0, 1, 2), keepdims=True)
    return (X - mean) / (std + 1e-8)

X = np.random.default_rng(0).integers(0, 256, size=(10, 32, 32, 3), dtype=np.uint8)
normalize_images(X).shape   # (10, 32, 32, 3)
```
</details>

**N3. Bootstrap confidence interval for the mean** using vectorized resampling.

<details><summary>Solution</summary>

```python
def bootstrap_ci(x, n_boot=5000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))   # all resamples at once
    means = x[idx].mean(axis=1)
    return np.quantile(means, [alpha / 2, 1 - alpha / 2])

x = np.random.default_rng(1).normal(10, 2, size=200)
bootstrap_ci(x)   # roughly [9.7, 10.4]
```
</details>

**N4. Rank each value in an array (0 = smallest), with ties broken by first occurrence.**

<details><summary>Solution</summary>

```python
def rank_array(x):
    order = np.argsort(x, kind="stable")   # stable keeps first-occurrence ties
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(x))
    return ranks

rank_array(np.array([30, 10, 20, 10]))   # [3, 0, 2, 1]
```
</details>

**N5. Unique rows of a 2D array** and their counts.

<details><summary>Solution</summary>

```python
A = np.array([[1,2],[3,4],[1,2],[5,6]])
rows, counts = np.unique(A, axis=0, return_counts=True)
# rows: [[1,2],[3,4],[5,6]], counts: [2,1,1]
```
</details>

**N6. Pairwise squared distance trick.** Verify that `||a−b||² = ||a||² + ||b||² − 2a·b` gives the same result as the brute-force version.

<details><summary>Solution</summary>

```python
rng = np.random.default_rng(0)
A, B = rng.normal(size=(5, 3)), rng.normal(size=(4, 3))
brute = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
fast = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
assert np.allclose(brute, fast)
```
</details>

---

## 17. pandas

### Core concepts
- **Series**: 1-D labeled array. **DataFrame**: table of aligned Series.
- **Index alignment**: arithmetic between Series aligns on labels, not positions. Missing labels produce NaN.
- `loc` = labels, `iloc` = integer positions. Boolean masks work with `loc`.
- **Vectorized** operations are much faster than `apply` or `iterrows`.
- Missing values: `NaN` for floats, `None` or `NaT` for objects and datetimes. Nullable dtypes: `Int64`, `string`, `boolean`.
- Method chaining with `.pipe` and `.assign` keeps code clean.

### Q&A

**Q1. `loc` vs `iloc`? What about `at` and `iat`?**
`loc` uses labels and includes the end of a slice. `iloc` uses integer positions and excludes the end. `at` and `iat` are fast single-value accessors.

**Q2. Why do I get NaN when adding two Series?**
Index alignment: labels present in one but not the other produce NaN. Use `add(other, fill_value=0)` or reindex first.

**Q3. `apply` vs vectorized vs `map` vs `transform`?**
Vectorized (`df["a"] * 2`) is fastest. `map` applies a function or dict to a Series. `apply` runs a Python function per row or column and is slow. `transform` returns a result aligned to the original index, which is ideal for group operations.

**Q4. What is `SettingWithCopyWarning`?**
Pandas cannot tell whether a chained slice is a view or a copy, so the assignment may be lost. Fix with `df.loc[mask, col] = value`, or `.copy()` the slice first.

**Q5. `merge` vs `join` vs `concat`?**
`merge` joins on columns (SQL-style). `join` joins on the index by default. `concat` stacks objects along an axis.

**Q6. How do you find duplicate keys that would cause row explosion in a merge?**
Check `df.duplicated(subset=key)` before merging. Validate with `pd.merge(..., validate="one_to_one")` or `"many_to_one"`.

**Q7. How do you reduce memory usage?**
Use `category` for low-cardinality strings, downcast numeric types with `pd.to_numeric(downcast=...)`, read only needed columns with `usecols`, and read large files in chunks.

**Q8. `melt` vs `pivot`?**
`melt` turns wide data into long. `pivot` (or `pivot_table`) turns long into wide. `pivot_table` also aggregates.

**Q9. How do you handle timezone-aware datetimes?**
Parse with `pd.to_datetime(..., utc=True)` or localize with `.dt.tz_localize`, then convert with `.dt.tz_convert`. Never compare naive and aware datetimes.

**Q10. What is the difference between `groupby().size()` and `groupby().count()`?**
`size` counts rows including NaN. `count` counts non-null values per column.

**Q11. How do you check for outliers?**
IQR rule: values outside `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`. Or z-score for roughly normal data. Decide whether to remove, cap, or keep them based on the domain.

**Q12. What does `inplace=True` actually do?**
It is not a guaranteed performance win. Many pandas maintainers recommend avoiding it and reassigning the result instead, for clarity and chaining.

### Exercises

Use this sample for the exercises:

```python
import pandas as pd
import numpy as np

df = pd.DataFrame({
    "emp": ["A","B","C","D","E","F"],
    "dept": ["HR","IT","IT","HR","Sales","IT"],
    "salary": [50, 80, 75, np.nan, 60, 90],
    "start": pd.to_datetime(["2020-01-05","2021-03-01","2019-07-15",
                             "2022-06-10","2020-11-20","2018-02-02"]),
})
```

**P1. Top 2 earners per department.**

<details><summary>Solution</summary>

```python
top2 = (df.sort_values("salary", ascending=False)
          .groupby("dept")
          .head(2))
```
</details>

**P2. Impute missing salary with the department median.**

<details><summary>Solution</summary>

```python
df["salary"] = df["salary"].fillna(
    df.groupby("dept")["salary"].transform("median"))
```
</details>

**P3. Per-department z-score.**

<details><summary>Solution</summary>

```python
df["z"] = df.groupby("dept")["salary"].transform(
    lambda s: (s - s.mean()) / s.std())
```
</details>

**P4. Anti-join: customers with no orders.**

<details><summary>Solution</summary>

```python
customers = pd.DataFrame({"cid": [1, 2, 3]})
orders = pd.DataFrame({"cid": [1, 1, 3], "amt": [10, 20, 5]})
m = customers.merge(orders, on="cid", how="left", indicator=True)
m.loc[m["_merge"] == "left_only", "cid"]     # [2]
```
</details>

**P5. Pivot table of totals by region and month, with zeros for missing combinations.**

<details><summary>Solution</summary>

```python
sales = pd.DataFrame({
    "region": ["N","N","S","S","N"],
    "month":  ["Jan","Feb","Jan","Feb","Jan"],
    "sales":  [100, 150, 80, 90, 20],
})
pd.pivot_table(sales, index="region", columns="month",
               values="sales", aggfunc="sum", fill_value=0)
```
</details>

**P6. Daily series to weekly sums, then a 3-week rolling mean.**

<details><summary>Solution</summary>

```python
idx = pd.date_range("2024-01-01", periods=28, freq="D")
ts = pd.Series(np.arange(28), index=idx, name="v")
weekly = ts.resample("W").sum()
weekly.rolling(3).mean()
```
</details>

**P7. Keep the latest record per employee.** Imagine `emp` appears multiple times with different `start` dates.

<details><summary>Solution</summary>

```python
latest = (df.sort_values("start")
            .drop_duplicates(subset=["emp"], keep="last"))
```
</details>

**P8. Tenure buckets as of 2024-01-01.**

<details><summary>Solution</summary>

```python
years = (pd.Timestamp("2024-01-01") - df["start"]).dt.days / 365.25
bucket = pd.cut(years, bins=[0, 2, 5, np.inf],
                labels=["<2y", "2-5y", "5y+"], right=False)
bucket.value_counts().sort_index()
```
</details>

**P9. Replace a slow `apply` with a vectorized version.** Given `df["amount"]` and a `df["region"]` column, compute a tax of 18% for region "IN" and 10% otherwise.

<details><summary>Solution</summary>

```python
# Sample data for this exercise
df = pd.DataFrame({"amount": [100.0, 250.0, 80.0],
                   "region": ["IN", "US", "IN"]})

# Slow
df["tax"] = df.apply(lambda r: r["amount"] * (0.18 if r["region"] == "IN" else 0.10), axis=1)

# Fast
df["tax"] = df["amount"] * np.where(df["region"] == "IN", 0.18, 0.10)
```
</details>

**P10. Find and report the dtype and memory before and after converting a string column to `category`.**

<details><summary>Solution</summary>

```python
big = pd.DataFrame({"dept": ["HR", "IT", "Sales"] * 100000})
before = big.memory_usage(deep=True).sum()
big["dept"] = big["dept"].astype("category")
after = big.memory_usage(deep=True).sum()
print(before, after)     # after is much smaller
```
</details>

---

## 18. Matplotlib

### Core concepts
- Use the object-oriented API: `fig, ax = plt.subplots()`.
- A **Figure** holds **Axes**. Each Axes draws the data.
- Save with `fig.savefig(path, dpi=150, bbox_inches="tight")`.
- In scripts there is no display, so `plt.show()` may do nothing. Save files instead.

### Q&A

**Q1. Figure vs Axes?**
The Figure is the whole canvas. Axes is a single plotting area. You can have many Axes in one Figure.

**Q2. Why prefer `ax.plot` over `plt.plot`?**
The OO style is explicit about which plot you modify. It avoids the hidden global state that breaks in multi-plot scripts.

**Q3. How do you make a learning curve plot?**
Plot training and validation metric per epoch on the same Axes, with labels and a legend. Look for the gap between them to detect overfitting.

**Q4. How do you show a confusion matrix?**
`ax.imshow` plus annotations, or `sklearn.metrics.ConfusionMatrixDisplay`.

**Q5. When should you use a log scale?**
When values span several orders of magnitude, such as loss over time or counts with heavy tails.

**Q6. How do you show distributions by class?**
Overlapping histograms with transparency, boxplots, or violin plots grouped by class.

**Q7. Why does a plot look empty in a script?**
You may have called `plt.show()` in a non-interactive backend, or forgot to call `savefig` before closing. Check the backend with `matplotlib.get_backend()`.

**Q8. How do you avoid overlapping labels?**
`fig.tight_layout()`, rotate tick labels, or `bbox_inches="tight"` when saving.

### Exercises

**MP1. Histogram with the mean marked.**

<details><summary>Solution</summary>

```python
import numpy as np
import matplotlib.pyplot as plt

data = np.random.default_rng(0).normal(5, 2, 5000)
fig, ax = plt.subplots()
ax.hist(data, bins=40, alpha=0.7, edgecolor="black")
ax.axvline(data.mean(), color="red", linestyle="--", label="mean")
ax.set_title(f"Sample mean = {data.mean():.2f}")
ax.legend()
fig.savefig("hist.png", dpi=150)
```
</details>

**MP2. Two-panel training curves.** Given lists `train_loss`, `val_loss`, plot them side by side with a shared x-axis and mark the epoch with the lowest validation loss.

<details><summary>Solution</summary>

```python
import numpy as np
import matplotlib.pyplot as plt

def plot_training(train_loss, val_loss):
    epochs = np.arange(1, len(train_loss) + 1)
    best = int(np.argmin(val_loss))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, train_loss, label="train")
    ax.plot(epochs, val_loss, label="val")
    ax.axvline(best + 1, color="gray", linestyle=":", label=f"best epoch {best + 1}")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig

tr = [1.0, 0.7, 0.5, 0.4, 0.35]
va = [1.1, 0.8, 0.6, 0.62, 0.7]
plot_training(tr, va).savefig("curves.png")
```
</details>

**MP3. Grouped bar chart** of two models' accuracy across three datasets.

<details><summary>Solution</summary>

```python
import numpy as np
import matplotlib.pyplot as plt

datasets = ["A", "B", "C"]
model1 = [0.91, 0.84, 0.77]
model2 = [0.89, 0.88, 0.80]
x = np.arange(len(datasets))
w = 0.35

fig, ax = plt.subplots()
ax.bar(x - w / 2, model1, w, label="model 1")
ax.bar(x + w / 2, model2, w, label="model 2")
ax.set_xticks(x, datasets)
ax.set_ylim(0.7, 1.0)
ax.set_ylabel("accuracy")
ax.legend()
fig.savefig("bars.png", dpi=150)
```
</details>

---

## Quick Revision Checklist

- [ ] Big-O for list, dict, set, deque, heap operations
- [ ] Two-pointer, sliding window, prefix-sum-with-dict patterns
- [ ] BFS, DFS, union-find, Dijkstra, topological sort from memory
- [ ] Tree traversals and BST validation
- [ ] NumPy broadcasting, views vs copies, axis, `keepdims`
- [ ] pandas `loc`/`iloc`, `groupby.transform`, `merge` with `indicator`
- [ ] Matplotlib OO API and a training curve plot
