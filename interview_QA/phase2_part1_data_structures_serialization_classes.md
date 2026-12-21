# Python Phase 2: OOP & PyTorch, Part 1 of 4
## Dictionaries, Sets, Collections, Serialization, Classes, Dataclasses

Scope was filtered against your resume (ML detection pipelines, feature engineering, JSON/MLflow-style artifacts, model serialization, Python services) and the prerequisites (Python 3.10+, numpy, pandas, scikit-learn, torch, joblib).

Parts:
- **Part 1 (this file):** Lectures 1–5
- **Part 2:** Lectures 6–9 (special methods, inheritance, descriptors, enums and exceptions)
- **Part 3:** Lectures 10–13 (PyTorch basics and intermediate)
- **Part 4:** Lectures 14–16 (PyTorch advanced, deployment with ONNX)

Each lecture has **Key concepts**, **Code examples**, **Exercises** (solutions in collapsible blocks), and **Interview Q&A**. Python 3.10+.

---

## Lecture 1. Hash Maps and Dictionaries

### Key concepts
- A `dict` is a **hash table**: the key is hashed to a slot index, giving average O(1) get, set, and delete.
- **Hashable** objects have a `__hash__` that never changes during their life and an `__eq__`. Equal objects must have equal hashes (the contract: `a == b` implies `hash(a) == hash(b)`).
- Immutable built-ins (`str`, `int`, `tuple` of hashables, `frozenset`) are hashable. `list`, `dict`, `set` are not.
- **Collisions** are resolved by probing. Python resizes the table when it gets about two-thirds full, keeping operations O(1) on average.
- **Insertion order** is preserved (guaranteed since 3.7).
- **Dict views:** `keys()`, `values()`, `items()` are live windows onto the dict, not copies. They support set operations for `keys()` and `items()`.
- **Custom classes as keys:** define `__eq__` and `__hash__` together. If you define `__eq__` without `__hash__`, Python sets `__hash__` to `None` and the class becomes unhashable.

### Code examples

```python
d = {"a": 1, "b": 2}
d.setdefault("c", 3)               # insert only if missing
print(d.get("z", 0))               # 0
print({**d, "a": 10})              # merge; later wins
print(d | {"b": 20})               # 3.9+ merge: {'a': 1, 'b': 20, 'c': 3}

keys = d.keys()
d["d"] = 4
print(list(keys))                  # live view: ['a', 'b', 'c', 'd']
print(d.keys() & {"a", "z"})       # {'a'}  set algebra on views

class Point:
    def __init__(self, x, y):
        self.x, self.y = x, y
    def __eq__(self, other):
        return isinstance(other, Point) and (self.x, self.y) == (other.x, other.y)
    def __hash__(self):
        return hash((self.x, self.y))

grid = {Point(0, 0): "origin"}
print(grid[Point(0, 0)])           # origin  (equal and same hash)

class NoHash:
    def __eq__(self, other):
        return True
try:
    hash(NoHash())
except TypeError as e:
    print("error:", e)             # unhashable type
```

### Exercises

**P2-L1-E1. Invert a dictionary, keeping all keys that share a value.**
Input `{"a": 1, "b": 2, "c": 1}` should give `{1: ["a", "c"], 2: ["b"]}`.

<details><summary>Solution</summary>

```python
def invert_multi(d):
    out = {}
    for k, v in d.items():
        out.setdefault(v, []).append(k)
    return out

print(invert_multi({"a": 1, "b": 2, "c": 1}))   # {1: ['a', 'c'], 2: ['b']}
```
</details>

**P2-L1-E2. Two-sum with a hash map, returning values, not indices.**

<details><summary>Solution</summary>

```python
def pair_with_sum(nums, target):
    seen = set()
    for x in nums:
        if target - x in seen:
            return (target - x, x)
        seen.add(x)
    return None

print(pair_with_sum([8, 3, 5, 2], 7))   # (5, 2)
```
</details>

**P2-L1-E3. Give a class a value-based key.** A `Host` with `ip` and `port` must work as a dictionary key, and two hosts with the same IP and port are the same key.

<details><summary>Solution</summary>

```python
class Host:
    __slots__ = ("ip", "port")
    def __init__(self, ip, port):
        self.ip, self.port = ip, port
    def __eq__(self, other):
        return isinstance(other, Host) and (self.ip, self.port) == (other.ip, other.port)
    def __hash__(self):
        return hash((self.ip, self.port))
    def __repr__(self):
        return f"Host({self.ip!r}, {self.port})"

seen = {Host("10.0.0.1", 22): "ssh"}
print(Host("10.0.0.1", 22) in seen)     # True
```
</details>

### Interview Q&A

**Q1. How does a dict look up a key in average O(1) time?**
The key's hash picks a starting slot, and a probe sequence finds the entry. Good hashes keep collisions rare.

**Q2. Why must a dict key be hashable?**
The hash must stay constant over the object's life so the entry can be found again. Mutable objects can change their hash.

**Q3. What breaks if `__eq__` and `__hash__` disagree?**
Equal objects in different buckets. `in` and lookups fail. Always derive the hash from the same fields `__eq__` compares.

**Q4. Are dict views copies?**
No. They reflect later changes to the dict.

**Q5. What is the complexity of a dict resize?**
Amortized O(1) per insert, because each resize is O(n) but happens after geometric growth.

---

## Lecture 2. Sets and Specialized Collections

### Key concepts
- **Set:** an unordered collection of unique hashable items. Operations: `|` union, `&` intersection, `-` difference, `^` symmetric difference, `<=` subset, `isdisjoint`.
- **frozenset:** immutable and hashable, so it can be a dict key or a set member.
- **`defaultdict(factory)`:** creates a default value for missing keys. Example: `defaultdict(list)`.
- **`OrderedDict`:** still useful for `move_to_end` and `popitem(last=False)`, for example in LRU caches.
- **`Counter`:** counts hashable items. `most_common`, arithmetic (`+`, `-`, `&`, `|`), `elements()`, `total()` (3.10+).
- **`UserDict`:** a base class for custom dict-like types. Subclass it when you need to customize `__setitem__` safely. Subclassing `dict` directly can bypass your overrides in some methods.

### Code examples

```python
from collections import defaultdict, OrderedDict, Counter, UserDict

a, b = {1, 2, 3}, {2, 3, 4}
print(a | b, a & b, a - b, a ^ b)     # union, inter, diff, symdiff
print({1, 2} <= a)                    # True (subset)

fs = frozenset([1, 2])
lookup = {fs: "pair"}
print(lookup[frozenset({2, 1})])      # pair

by_host = defaultdict(list)
for host, port in [("h1", 22), ("h1", 443), ("h2", 80)]:
    by_host[host].append(port)
print(dict(by_host))                  # {'h1': [22, 443], 'h2': [80]}

counts = Counter("mississippi")
print(counts.most_common(2))          # [('i', 4), ('s', 4)]
print(counts + Counter("ss"))         # adds counts
print(sum(counts.values()))           # 11

lru = OrderedDict([("a", 1), ("b", 2)])
lru.move_to_end("a")
print(list(lru))                      # ['b', 'a']

class LowerKeyDict(UserDict):
    def __setitem__(self, key, value):
        super().__setitem__(key.lower(), value)

d = LowerKeyDict()
d["HOST"] = "x"
print(d["host"])                      # x
```

### Exercises

**P2-L2-E1. Find all ports that appear on every host in a list of host sets.**

<details><summary>Solution</summary>

```python
def common_ports(port_sets):
    if not port_sets:
        return set()
    result = set(port_sets[0])
    for s in port_sets[1:]:
        result &= s
    return result

print(common_ports([{22, 80, 443}, {22, 443}, {443, 22, 8080}]))   # {22, 443}
```
</details>

**P2-L2-E2. Group alerts by (rule, host) and count them with `Counter`, then report the top 2 pairs.**

<details><summary>Solution</summary>

```python
from collections import Counter

alerts = [("beacon", "h1"), ("scan", "h2"), ("beacon", "h1"), ("exfil", "h3"), ("beacon", "h2")]
counts = Counter(alerts)
print(counts.most_common(2))   # [(('beacon', 'h1'), 2), ('scan', 'h2')]  (ties in insertion order)
```
</details>

**P2-L2-E3. Build a nested index with `defaultdict(lambda: defaultdict(int))`** that counts events per (host, event_type).

<details><summary>Solution</summary>

```python
from collections import defaultdict

index = defaultdict(lambda: defaultdict(int))
for host, kind in [("h1", "login"), ("h1", "login"), ("h1", "logout"), ("h2", "login")]:
    index[host][kind] += 1
print({h: dict(v) for h, v in index.items()})
# {'h1': {'login': 2, 'logout': 1}, 'h2': {'login': 1}}
```
</details>

### Interview Q&A

**Q1. When do you use `frozenset`?**
When you need a set as a dictionary key or as an element of another set, or when the set must not change.

**Q2. `defaultdict` vs `dict.setdefault`?**
`defaultdict` creates the default automatically on access, which is cleaner in loops. `setdefault` is a one-off method call.

**Q3. What does `Counter` subtraction do with negatives?**
`c1 - c2` keeps only positive results. Use `subtract()` to keep negatives.

**Q4. Why subclass `UserDict` instead of `dict`?**
`dict` methods like `update` and `setdefault` may not call your overridden `__setitem__`. `UserDict` routes all operations through it.

**Q5. How do you find the top-k most frequent items efficiently?**
`Counter.most_common(k)`, which uses a heap internally for small k.

---

## Lecture 3. Serialization and Deserialization

### Key concepts
- **Serialization:** turning objects into bytes or text. **Deserialization:** reversing it.
- **JSON** (`json` module): text, language-neutral, safe to load. Supports dict, list, str, int, float, bool, None. Does not natively support `datetime`, `numpy` arrays, `set`, or custom classes; use a `default=` function or a custom encoder.
- **Pickle** (`pickle` module): Python-only binary. Can serialize most Python objects, including classes by reference. **Never unpickle data from an untrusted source** because unpickling can run arbitrary code.
- **joblib:** efficient pickling for large NumPy arrays and scikit-learn models. Common for saving ML models.
- **Practical rules:** JSON for configs, APIs, and logs. Pickle or joblib for trusted internal model artifacts. ONNX or TorchScript for cross-language model deployment (Part 4).
- **Useful JSON options:** `indent`, `sort_keys`, `ensure_ascii=False` for non-ASCII text (for example, Indic languages), `default=`, and `object_hook` for decoding.

### Code examples

```python
import json, pickle, datetime
import numpy as np

record = {"host": "h1", "score": 0.93, "tags": ["dga"], "ok": True, "note": None}
text = json.dumps(record, sort_keys=True, indent=2)
print(json.loads(text)["score"])          # 0.93

# Non-ASCII text
print(json.dumps({"lang": "தமிழ்"}, ensure_ascii=False))

# Custom types with default=
def encode(obj):
    if isinstance(obj, datetime.datetime):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"not serializable: {type(obj).__name__}")

payload = {"seen": datetime.datetime(2026, 1, 2, 3, 4), "vec": np.array([1, 2]), "ids": {3, 1}}
s = json.dumps(payload, default=encode)
print(s)

# Decode with a hook that restores a custom type
class Alert:
    def __init__(self, rule, score):
        self.rule, self.score = rule, score

def decode_alert(d):
    if {"rule", "score"} <= d.keys():
        return Alert(d["rule"], d["score"])
    return d

alert = json.loads('{"rule": "beacon", "score": 0.8}', object_hook=decode_alert)
print(type(alert).__name__, alert.rule)   # Alert beacon

# Pickle round trip (trusted data only)
blob = pickle.dumps({"weights": [1, 2, 3]})
print(pickle.loads(blob))
```

### Exercises

**P2-L3-E1. Write a JSON Lines (NDJSON) writer and reader** for alert records, one JSON object per line, streaming.

<details><summary>Solution</summary>

```python
import json, io

def write_ndjson(fh, records):
    for r in records:
        fh.write(json.dumps(r) + "\n")

def read_ndjson(fh):
    for line in fh:
        line = line.strip()
        if line:
            yield json.loads(line)

buf = io.StringIO()
write_ndjson(buf, [{"rule": "scan", "score": 0.7}, {"rule": "dga", "score": 0.95}])
buf.seek(0)
print([r["rule"] for r in read_ndjson(buf)])   # ['scan', 'dga']
```
Why this matters: NDJSON streams large logs without loading everything into memory.
</details>

**P2-L3-E2. Save and load a model configuration that includes a NumPy array, safely.** Store the array as a list in JSON and rebuild it on load.

<details><summary>Solution</summary>

```python
import json
import numpy as np

config = {"name": "dga_v2", "thresholds": np.array([0.5, 0.8]), "features": ["entropy", "len"]}

def save(cfg, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o)

def load(path):
    with open(path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg["thresholds"] = np.array(cfg["thresholds"])
    return cfg

import tempfile, os
p = os.path.join(tempfile.gettempdir(), "cfg.json")
save(config, p)
print(load(p)["thresholds"].dtype)   # float64
```
</details>

**P2-L3-E3. Explain why this is dangerous and fix it.**

```python
import pickle
model_bytes = open("model_from_partner.pkl", "rb").read()
model = pickle.loads(model_bytes)
```

<details><summary>Solution</summary>

Unpickling untrusted data can execute arbitrary code. Only load pickles produced by your own trusted pipeline. For sharing models, prefer an explicit format (ONNX, safetensors for tensors, or JSON for configs), verify checksums, and load in an isolated environment.
</details>

### Interview Q&A

**Q1. Why is pickle unsafe?**
Loading a pickle can call arbitrary functions named in the byte stream. Never load untrusted pickles.

**Q2. JSON vs pickle for an ML service?**
JSON for configs and API payloads (portable, safe, human-readable). Pickle or joblib for trusted internal artifacts, and ONNX or TorchScript for cross-language deployment.

**Q3. How do you serialize a `datetime` or `numpy` array in JSON?**
Use `default=` to convert them, or a custom encoder class. Restore types on load with `object_hook` or explicit code.

**Q4. Why use `ensure_ascii=False`?**
To keep non-ASCII characters readable in the output instead of escaping them. Useful for multilingual text.

**Q5. What is NDJSON and why use it for logs?**
One JSON object per line. It streams, appends easily, and works with line-based tools.

**Q6. What does `json.dumps` do with float `nan`?**
It writes `NaN`, which is not strict JSON. Pass `allow_nan=False` to raise instead.

---

## Lecture 4. Classes Part I: Objects, Attributes, Callables, Runtime Attributes

### Key concepts
- Everything is an object. A **class** is a blueprint and an **instance** is one object created from it.
- **Instance attributes** live in `obj.__dict__`. **Class attributes** are shared by all instances.
- **Lookup order:** instance `__dict__`, then the class and its bases (method resolution order, MRO).
- **Runtime attributes:** `getattr`, `setattr`, `hasattr`, `delattr`, and `vars(obj)`. You can add attributes at any time.
- **Callables:** functions, classes, methods, and any object with `__call__`. `callable()` tests this.
- **`__slots__`** fixes the set of attributes and removes the per-instance `__dict__`, saving memory. Useful for millions of small records (for example, flow records).
- **Functional attributes:** functions have attributes too (`func.__name__`, `func.__doc__`, custom attributes you set).

### Code examples

```python
class Detector:
    kind = "ml"                          # class attribute
    def __init__(self, name, threshold=0.5):
        self.name = name                 # instance attribute
        self.threshold = threshold
    def __call__(self, score):           # makes instances callable
        return score >= self.threshold

d = Detector("dga")
print(d.kind, d.name, d.__dict__)        # ml dga {'name': 'dga', 'threshold': 0.5}
print(d(0.7), callable(d))               # True True

setattr(d, "version", 2)                 # runtime attribute
print(getattr(d, "version"), hasattr(d, "missing"))   # 2 False
print(vars(d))

d.kind = "rule"                          # shadows class attribute on this instance only
print(Detector.kind, d.kind)             # ml rule

class Slim:
    __slots__ = ("src", "dst")
    def __init__(self, src, dst):
        self.src, self.dst = src, dst

s = Slim("10.0.0.1", "10.0.0.2")
try:
    s.extra = 1
except AttributeError as e:
    print("blocked:", e)

def scorer(x):
    """Return x squared."""
    return x * x
scorer.calls = 0                         # function attribute
scorer.calls += 1
print(scorer.__name__, scorer.calls)     # scorer 1
```

### Exercises

**P2-L4-E1. Build a `Model` class** with `name`, a registry of call counts as a class-level dict, and `__call__` that increments the count and returns a prediction placeholder.

<details><summary>Solution</summary>

```python
class Model:
    registry = {}                       # shared across instances
    def __init__(self, name):
        self.name = name
        Model.registry.setdefault(name, 0)
    def __call__(self, x):
        Model.registry[self.name] += 1
        return f"{self.name}:{x}"

m = Model("dga")
m("a"); m("b")
print(Model.registry)     # {'dga': 2}
```
</details>

**P2-L4-E2. Explain the difference between a class attribute and an instance attribute when mutated.**

<details><summary>Solution</summary>

```python
class A:
    items = []                 # class attribute, mutable and shared
a1, a2 = A(), A()
a1.items.append(1)             # mutates the shared list
print(a2.items)                # [1]

class B:
    def __init__(self):
        self.items = []        # per instance
b1, b2 = B(), B()
b1.items.append(1)
print(b2.items)                # []
```
Interview point: mutable class attributes are a common source of shared-state bugs.
</details>

**P2-L4-E3. Show how `__slots__` changes memory.**

<details><summary>Solution</summary>

```python
import sys

class Plain:
    def __init__(self, a, b):
        self.a, self.b = a, b

class Slots:
    __slots__ = ("a", "b")
    def __init__(self, a, b):
        self.a, self.b = a, b

p, s = Plain(1, 2), Slots(1, 2)
print(hasattr(p, "__dict__"), hasattr(s, "__dict__"))   # True False
print(sys.getsizeof(p.__dict__) + sys.getsizeof(p) > sys.getsizeof(s))  # True
```
</details>

### Interview Q&A

**Q1. Class attribute vs instance attribute?**
Class attributes are shared by all instances. Assigning through an instance creates an instance attribute that shadows the class one.

**Q2. What is `__dict__`?**
The mapping that stores an instance's attributes. Objects with `__slots__` have no `__dict__`.

**Q3. What does `__slots__` give you and what does it cost?**
Lower memory and slightly faster attribute access. Cost: no dynamic attributes, and multiple inheritance with slots needs care.

**Q4. What makes an object callable?**
Defining `__call__`. Functions and classes are callable by default.

**Q5. How does Python find an attribute on an instance?**
It checks data descriptors on the type, then the instance `__dict__`, then non-data descriptors and class attributes, following the MRO. Descriptors are covered in Part 2.

---

## Lecture 5. Classes Part II: Properties, Class and Static Methods, Dataclasses

### Key concepts
- **`@property`:** makes a method behave like an attribute. Add `@x.setter` for writes. A property with no setter is **read-only**.
- **`@classmethod`:** receives the class as `cls`. Used for alternate constructors.
- **`@staticmethod`:** no implicit first argument. A function namespaced inside the class.
- **Scopes inside classes:** class body names are not visible inside methods without `self` or `ClassName`.
- **`@dataclass`** (`dataclasses` module) generates `__init__`, `__repr__`, and `__eq__` from annotated fields.
  - `field(default_factory=list)` for mutable defaults.
  - `frozen=True` makes instances immutable and hashable.
  - `order=True` generates comparison methods.
  - `__post_init__` runs after `__init__` for validation or derived fields.
  - `slots=True` (3.10+) adds `__slots__`.

### Code examples

```python
class Temperature:
    def __init__(self, celsius):
        self._c = celsius
    @property
    def celsius(self):
        return self._c
    @celsius.setter
    def celsius(self, value):
        if value < -273.15:
            raise ValueError("below absolute zero")
        self._c = value
    @property
    def fahrenheit(self):              # read-only, computed
        return self._c * 9 / 5 + 32

t = Temperature(25)
t.celsius = 30
print(t.fahrenheit)                    # 86.0
try:
    t.fahrenheit = 100                 # no setter
except AttributeError as e:
    print("read-only:", e)

class Record:
    def __init__(self, data):
        self.data = data
    @classmethod
    def from_csv_line(cls, line):      # alternate constructor
        return cls(line.split(","))
    @staticmethod
    def valid_name(name):
        return name.isidentifier()

r = Record.from_csv_line("a,b,c")
print(r.data, Record.valid_name("abc"))   # ['a','b','c'] True

from dataclasses import dataclass, field, asdict

@dataclass(order=True)
class Alert:
    score: float
    rule: str = field(compare=False)
    tags: list = field(default_factory=list)

    def __post_init__(self):
        if not 0 <= self.score <= 1:
            raise ValueError("score must be in [0, 1]")

a1 = Alert(0.9, "beacon")
a2 = Alert(0.4, "scan", ["low"])
print(sorted([a1, a2])[0].rule)         # scan
print(asdict(a2))                       # {'score': 0.4, 'rule': 'scan', 'tags': ['low']}

@dataclass(frozen=True)
class Host:
    ip: str
    port: int = 22

print(hash(Host("10.0.0.1")) == hash(Host("10.0.0.1")))   # True
try:
    Host("10.0.0.1").port = 80
except Exception as e:
    print(type(e).__name__)            # FrozenInstanceError
```

### Exercises

**P2-L5-E1. Add a validated read-only `id` property** to a class. The id is computed from `source` and `seq` and must not be set from outside.

<details><summary>Solution</summary>

```python
class Event:
    def __init__(self, source, seq):
        self.source = source
        self.seq = seq
    @property
    def id(self):
        return f"{self.source}-{self.seq:06d}"

e = Event("sensor", 42)
print(e.id)                 # sensor-000042
try:
    e.id = "x"
except AttributeError:
    print("id is read-only")
```
</details>

**P2-L5-E2. Convert a plain class to a dataclass** with a default list and a validation in `__post_init__`, and explain the mutable-default bug the dataclass prevents.

<details><summary>Solution</summary>

```python
from dataclasses import dataclass, field

@dataclass
class Batch:
    size: int
    items: list = field(default_factory=list)
    def __post_init__(self):
        if self.size <= 0:
            raise ValueError("size must be positive")

b1, b2 = Batch(8), Batch(8)
b1.items.append("x")
print(b2.items)          # []  (not shared)
```
A plain `items: list = []` default would be shared across instances. Dataclasses reject mutable defaults and point you to `default_factory`.
</details>

**P2-L5-E3. Write an alternate constructor** `Config.from_env(prefix)` that reads variables with a prefix from a dict (passed in for testability) into a dataclass.

<details><summary>Solution</summary>

```python
from dataclasses import dataclass

@dataclass
class Config:
    host: str
    port: int

    @classmethod
    def from_env(cls, env, prefix="APP_"):
        return cls(host=env[f"{prefix}HOST"], port=int(env[f"{prefix}PORT"]))

print(Config.from_env({"APP_HOST": "localhost", "APP_PORT": "8080"}))
# Config(host='localhost', port=8080)
```
</details>

### Interview Q&A

**Q1. What is a read-only property?**
A property with a getter and no setter. Assignment raises `AttributeError`.

**Q2. `@classmethod` vs `@staticmethod`?**
A classmethod receives the class and can construct subclasses correctly. A staticmethod receives nothing and is just namespaced code.

**Q3. Why does a dataclass reject `items: list = []`?**
Mutable defaults would be shared across instances. The dataclass raises `ValueError` and suggests `field(default_factory=list)`.

**Q4. Dataclass vs NamedTuple vs plain class?**
Dataclass: mutable by default, full class behavior, `frozen` option. NamedTuple: immutable tuple behavior. Plain class: when you need custom logic beyond fields.

**Q5. How do you make a dataclass hashable?**
`frozen=True` (generates `__hash__`), or define `__hash__` manually with `eq=True` and `frozen=False`, which gives `__hash__ = None`.

**Q6. What does `__post_init__` run after?**
The generated `__init__`. Use it for validation and computed fields. With `InitVar` you can pass values that are not stored as fields.

---

## Summary Checklist (Part 1)

- [ ] Dict internals, hashability, `__eq__`/`__hash__` contract, dict views
- [ ] `set`, `frozenset`, `defaultdict`, `OrderedDict`, `Counter`, `UserDict`
- [ ] JSON with custom types, NDJSON, pickle risks, joblib for trusted artifacts
- [ ] Instance vs class attributes, `__dict__`, `__slots__`, callables
- [ ] Properties (including read-only), class and static methods, dataclasses with `field`, `frozen`, `__post_init__`
