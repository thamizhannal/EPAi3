# Python Phase 2: OOP & PyTorch, Part 2 of 4
## Polymorphism and Special Methods, Inheritance, Descriptors, Enums and Exceptions

Parts: **Part 1** (Lectures 1–5) · **Part 2** (this file, Lectures 6–9) · **Part 3** (Lectures 10–13) · **Part 4** (Lectures 14–16)

Relevance: your PyTorch work depends on these ideas. `nn.Module` is a class that uses `__call__`, `__getattr__`, `__setattr__`, and inheritance. Custom loss functions and datasets implement special methods. Pipelines raise and handle custom exceptions.

---

## Lecture 6. Polymorphism and Special Methods

### Key concepts
- **Polymorphism:** one interface, many implementations. Python uses **duck typing**: if it has the method, it works.
- **String representations:**
  - `__repr__`: unambiguous, for developers, ideally `eval`-able. Used by `repr()` and the REPL.
  - `__str__`: readable, for users. Used by `print()` and `str()`. If missing, falls back to `__repr__`.
- **Rich comparisons:** `__eq__`, `__ne__`, `__lt__`, `__le__`, `__gt__`, `__ge__`. Return `NotImplemented` for unsupported types so Python can try the reflected operation.
- **`functools.total_ordering`:** given `__eq__` and one of `__lt__` etc., fills in the rest.
- **Hashing and equality contract:** equal objects must have equal hashes. Derive both from the same fields.
- **Callables:** `__call__` makes instances behave like functions. This is how `nn.Module` works.
- **Container and numeric protocols:** `__len__`, `__getitem__`, `__iter__`, `__contains__`, `__add__`, `__mul__`, `__bool__`.

### Code examples

```python
from functools import total_ordering

@total_ordering
class Version:
    def __init__(self, major, minor):
        self.major, self.minor = major, minor
    def __repr__(self):
        return f"Version({self.major}, {self.minor})"
    def __str__(self):
        return f"v{self.major}.{self.minor}"
    def __eq__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        return (self.major, self.minor) == (other.major, other.minor)
    def __lt__(self, other):
        if not isinstance(other, Version):
            return NotImplemented
        return (self.major, self.minor) < (other.major, other.minor)
    def __hash__(self):
        return hash((self.major, self.minor))

v1, v2 = Version(1, 2), Version(1, 10)
print(str(v1), repr(v1), v1 < v2, v2 >= v1)    # v1.2 Version(1, 2) True True
print(sorted([v2, v1]))                         # [Version(1, 2), Version(1, 10)]

class Vector:
    def __init__(self, *xs):
        self.xs = tuple(xs)
    def __len__(self):
        return len(self.xs)
    def __getitem__(self, i):
        return self.xs[i]
    def __add__(self, other):
        if not isinstance(other, Vector) or len(other) != len(self):
            return NotImplemented
        return Vector(*(a + b for a, b in zip(self.xs, other.xs)))
    def __mul__(self, k):
        return Vector(*(k * a for a in self.xs))
    __rmul__ = __mul__                  # supports 2 * v
    def __bool__(self):
        return any(self.xs)
    def __repr__(self):
        return f"Vector{self.xs}"

v = Vector(1, 2) + Vector(3, 4)
print(v, 2 * v, len(v), bool(Vector(0, 0)))   # Vector(4, 6) Vector(8, 12) 2 False

class Model:
    def __call__(self, x):
        return x * 2
print(Model()(21))                             # 42 (callable like a function)

# Duck typing in practice
def total_length(items):
    return sum(len(i) for i in items)
print(total_length(["ab", [1, 2, 3], ("x",)]))   # 6
```

### Exercises

**P2-L6-E1. Implement a `Money` class** that supports `+` with the same currency only, compares by amount, and shows as `"10.00 USD"`.

<details><summary>Solution</summary>

```python
from functools import total_ordering
from decimal import Decimal

@total_ordering
class Money:
    def __init__(self, amount, currency):
        self.amount = Decimal(str(amount))
        self.currency = currency
    def __add__(self, other):
        if not isinstance(other, Money) or other.currency != self.currency:
            return NotImplemented
        return Money(self.amount + other.amount, self.currency)
    def __eq__(self, other):
        return isinstance(other, Money) and (self.amount, self.currency) == (other.amount, other.currency)
    def __lt__(self, other):
        if not isinstance(other, Money) or other.currency != self.currency:
            return NotImplemented
        return self.amount < other.amount
    def __hash__(self):
        return hash((self.amount, self.currency))
    def __str__(self):
        return f"{self.amount:.2f} {self.currency}"
    def __repr__(self):
        return f"Money({self.amount!r}, {self.currency!r})"

print(Money(5, "USD") + Money("5.00", "USD"))   # 10.00 USD
try:
    Money(1, "USD") + Money(1, "EUR")
except TypeError as e:
    print("error:", e)
```
</details>

**P2-L6-E2. Explain what `NotImplemented` does** with this code, and predict the output.

```python
class A:
    def __eq__(self, other):
        return NotImplemented
class B:
    def __eq__(self, other):
        return True
print(A() == B(), A() == 1)
```

<details><summary>Solution</summary>

`A() == B()` calls `A.__eq__`, which returns `NotImplemented`, so Python tries the reflected `B.__eq__`, which returns True. Output: `True`. For `A() == 1`, both sides return `NotImplemented`, so Python falls back to identity comparison and returns `False`. Output: `True False`.
</details>

**P2-L6-E3. Make a `Sequence`-like class iterable** using only `__getitem__`, and show that `in` and `list()` work.

<details><summary>Solution</summary>

```python
class Squares:
    def __init__(self, n):
        self.n = n
    def __getitem__(self, i):
        if not 0 <= i < self.n:
            raise IndexError(i)      # signals the end of iteration
        return i * i

s = Squares(4)
print(list(s), 9 in s)               # [0, 1, 4, 9] True
```
</details>

### Interview Q&A

**Q1. `__str__` vs `__repr__`?**
`__repr__` is for developers and should be unambiguous. `__str__` is for end users. `print` uses `__str__`, and the container display uses `__repr__`.

**Q2. Why return `NotImplemented` instead of raising?**
It lets Python try the reflected operation on the other operand, which keeps mixed-type operations working.

**Q3. What is the equality and hashing contract?**
If `a == b`, then `hash(a) == hash(b)`. Break it and sets and dicts misbehave.

**Q4. What does `__bool__` default to if not defined?**
`__len__` if defined, otherwise True.

**Q5. What is `total_ordering` for?**
Generates the missing comparison methods from `__eq__` and one ordering method.

**Q6. How does a PyTorch `nn.Module` use `__call__`?**
`module(x)` calls `__call__`, which runs registered hooks and then `forward(x)`. Always call the module, not `forward`, so hooks run.

---

## Lecture 7. Single Inheritance

### Key concepts
- **Single inheritance:** a class has one base class. Every class implicitly inherits from `object`.
- **`super()`** calls the next class in the MRO. Use it in `__init__` and overridden methods, with no arguments in Python 3.
- **Method resolution order (MRO):** `Class.__mro__` lists the lookup order. For single inheritance it is a straight chain.
- **Overriding:** replace a base method completely.
- **Extending:** call `super()` and add behavior.
- **Delegation (composition):** an object holds another object and forwards calls, often via `__getattr__`. Prefer delegation over deep inheritance.
- **`object` class:** base of everything. Provides `__repr__`, `__eq__` (identity), `__hash__`, `__init_subclass__`, and more.
- **`__slots__` and inheritance:** a subclass without `__slots__` gets a `__dict__` again. Define slots in every class in the chain to save memory.

### Code examples

```python
class Detector:
    def __init__(self, name):
        self.name = name
    def score(self, event):
        return 0.0
    def describe(self):
        return f"Detector({self.name})"

class DgaDetector(Detector):
    def __init__(self, name, threshold):
        super().__init__(name)           # extend __init__
        self.threshold = threshold
    def score(self, event):              # override
        return 0.9 if event.get("dga") else 0.1
    def describe(self):                  # extend behavior
        return super().describe() + f" threshold={self.threshold}"

d = DgaDetector("dga", 0.5)
print(d.score({"dga": True}), d.describe())
print([c.__name__ for c in DgaDetector.__mro__])   # DgaDetector, Detector, object

class Logger:
    def __init__(self, sink):
        self.sink = sink
    def log(self, msg):
        self.sink.append(msg)

class Pipeline:
    """Delegation: holds a logger and forwards log calls."""
    def __init__(self, logger):
        self._logger = logger
    def __getattr__(self, name):        # only called when normal lookup fails
        return getattr(self._logger, name)

sink = []
p = Pipeline(Logger(sink))
p.log("started")
print(sink)                              # ['started']

class Point:
    __slots__ = ("x",)
class Point3D(Point):
    __slots__ = ("z",)                  # keep slots in every class
    def __init__(self):
        self.z = 1
p3 = Point3D()
print(hasattr(p3, "__dict__"))           # False
```

### Exercises

**P2-L7-E1. Build a `Model` base class with `predict` and `fit`,** then a `LogisticModel` subclass that overrides `predict` and extends `fit` to record the training size.

<details><summary>Solution</summary>

```python
class Model:
    def __init__(self):
        self.trained_on = 0
    def fit(self, X, y):
        self.trained_on = len(X)
        return self
    def predict(self, X):
        raise NotImplementedError

class LogisticModel(Model):
    def __init__(self, threshold=0.5):
        super().__init__()
        self.threshold = threshold
    def fit(self, X, y):
        super().fit(X, y)              # extend
        self.weights = [0.0] * len(X[0])
        return self
    def predict(self, X):              # override
        return [int(sum(x) > self.threshold) for x in X]

m = LogisticModel(1.0).fit([[1, 0], [0, 1]], [1, 0])
print(m.trained_on, m.predict([[1, 1], [0, 0]]))   # 2 [1, 0]
```
</details>

**P2-L7-E2. Replace inheritance with delegation** for a `ReportWriter` that needs a `Formatter` but should not inherit from it.

<details><summary>Solution</summary>

```python
class Formatter:
    def fmt(self, text):
        return f"[{text.upper()}]"

class ReportWriter:
    def __init__(self, formatter):
        self._fmt = formatter
    def write(self, text):
        return self._fmt.fmt(text)

print(ReportWriter(Formatter()).write("ok"))   # [OK]
```
Reason: a report writer is not a kind of formatter, so composition models it better.
</details>

**P2-L7-E3. Show what goes wrong when a base class is not cooperative** (it doesn't call `super().__init__`), and fix it.

<details><summary>Solution</summary>

```python
class Base:
    def __init__(self):
        self.ready = False          # never calls super().__init__()

class Child(Base):
    def __init__(self):
        super().__init__()
        self.extra = True

c = Child()
print(c.ready, c.extra)             # False True

# Fix: every class in a chain calls super().__init__() with the same signature
class Base2:
    def __init__(self, **kwargs):
        super().__init__(**kwargs)   # cooperative: passes unknown args along
        self.ready = False
```
</details>

### Interview Q&A

**Q1. What does `super()` resolve to?**
The next class in the MRO of the instance's type, not necessarily the direct base in a complex hierarchy.

**Q2. Inheritance or composition?**
Inheritance models an "is-a" relationship and couples the classes. Composition models "has-a" and is more flexible. Prefer composition when you only need code reuse.

**Q3. What does `__getattr__` do and when is it called?**
Called only when normal attribute lookup fails. Useful for delegation, but avoid it for hot paths.

**Q4. Why define `__slots__` in every subclass?**
If a subclass omits it, instances get a `__dict__` again and the memory saving is lost.

**Q5. What is the difference between overriding and extending?**
Overriding replaces the behavior. Extending calls `super()` and adds to it.

**Q6. Why does `nn.Module` require `super().__init__()` in subclasses?**
It sets up internal registries for parameters, buffers, and submodules. Without it, attribute assignment of layers does not register them.

---

## Lecture 8. Descriptors, Properties, Weak References

### Key concepts
- **Descriptor:** an object with `__get__`, `__set__`, and/or `__delete__` stored as a class attribute. It controls attribute access.
- **Data descriptor:** defines `__set__` or `__delete__`. It takes priority over the instance `__dict__`.
- **Non-data descriptor:** only `__get__`. The instance `__dict__` takes priority. Functions are non-data descriptors, which is how methods bind to instances.
- **`property`** is a built-in data descriptor.
- **`__set_name__(self, owner, name)`:** called when the class is created, so the descriptor learns its attribute name. Use it to store values under a private key.
- **Property lookup order:** data descriptor on the class, then instance `__dict__`, then non-data descriptor or class attribute.
- **Strong vs weak references:** a strong reference keeps an object alive. `weakref.ref(obj)` does not. Use weak references for caches and back-pointers to avoid memory leaks.

### Code examples

```python
class Positive:
    """Validated data descriptor."""
    def __set_name__(self, owner, name):
        self.private = "_" + name
    def __get__(self, instance, owner):
        if instance is None:
            return self
        return getattr(instance, self.private, None)
    def __set__(self, instance, value):
        if value <= 0:
            raise ValueError(f"{self.private[1:]} must be positive")
        setattr(instance, self.private, value)

class Layer:
    units = Positive()
    dropout_p = Positive()
    def __init__(self, units, dropout_p):
        self.units = units
        self.dropout_p = dropout_p

layer = Layer(64, 0.2)
print(layer.units, layer.__dict__)     # 64 {'_units': 64, '_dropout_p': 0.2}
try:
    layer.units = -1
except ValueError as e:
    print("error:", e)

# Descriptor priority demo
class DataDesc:
    def __get__(self, obj, cls): return "from descriptor"
    def __set__(self, obj, val): pass
class Demo:
    x = DataDesc()
d = Demo()
d.__dict__["x"] = "from dict"
print(d.x)                             # from descriptor (data descriptor wins)

import weakref

class Node:
    def __init__(self, name):
        self.name = name

n = Node("root")
ref = weakref.ref(n)
print(ref().name)                      # root
del n
print(ref())                           # None: the object was freed

cache = weakref.WeakValueDictionary()
obj = Node("cached")
cache["k"] = obj
print("k" in cache)                    # True
del obj
print("k" in cache)                    # False (entry removed when object dies)
```

### Exercises

**P2-L8-E1. Write a `Bounded` descriptor** that accepts values only between `lo` and `hi`, with those limits passed to the constructor.

<details><summary>Solution</summary>

```python
class Bounded:
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi
    def __set_name__(self, owner, name):
        self.private = "_" + name
    def __get__(self, instance, owner):
        if instance is None:
            return self
        return getattr(instance, self.private)
    def __set__(self, instance, value):
        if not self.lo <= value <= self.hi:
            raise ValueError(f"{value} outside [{self.lo}, {self.hi}]")
        setattr(instance, self.private, value)

class Detector:
    threshold = Bounded(0.0, 1.0)
    def __init__(self, t):
        self.threshold = t

print(Detector(0.7).threshold)
try:
    Detector(1.5)
except ValueError as e:
    print(e)
```
</details>

**P2-L8-E2. Use a weak cache** so that cached feature objects disappear when no one else uses them.

<details><summary>Solution</summary>

```python
import weakref

class Features:
    def __init__(self, key):
        self.key = key

cache = weakref.WeakValueDictionary()

def get_features(key):
    f = cache.get(key)
    if f is None:
        f = Features(key)
        cache[key] = f
    return f

a = get_features("h1")
print(len(cache))     # 1
del a
print(len(cache))     # 0
```
</details>

**P2-L8-E3. Explain why `property` is a data descriptor** and show that an instance attribute with the same name cannot shadow it.

<details><summary>Solution</summary>

```python
class T:
    @property
    def value(self):
        return 1

t = T()
t.__dict__["value"] = 99     # bypass the property by writing to __dict__
print(t.value)               # 1  (property takes priority)
```
Because `property` defines `__set__` and `__get__`, it is a data descriptor, so the instance dictionary cannot override it.
</details>

### Interview Q&A

**Q1. Data vs non-data descriptor?**
Data descriptors define `__set__` or `__delete__` and take priority over instance attributes. Non-data descriptors yield to the instance `__dict__`.

**Q2. How do methods work?**
Functions are non-data descriptors. Accessing `obj.method` calls `__get__`, which returns a bound method.

**Q3. What does `__set_name__` give you?**
The attribute name, at class creation time. Lets a descriptor store its data under a private key.

**Q4. Why use weak references?**
To cache or reference objects without keeping them alive, which prevents memory leaks in caches and observer lists.

**Q5. What is the property lookup order?**
Data descriptor on the type, then instance `__dict__`, then non-data descriptor or class attribute.

**Q6. Where do descriptors show up in PyTorch?**
`nn.Parameter` and buffers are registered through the module's attribute machinery, and `property` is used widely for read-only shape and device accessors. Understanding descriptors explains why assignment behaves differently for parameters and plain tensors.

---

## Lecture 9. Enumerations and Exceptions

### Key concepts
- **Enum** (`enum.Enum`): a set of named constants with identity and `.name`/`.value`.
- **IntEnum:** members compare equal to integers. **StrEnum** (3.11+): members are strings. **Flag / IntFlag:** members combine with bitwise operators (useful for permissions and flags).
- **Aliases:** two names with the same value; the second name is an alias of the first.
- **Custom enums:** add methods and properties. Use `auto()` for automatic values.
- **Exceptions:** all derive from `BaseException`. Catch `Exception` in most code, not bare `except:`.
- **Handling:** `try / except / else / finally`. Use EAFP style (try the operation, handle failure).
- **Raising:** `raise ValueError("msg") from original` keeps the original traceback as the cause.
- **Custom exceptions:** subclass `Exception`, add attributes for context, and make the hierarchy meaningful (a base class for your library).

### Code examples

```python
from enum import Enum, IntEnum, Flag, auto

class Severity(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3

print(Severity.HIGH > Severity.LOW, Severity(2).name)    # True MEDIUM

class Status(Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    ENABLED = "active"           # alias of ACTIVE

print(Status.ENABLED is Status.ACTIVE)    # True
print(list(Status))                       # ACTIVE and INACTIVE only (aliases are skipped)

class Perm(Flag):
    READ = auto()
    WRITE = auto()
    EXEC = auto()

p = Perm.READ | Perm.WRITE
print(Perm.WRITE in p, Perm.EXEC in p)    # True False

class Action(Enum):
    BLOCK = "block"
    ALERT = "alert"
    @property
    def is_disruptive(self):
        return self is Action.BLOCK
print(Action("block").is_disruptive)      # True

class ScoringError(Exception):
    """Base error for the scoring library."""

class ModelNotLoaded(ScoringError):
    def __init__(self, model_name):
        super().__init__(f"model not loaded: {model_name}")
        self.model_name = model_name

def load(name):
    raise ModelNotLoaded(name)

try:
    load("dga")
except ScoringError as e:           # catch the family
    print(type(e).__name__, e.model_name, "|", e)

def parse_score(raw):
    try:
        value = float(raw)
    except ValueError as exc:
        raise ScoringError(f"bad score {raw!r}") from exc
    else:
        return value
    finally:
        pass

try:
    parse_score("abc")
except ScoringError as e:
    print(e, "| cause:", type(e.__cause__).__name__)   # cause: ValueError
```

### Exercises

**P2-L9-E1. Define an `Enum` for DNS record types** with a method `is_common` that returns True for A and AAAA, and show a lookup by string value.

<details><summary>Solution</summary>

```python
from enum import Enum

class RecordType(Enum):
    A = "A"
    AAAA = "AAAA"
    TXT = "TXT"
    MX = "MX"

    @property
    def is_common(self):
        return self in (RecordType.A, RecordType.AAAA)

print(RecordType("TXT").name, RecordType.A.is_common, RecordType.TXT.is_common)
# TXT True False
```
</details>

**P2-L9-E2. Write a custom exception with context and use exception chaining** to report a failed feature extraction for a specific domain.

<details><summary>Solution</summary>

```python
class FeatureError(Exception):
    def __init__(self, domain, reason):
        super().__init__(f"feature extraction failed for {domain}: {reason}")
        self.domain = domain
        self.reason = reason

def entropy_of(domain):
    if not domain:
        raise ValueError("empty domain")
    return 0.0

def extract(domain):
    try:
        return entropy_of(domain)
    except ValueError as exc:
        raise FeatureError(domain or "<none>", str(exc)) from exc

try:
    extract("")
except FeatureError as e:
    print(e, "| domain:", e.domain, "| cause:", repr(e.__cause__))
```
</details>

**P2-L9-E3. Implement retry for a transient error, re-raising the original error after the final attempt.**

<details><summary>Solution</summary>

```python
class TransientError(Exception):
    pass

def with_retries(fn, attempts=3):
    last = None
    for _ in range(attempts):
        try:
            return fn()
        except TransientError as exc:
            last = exc
    raise last

calls = {"n": 0}
def flaky():
    calls["n"] += 1
    if calls["n"] < 3:
        raise TransientError("timeout")
    return "ok"

print(with_retries(flaky), calls["n"])     # ok 3
```
</details>

### Interview Q&A

**Q1. Enum vs a set of constants?**
Enums have identity, iteration, validation on lookup (`Enum("x")` raises for invalid values), and can carry methods.

**Q2. What are enum aliases?**
Extra names for the same value. The alias is the same object as the canonical member.

**Q3. Why is bare `except:` bad?**
It catches `KeyboardInterrupt` and `SystemExit`, hiding real problems. Catch specific exceptions.

**Q4. What is EAFP?**
"Easier to ask forgiveness than permission": try the operation and handle the exception, instead of checking first. Common in Python.

**Q5. What does `raise X from Y` do?**
Sets `X.__cause__` to `Y` and shows both in the traceback. Use it to preserve context when translating exceptions.

**Q6. How do you design a custom exception hierarchy?**
A base class for the library, subclasses for distinct failure modes, and attributes carrying context. Callers can catch the base or a specific case.

---

## Summary Checklist (Part 2)

- [ ] `__repr__`/`__str__`, rich comparisons, `NotImplemented`, hashing contract
- [ ] Container and numeric protocols, `__call__` (how `nn.Module` works)
- [ ] `super()`, MRO, overriding vs extending, composition, `__slots__` in hierarchies
- [ ] Descriptors (data vs non-data), `__set_name__`, property lookup, weak references
- [ ] Enums (IntEnum, Flag, aliases), custom exceptions, chaining, EAFP
