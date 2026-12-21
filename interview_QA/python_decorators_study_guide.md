# Python Decorators: Study Guide & Coding Examples

A **decorator** in Python is a callable (usually a function or class) that takes another callable, adds behavior before/after it (or intercepts its calls), and returns a replacement callable without modifying the original source code. Under the hood, `@dec` above `def f(): ...` is syntactic sugar for `f = dec(f)`.

---

## Study Notes: Core Mechanics

* **Closures & `*args, **kwargs`:** A wrapper function closes over `func` and forwards positional and keyword arguments so it works with arbitrary signatures.
* **Metadata preservation:** Always use `functools.wraps(func)` inside function decorators so `__name__`, `__doc__`, and type annotations are not overwritten by `wrapper`.
* **Import-time vs. call-time:** Decorator bodies run once when the module/class is defined; the inner `wrapper` runs on every invocation.
* **Stateful vs. stateless:** Simple cross-cutting concerns fit function decorators; stateful policies (counters, caches, registries) fit class-based decorators or descriptors.

---

## 1. Decorator Fundamentals

```python
from functools import wraps
from typing import Callable, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

def audit(func: Callable[P, R]) -> Callable[P, R]:
    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        return func(*args, **kwargs)
    return wrapper

@audit
def add(a: int, b: int) -> int:
    """Return the sum of two integers."""
    return a + b

assert add.__name__ == "add"
assert add(2, 3) == 5
```

---

## 2. Timer Decorator

Use `time.perf_counter()` (monotonic, high resolution) rather than `time.time()` for measuring elapsed execution time.

```python
import time
from functools import wraps
from typing import Callable, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

def timer(unit: str = "ms") -> Callable[[Callable[P, R]], Callable[P, R]]:
    scale = 1000.0 if unit == "ms" else 1.0

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed = (time.perf_counter() - start) * scale
                print(f"[TIMER] {func.__qualname__}: {elapsed:.3f} {unit}")
        return wrapper
    return decorator

@timer(unit="ms")
def crunch(n: int) -> int:
    return sum(i * i for i in range(n))

crunch(100_000)
```

---

## 3. Logger Decorator

Log arguments, return values, and exceptions—and redact sensitive keys before emitting logs.

```python
import logging
from functools import wraps
from typing import Callable, ParamSpec, TypeVar

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("app")

P = ParamSpec("P")
R = TypeVar("R")

def log_calls(redact: set[str] | None = None) -> Callable[[Callable[P, R]], Callable[P, R]]:
    secret_keys = redact or {"password", "token", "api_key"}

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            safe_kwargs = {
                k: "***" if k in secret_keys else v
                for k, v in kwargs.items()
            }
            logger.info("Calling %s args=%s kwargs=%s", func.__qualname__, args, safe_kwargs)
            try:
                result = func(*args, **kwargs)
            except Exception:
                logger.exception("Error in %s", func.__qualname__)
                raise
            logger.info("Returned from %s -> %r", func.__qualname__, result)
            return result
        return wrapper
    return decorator

@log_calls()
def authenticate(user: str, *, password: str) -> bool:
    return bool(user and password)

authenticate("alice", password="secret")
```

---

## 4. Stacked Decorators

Stacking applies decorators **bottom-up** at definition time, which creates a **top-down** call nesting at runtime:

```python
@dec_a
@dec_b
def f(): ...
# Equivalent to: f = dec_a(dec_b(f))
```

```python
@timer(unit="ms")
@log_calls()
def compute_tax(amount: float, *, rate: float = 0.18) -> float:
    return round(amount * rate, 2)

# Call order: timer.wrapper -> log_calls.wrapper -> compute_tax
compute_tax(1000.0, rate=0.18)
```

---

## 5. Memoization

For pure functions with hashable arguments, prefer `functools.lru_cache` or `functools.cache` in production. Writing a custom memoizer clarifies key construction, cache hits, and eviction bounds.

```python
from collections import OrderedDict
from functools import wraps
from typing import Callable, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

def memoize(maxsize: int = 128) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        cache: OrderedDict[tuple, R] = OrderedDict()
        hits = misses = 0

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            nonlocal hits, misses
            key = (args, tuple(sorted(kwargs.items())))
            if key in cache:
                hits += 1
                cache.move_to_end(key)
                return cache[key]

            misses += 1
            value = func(*args, **kwargs)
            cache[key] = value
            if len(cache) > maxsize:
                cache.popitem(last=False)
            return value

        wrapper.cache_info = lambda: {"hits": hits, "misses": misses, "size": len(cache)}  # type: ignore[attr-defined]
        wrapper.cache_clear = cache.clear  # type: ignore[attr-defined]
        return wrapper
    return decorator

@memoize(maxsize=64)
def fib(n: int) -> int:
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

assert fib(20) == 6765
print(fib.cache_info())
```

---

## 6. Decorator Classes (and Method Binding)

A class with `__call__` can act as a decorator and carry state (`calls`, `limit`, `locks`). **Watch out for methods:** a naive `__call__` class decorator does **not** bind `self` automatically unless you implement `__get__` (the descriptor protocol).

```python
import types
from functools import wraps
from typing import Any, Callable

class CallCounter:
    def __init__(self, func: Callable[..., Any]) -> None:
        wraps(func)(self)
        self.func = func
        self.calls = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self.func(*args, **kwargs)

    def __get__(self, instance: Any, owner: type | None = None) -> Callable[..., Any]:
        if instance is None:
            return self
        return types.MethodType(self, instance)

@CallCounter
def greet(name: str) -> str:
    return f"Hello, {name}"

class Greeter:
    @CallCounter
    def say_hi(self, name: str) -> str:
        return f"Hi, {name}"

greet("Ada")
Greeter().say_hi("Linus")
print("greet calls:", greet.calls)
```

---

## 7. Dispatching (`functools.singledispatch` & Method Dispatch)

**Single dispatch** chooses an implementation at runtime based on the type of the **first argument** (a clean alternative to `isinstance` chains). For **instance methods**, use `singledispatchmethod`.

```python
from functools import singledispatch, singledispatchmethod
import json

@singledispatch
def serialize(obj: object) -> str:
    raise TypeError(f"Unsupported type: {type(obj).__name__}")

@serialize.register
def _(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True)

@serialize.register
def _(obj: set) -> str:
    return json.dumps(sorted(obj))

class Exporter:
    @singledispatchmethod
    def export(self, payload: object) -> str:
        return str(payload)

    @export.register
    def _(self, payload: list) -> str:
        return ", ".join(map(str, payload))

print(serialize({"b": 1, "a": 2}))
print(serialize({3, 1, 2}))
print(Exporter().export([10, 20, 30]))
```

---

## Quick Comparison

| Pattern | Best For | Key Gotcha |
| :--- | :--- | :--- |
| Function decorator | Stateless timing, logging, auth | Forgetting `@wraps` loses metadata |
| Stacked decorators | Composing independent policies | Bottom-up wrap, top-down execution |
| Memoization | Repeated pure calls | Unhashable args raise `TypeError` |
| Decorator class | Stateful counters/quotas | Needs `__get__` for methods |
| Dispatching | Type-based polymorphism | Only dispatches on 1st arg's type |