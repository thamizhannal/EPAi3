# Python Phase 2: OOP & PyTorch, Part 3 of 4
## PyTorch Basics I & II, Intermediate I (Containers, Layers, Internals), Intermediate II (Losses, Utilities, Profiling, MACs/FLOPs, Memory)

Parts: **Part 1** (Lectures 1–5) · **Part 2** (Lectures 6–9) · **Part 3** (this file, Lectures 10–13) · **Part 4** (Lectures 14–16)

Relevance to your resume: you have shipped PyTorch DNNs for NetFlow threat detection and worked with Hugging Face, ONNX, and embeddings. These lectures cover the pieces an interviewer will probe: tensor shapes, the training pipeline, module design, loss choice, profiling, and memory.

Install check (Part 1 prerequisites): `python -c "import torch; print(torch.__version__)"`. A CPU build is enough for every example here.

---

## Lecture 10. PyTorch Basics I: Tensors, Shapes, Rank, Axes, NumPy Interop

### Key concepts
- **Tensor:** a multi-dimensional array with a `dtype`, a `device` (CPU or GPU), and optionally `requires_grad` for autograd.
- **Rank** (`t.ndim` or `t.dim()`): number of axes. A scalar has rank 0, a vector rank 1, an image batch rank 4.
- **Shape** (`t.shape`): size along each axis. **Axis** = index of a dimension. `dim=0` is the first axis.
- **Common image batch layout:** `(N, C, H, W)` for PyTorch. NumPy images are usually `(H, W, C)`. Converting requires `permute`.
- **Sequence layout:** `(N, L, F)` when `batch_first=True` (for example, `nn.LSTM`).
- **Shape ops:** `reshape` (may copy), `view` (needs contiguous memory, shares storage), `permute`, `transpose`, `unsqueeze`, `squeeze`, `flatten`, `cat`, `stack`.
- **Broadcasting** follows NumPy rules: align from the right; a size of 1 stretches.
- **Variable:** historical wrapper, merged into Tensor in PyTorch 0.4. Use `requires_grad=True` on tensors.
- **NumPy interop:** `torch.from_numpy(arr)` shares memory with the array. `t.numpy()` works only on CPU tensors that do not require grad. Use `t.detach().cpu().numpy()` when in doubt.

### Code examples

```python
import torch
import numpy as np

torch.manual_seed(0)
x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
print(x.shape, x.dim(), x.dtype, x.device)     # torch.Size([2, 3]) 2 torch.float32 cpu

print(torch.zeros(2, 3).shape, torch.arange(6).reshape(2, 3).dtype)   # torch.int64
print(torch.randn(4, 3).mean().item() != 0)    # almost surely True

# Rank and axes
batch = torch.rand(8, 3, 32, 32)               # (N, C, H, W): an image batch
print(batch.ndim, batch.shape[0], batch.size(1))   # 4 8 3

# Reshape vs view
y = torch.arange(12)
print(y.view(3, 4).shape, y.reshape(2, -1).shape)       # (3,4) (2,6)
t = y.view(3, 4).t()                    # transpose makes memory non-contiguous
print(t.is_contiguous())                # False
print(t.reshape(-1)[:4])                # reshape copies if needed, no error
# t.view(-1) would raise: view needs contiguous memory

# Shape manipulation
v = torch.tensor([1, 2, 3])
print(v.unsqueeze(0).shape, v.unsqueeze(1).shape)   # (1,3) (3,1)
print(torch.zeros(1, 3, 1).squeeze().shape)         # (3,)
print(batch.permute(0, 2, 3, 1).shape)              # (8, 32, 32, 3): NCHW -> NHWC
print(torch.cat([x, x], dim=0).shape, torch.stack([x, x]).shape)   # (4,3) (2,2,3)

# Broadcasting
a = torch.ones(4, 1)
b = torch.arange(3)
print((a + b).shape)                    # (4, 3)

# Matrix multiplication
m = torch.rand(5, 3) @ torch.rand(3, 2)
print(m.shape)                          # (5, 2)

# NumPy interop
arr = np.arange(4, dtype=np.float32)
t1 = torch.from_numpy(arr)              # shares memory
arr[0] = 99
print(t1[0].item())                     # 99.0
back = t1.numpy()                       # ok: CPU, no grad
w = torch.ones(2, requires_grad=True)
print(w.detach().numpy())               # use detach before .numpy()
```

### Exercises

**P2-L10-E1. Convert a batch of NumPy RGB images `(N, H, W, 3)` to a PyTorch batch `(N, 3, H, W)` float tensor scaled to [0, 1].**

<details><summary>Solution</summary>

```python
import numpy as np
import torch

def to_torch_batch(imgs_uint8):
    t = torch.from_numpy(imgs_uint8).float() / 255.0      # (N, H, W, 3)
    return t.permute(0, 3, 1, 2).contiguous()              # (N, 3, H, W)

imgs = np.random.randint(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)
out = to_torch_batch(imgs)
print(out.shape, out.dtype, float(out.max()) <= 1.0)       # torch.Size([4, 3, 32, 32]) torch.float32 True
```
</details>

**P2-L10-E2. Flatten a batch of feature maps `(N, C, H, W)` to `(N, C*H*W)`** for a dense layer, and show two equivalent ways.

<details><summary>Solution</summary>

```python
import torch

x = torch.rand(8, 16, 4, 4)
a = x.flatten(start_dim=1)
b = x.reshape(x.shape[0], -1)
print(a.shape, torch.equal(a, b))     # torch.Size([8, 256]) True
```
</details>

**P2-L10-E3. Explain why this fails and fix it.**

```python
x = torch.arange(12).reshape(3, 4).t()
x.view(-1)
```

<details><summary>Solution</summary>

Transposing produces a non-contiguous tensor. `view` needs compatible strides and raises `RuntimeError`. Fix with `reshape(-1)` (copies if needed) or `x.contiguous().view(-1)`.
</details>

### Interview Q&A

**Q1. What is the rank of a tensor and how do you get it?**
Number of dimensions. `t.ndim` or `t.dim()`. A batch of RGB images has rank 4.

**Q2. `view` vs `reshape`?**
`view` returns a view sharing storage, and requires contiguous memory. `reshape` returns a view when possible, otherwise a copy.

**Q3. What is the default PyTorch image layout and why does it matter?**
`(N, C, H, W)`. Passing NumPy `(H, W, C)` without permuting silently trains on the wrong axes.

**Q4. What does `torch.from_numpy` share?**
Memory. Changing the array changes the tensor and vice versa.

**Q5. What does broadcasting require?**
Dimensions aligned from the right must be equal or 1.

**Q6. What is `requires_grad` and where is `Variable`?**
`requires_grad=True` tells autograd to track operations on the tensor. `Variable` is deprecated; tensors do the same job.

---

## Lecture 11. PyTorch Basics II: Data, DataLoader, Forward, Training Pipeline

### Key concepts
- **Dataset:** implements `__len__` and `__getitem__`. Returns one sample.
- **DataLoader:** batches, shuffles, and optionally loads in parallel (`num_workers`). `collate_fn` controls how samples are stacked.
- **`nn.Module`:** define layers in `__init__` and computation in `forward`. Call the module (`model(x)`), not `forward`, so hooks run.
- **Training pipeline:** `model.train()` → loop over batches → `zero_grad` → forward → loss → `backward` → `optimizer.step` → metrics. Then `model.eval()` and `torch.no_grad()` for validation.
- **Checkpoints:** save `state_dict()` for the model and optimizer, plus epoch and metrics.
- **Reproducibility:** seed torch, NumPy, and Python random; use `DataLoader(generator=...)` for deterministic shuffling.

### Code examples

```python
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

class FlowDataset(Dataset):
    """Synthetic NetFlow-like features: label 1 = attack."""
    def __init__(self, n=2000, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 6, generator=g)
        self.y = (self.x[:, 0] + 0.5 * self.x[:, 3] > 0.8).long()
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.x[i], self.y[i]

class Detector(nn.Module):
    def __init__(self, n_in=6, hidden=32, n_out=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, n_out),
        )
    def forward(self, x):
        return self.net(x)           # raw logits

full = FlowDataset()
train_set, val_set = random_split(full, [1600, 400],
                                  generator=torch.Generator().manual_seed(0))
train_dl = DataLoader(train_set, batch_size=64, shuffle=True)
val_dl = DataLoader(val_set, batch_size=128)

model = Detector()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def run_epoch(loader, train):
    model.train(train)               # switches dropout on or off
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        if train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(train):
            logits = model(xb)
            loss = criterion(logits, yb)
        if train:
            loss.backward()
            optimizer.step()
        loss_sum += loss.item() * len(yb)
        correct += (logits.argmax(1) == yb).sum().item()
        total += len(yb)
    return loss_sum / total, correct / total

for epoch in range(5):
    tr_loss, tr_acc = run_epoch(train_dl, train=True)
    va_loss, va_acc = run_epoch(val_dl, train=False)
    print(f"epoch {epoch} train {tr_acc:.3f} val {va_acc:.3f}")

torch.save({"model": model.state_dict(), "optim": optimizer.state_dict(), "epoch": 4},
           "/tmp/detector.pt")
ckpt = torch.load("/tmp/detector.pt", weights_only=True)
model.load_state_dict(ckpt["model"])
```

### Exercises

**P2-L11-E1. Write a `collate_fn`** that pads variable-length sequences of different lengths in a batch and returns a length tensor.

<details><summary>Solution</summary>

```python
import torch
from torch.nn.utils.rnn import pad_sequence

def collate_seqs(batch):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    padded = pad_sequence(seqs, batch_first=True, padding_value=0.0)
    return padded, lengths, torch.tensor(labels)

batch = [(torch.ones(3), 1), (torch.ones(5), 0)]
x, lengths, y = collate_seqs(batch)
print(x.shape, lengths.tolist(), y.tolist())   # (2, 5) [3, 5] [1, 0]
```
</details>

**P2-L11-E2. Write a minimal `forward` for a two-input model** that takes numeric features and a categorical ID, using an embedding (see Lecture 12 for `nn.Embedding`).

<details><summary>Solution</summary>

```python
import torch
import torch.nn as nn

class TwoInput(nn.Module):
    def __init__(self, n_num=4, n_ids=100, emb=8):
        super().__init__()
        self.emb = nn.Embedding(n_ids, emb)
        self.head = nn.Linear(n_num + emb, 1)
    def forward(self, numeric, ids):
        e = self.emb(ids)                       # (N, emb)
        return self.head(torch.cat([numeric, e], dim=1)).squeeze(1)

m = TwoInput()
out = m(torch.rand(3, 4), torch.tensor([1, 5, 9]))
print(out.shape)    # torch.Size([3])
```
</details>

**P2-L11-E3. Find the bug in this training step.**

```python
for xb, yb in loader:
    loss = criterion(model(xb), yb)
    loss.backward()
    optimizer.step()
```

<details><summary>Solution</summary>

Missing `optimizer.zero_grad()`, so gradients accumulate across batches. Also, `model.train()` should be set before the loop, and validation should run in `eval()` mode under `no_grad()`. Correct:

```python
model.train()
for xb, yb in loader:
    optimizer.zero_grad()
    loss = criterion(model(xb), yb)
    loss.backward()
    optimizer.step()
```
</details>

### Interview Q&A

**Q1. What is the difference between `Dataset` and `DataLoader`?**
`Dataset` gives one sample at a time. `DataLoader` batches, shuffles, and parallelizes loading.

**Q2. Why call `model(x)` and not `model.forward(x)`?**
`__call__` runs forward hooks and other registered behavior. Calling `forward` directly skips hooks.

**Q3. Why `zero_grad` each step?**
Gradients accumulate by default. Without zeroing, each step uses the sum of old and new gradients.

**Q4. What must you do for validation?**
`model.eval()` (disables dropout, uses BatchNorm running stats) and `torch.no_grad()` (saves memory and time).

**Q5. What should a checkpoint contain?**
Model `state_dict`, optimizer `state_dict`, epoch, and metrics. Saving the whole pickled model is fragile across code changes.

**Q6. Why `weights_only=True` in `torch.load`?**
It restricts unpickling to tensors and basic types, reducing the risk of arbitrary code execution from untrusted checkpoints.

---

## Lecture 12. PyTorch Intermediate I: Classes, Containers, Layers, Activations, and Internals

### Key concepts
- **nn.Module** is the base class for all network components. Attribute assignment of modules and `nn.Parameter` registers them automatically.
- **Containers:**
  - `nn.Sequential`: runs modules in order.
  - `nn.ModuleList`: list of modules, registered, but no forward defined.
  - `nn.ModuleDict`: dict of modules by name.
  - `nn.ParameterList` / `nn.ParameterDict`: registered parameters.
- **Common layers:** `nn.Linear`, `nn.Conv1d/2d`, `nn.BatchNorm1d/2d`, `nn.LayerNorm`, `nn.Dropout`, `nn.Embedding`, `nn.LSTM`, `nn.GRU`, `nn.MultiheadAttention`.
- **Activations:** `nn.ReLU`, `nn.LeakyReLU`, `nn.GELU`, `nn.SiLU`, `nn.Sigmoid`, `nn.Tanh`, `nn.Softmax(dim=...)`. Functional forms: `torch.nn.functional`.
- **Inspection:** `named_parameters()`, `named_modules()`, `parameters()` for the optimizer, `buffers()` for non-trainable state (such as BatchNorm running stats).
- **Initialization:** `nn.init.kaiming_normal_` for ReLU, `xavier_uniform_` for tanh or sigmoid.
- **Hooks:** `register_forward_hook` and `register_full_backward_hook` observe activations and gradients (used for profiling and debugging).

### PyTorch internals (how it uses advanced Python)
- **Tensor and storage:** a tensor is metadata (shape, strides, dtype, offset) over a shared `Storage`. Views change metadata, not data. This is why `view`, slicing, and `transpose` are cheap.
- **C++ core (ATen):** the heavy operations are C++ and CUDA kernels. Python is the orchestration layer. Dispatch chooses the kernel by dtype, device, and autograd key.
- **Python bindings:** generated from C++ and exposed as Python objects. Calls release the GIL during heavy C++ work, so threads can run in parallel for compute.
- **`__torch_function__` protocol:** lets objects (tensor subclasses, some libraries) intercept torch functions. Used for things like lazy tensors and monkey-patched profilers.
- **Autograd engine:** a C++ engine that walks the graph built during the forward pass (see Part 4).
- **Multiprocessing in DataLoader:** worker processes call `__getitem__`. This is why datasets must be picklable and why shared state needs care.
- **Module call path:** `module(x)` → `__call__` (Python) → hooks → `forward` (Python) → tensor ops (C++ dispatch).

### Code examples

```python
import torch
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.lin = nn.Linear(n_in, n_out)
        self.bn = nn.BatchNorm1d(n_out)
        self.act = nn.GELU()
    def forward(self, x):
        return self.act(self.bn(self.lin(x)))

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(10, 32), Block(32, 16)])
        self.heads = nn.ModuleDict({"attack": nn.Linear(16, 1), "family": nn.Linear(16, 5)})
    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return {k: head(x) for k, head in self.heads.items()}

net = Net()
out = net(torch.rand(4, 10))
print({k: v.shape for k, v in out.items()})   # {'attack': (4,1), 'family': (4,5)}
print([n for n, _ in net.named_parameters()][:4])
print(sum(p.numel() for p in net.parameters()))

# Sequential with activations
seq = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2), nn.Softmax(dim=1))
probs = seq(torch.rand(3, 4))
print(probs.sum(dim=1))                      # tensor([1., 1., 1.])

# Embedding and LSTM shapes
emb = nn.Embedding(num_embeddings=50, embedding_dim=8)
lstm = nn.LSTM(input_size=8, hidden_size=16, batch_first=True)
ids = torch.randint(0, 50, (2, 7))           # (N, L)
seq_out, (h, c) = lstm(emb(ids))
print(seq_out.shape, h.shape)                # (2, 7, 16) (1, 2, 16)

# Hook to inspect activations
acts = {}
def save_act(name):
    def hook(module, inp, out):
        acts[name] = out.detach()
    return hook
net.blocks[0].act.register_forward_hook(save_act("block0"))
_ = net(torch.rand(4, 10))
print(acts["block0"].shape)                  # (4, 32)

# Buffers vs parameters
bn = nn.BatchNorm1d(3)
print([n for n, _ in bn.named_parameters()], [n for n, _ in bn.named_buffers()])
# ['weight', 'bias'] ['running_mean', 'running_var', 'num_batches_tracked']
```

### Exercises

**P2-L12-E1. Build a `MLP(sizes, dropout)`** that takes a list of layer sizes and builds `Linear → ReLU → Dropout` blocks, with no activation after the last layer. Use `nn.Sequential`.

<details><summary>Solution</summary>

```python
import torch.nn as nn

def MLP(sizes, dropout=0.0):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:                  # no activation after the last layer
            layers += [nn.ReLU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)

net = MLP([10, 32, 16, 2], dropout=0.2)
print(net)
```
</details>

**P2-L12-E2. Show that a plain Python list of layers is not registered, and fix it with `ModuleList`.**

<details><summary>Solution</summary>

```python
import torch.nn as nn

class Bad(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(2, 2), nn.Linear(2, 2)]   # not registered
print(len(list(Bad().parameters())))   # 0 : optimizer would see no parameters

class Good(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
print(len(list(Good().parameters())))  # 4
```
</details>

**P2-L12-E3. Count parameters per layer** and report the total, using `named_parameters`.

<details><summary>Solution</summary>

```python
import torch.nn as nn

def param_report(model):
    rows = [(name, p.numel()) for name, p in model.named_parameters()]
    total = sum(n for _, n in rows)
    for name, n in rows:
        print(f"{name:<25}{n:>8}")
    print(f"{'total':<25}{total:>8}")

param_report(nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2)))
```
</details>

### Interview Q&A

**Q1. Why must layers be stored as attributes or in containers?**
PyTorch registers `nn.Module` and `nn.Parameter` assignments in `__setattr__`. Plain lists are invisible to `parameters()` and the optimizer.

**Q2. `Sequential` vs `ModuleList`?**
`Sequential` has an implicit `forward` that chains modules. `ModuleList` only registers them; you write the loop.

**Q3. What is a buffer and how does it differ from a parameter?**
A buffer is state saved in `state_dict` but not trained (for example, BatchNorm running stats). Register with `register_buffer`.

**Q4. How does `Linear` store weights?**
As a `(out_features, in_features)` matrix, and `forward` computes `x @ W.T + b`.

**Q5. What does `Embedding` do?**
Looks up a learned vector per integer ID, equivalent to a one-hot matrix times a weight matrix, without the one-hot cost.

**Q6. What happens at the C++ level when you run `a + b` on tensors?**
Python calls the binding, which dispatches to a C++ kernel chosen by dtype, device, and autograd state. The Python GIL is released during heavy compute.

**Q7. How do forward hooks help you debug a model?**
They capture intermediate activations without editing `forward`, useful for finding NaNs or dead ReLUs.

---

## Lecture 13. PyTorch Intermediate II: Distance and Loss Functions, Utilities, Profiling, MACs/FLOPs, Memory

### Key concepts
- **Distances:** `torch.cdist` (pairwise p-norm), `F.pairwise_distance`, `F.cosine_similarity`. Used for embeddings, retrieval, and triplet losses.
- **Basic losses:**
  - `nn.MSELoss`, `nn.L1Loss`, `nn.SmoothL1Loss`: regression.
  - `nn.BCEWithLogitsLoss`: binary classification on logits (numerically stable). Prefer this over `BCELoss` on sigmoid outputs.
  - `nn.CrossEntropyLoss`: multi-class on logits (applies log-softmax internally). Targets are class indices.
  - `nn.NLLLoss`: expects log-probabilities.
- **Utilities:** `random_split`, `clip_grad_norm_`, `nn.init`, `torch.save`/`torch.load`, `DataLoader` options, `torch.no_grad`, `torch.inference_mode`.
- **Profiling layers:** forward hooks for timing, and `torch.profiler` for CPU and memory breakdowns.
- **MACs and FLOPs:** a multiply-accumulate (MAC) is one multiply plus one add. FLOPs ≈ 2 × MACs for dense layers.
  - Linear (`in → out`) per sample: MACs = `in × out`.
  - Conv2d per sample: MACs = `C_out × H_out × W_out × (C_in / groups) × K_h × K_w`.
- **Memory:** parameters use `numel × element_size` bytes (float32 = 4 bytes). Activations saved for backward dominate training memory for deep nets.

### Code examples

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

a = torch.tensor([[0., 0.], [1., 1.]])
b = torch.tensor([[1., 0.], [0., 1.]])
print(torch.cdist(a, b))                        # pairwise L2 distances
print(F.cosine_similarity(a[1:], b[:1], dim=1)) # tensor([0.7071])
print(F.pairwise_distance(a, b))                # elementwise L2 of row pairs

logits = torch.tensor([[2.0, -1.0], [0.3, 0.1]])
targets = torch.tensor([0, 1])
print(nn.CrossEntropyLoss()(logits, targets).item())
print(F.nll_loss(F.log_softmax(logits, dim=1), targets).item())   # same value

bin_logits = torch.tensor([0.5, -2.0])
bin_targets = torch.tensor([1.0, 0.0])
print(nn.BCEWithLogitsLoss()(bin_logits, bin_targets).item())
print(nn.MSELoss()(torch.tensor([2.0]), torch.tensor([1.0])).item())   # 1.0

from torch.utils.data import random_split, TensorDataset
ds = TensorDataset(torch.arange(10))
train, val = random_split(ds, [8, 2], generator=torch.Generator().manual_seed(1))
print(len(train), len(val))

lin = nn.Linear(4, 2)
nn.init.kaiming_uniform_(lin.weight, nonlinearity="relu")
nn.init.zeros_(lin.bias)
loss = lin(torch.rand(3, 4)).sum()
loss.backward()
total_norm = nn.utils.clip_grad_norm_(lin.parameters(), max_norm=1.0)
print(float(total_norm) >= 0)

# Forward-hook timing per layer
import time
timings = {}
def timed(name):
    def pre(m, inp):
        m._t0 = time.perf_counter()
    def post(m, inp, out):
        timings[name] = time.perf_counter() - m._t0
    return pre, post
model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
for i, layer in enumerate(model):
    pre, post = timed(f"{i}:{layer.__class__.__name__}")
    layer.register_forward_pre_hook(pre)
    layer.register_forward_hook(post)
model(torch.rand(32, 64))
print(sorted(timings))

# torch.profiler for operator-level breakdown
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU]) as prof:
    model(torch.rand(32, 64))
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=3))

# MACs and parameter memory
def count_macs(module, x):
    macs = 0
    def hook(m, inp, out):
        nonlocal macs
        if isinstance(m, nn.Linear):
            macs += m.in_features * m.out_features * (inp[0].numel() // inp[0].shape[-1])
        elif isinstance(m, nn.Conv2d):
            macs += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
    handles = [mod.register_forward_hook(hook) for mod in module.modules()]
    module(x)
    for h in handles:
        h.remove()
    return macs

net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 32 * 32, 10))
print("MACs:", count_macs(net, torch.rand(1, 3, 32, 32)))
# conv: 8*32*32*3*3*3 = 221184 ; linear: 8192*10 = 81920 ; total 303104

param_bytes = sum(p.numel() * p.element_size() for p in net.parameters())
print("param MB:", round(param_bytes / 1e6, 3))
```

### Exercises

**P2-L13-E1. Verify the Conv2d MAC formula** against the hook counter above for a conv with `C_in=4, C_out=6, K=3, stride=2, padding=1` on a `(2, 4, 16, 16)` input.

<details><summary>Solution</summary>

```python
import torch
import torch.nn as nn

conv = nn.Conv2d(4, 6, kernel_size=3, stride=2, padding=1)
x = torch.rand(2, 4, 16, 16)
out = conv(x)                                  # (2, 6, 8, 8)
# Formula per sample: C_out * H_out * W_out * C_in * K * K
per_sample = 6 * 8 * 8 * 4 * 3 * 3
total = per_sample * x.shape[0]
print(out.shape, per_sample, total)            # torch.Size([2, 6, 8, 8]) 6912 13824
```
Check: output size = floor((16 + 2*1 − 3)/2) + 1 = 8. The formula counts MACs, so FLOPs ≈ 2 × MACs.
</details>

**P2-L13-E2. Choose the correct loss.** For each case, name the loss and the expected input form:
(a) binary fraud flag with raw model output; (b) 5-class attack family; (c) predicted probabilities from a softmax head, 5 classes.

<details><summary>Solution</summary>

- (a) `nn.BCEWithLogitsLoss`, input raw logits, target float 0/1 of the same shape.
- (b) `nn.CrossEntropyLoss`, input raw logits `(N, 5)`, target class indices `(N,)` of dtype long.
- (c) `nn.NLLLoss` on `log(probabilities)`, or `F.kl_div`/`CrossEntropyLoss` on logits. Applying `CrossEntropyLoss` to probabilities double-applies softmax, which is a common bug.
</details>

**P2-L13-E3. Estimate training memory** for a model with 10 million float32 parameters and a batch whose saved activations total 200 MB. Give the parameters, gradients, and Adam state sizes.

<details><summary>Solution</summary>

```python
params = 10_000_000
bytes_per = 4                       # float32
weights = params * bytes_per        # 40 MB
grads = params * bytes_per          # 40 MB
adam_state = 2 * params * bytes_per # Adam keeps m and v: 80 MB
activations = 200e6                 # 200 MB
total_mb = (weights + grads + adam_state + activations) / 1e6
print(total_mb)                     # 360.0 MB
```
Talk track: activations scale with batch size and depth, often dominating. Gradient checkpointing (Part 4) trades compute for activation memory.
</details>

### Interview Q&A

**Q1. Why `BCEWithLogitsLoss` instead of sigmoid then `BCELoss`?**
It fuses sigmoid and log into one stable operation. Sigmoid followed by log can produce `log(0)` and NaN.

**Q2. `CrossEntropyLoss` input and target shapes?**
Input `(N, C)` raw logits. Target `(N,)` of class indices (long). Not one-hot.

**Q3. What is `cdist` used for in security or search?**
Nearest-neighbor matching of embeddings, such as comparing a new host's behavior vector against known profiles.

**Q4. How many FLOPs is a Linear layer?**
About `2 × in × out` per sample (multiply and add per weight).

**Q5. Why does `clip_grad_norm_` matter?**
It limits the global gradient norm to prevent exploding gradients, common in recurrent nets and unstable training.

**Q6. What does a profiler tell you that a stopwatch does not?**
Which operators dominate CPU time and memory, and whether time is spent in data loading, compute, or synchronization.

**Q7. Which costs more memory during training: parameters or activations?**
Depends on the model and batch size. Deep nets with large batches are usually activation-dominated.

---

## Summary Checklist (Part 3)

- [ ] Tensor rank, shapes, axes, `view` vs `reshape`, permute, broadcasting, NumPy interop
- [ ] Dataset, DataLoader, `forward`, the full training and validation loop, checkpoints
- [ ] `nn.Module` containers (`Sequential`, `ModuleList`, `ModuleDict`), common layers, activations, buffers
- [ ] PyTorch internals: storage and strides, C++ dispatch, GIL release, module call path
- [ ] Distances, the right loss for each output type, hooks, profiler
- [ ] MAC and FLOP formulas for Linear and Conv2d, memory estimate for training
