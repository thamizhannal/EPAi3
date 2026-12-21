# Python Phase 2: OOP & PyTorch, Part 4 of 4
## PyTorch Advanced I (Convolution internals, Autograd, Dynamic graphs), Advanced II (Optimizers, Custom DataLoaders, TensorBoard, Memory, Half precision), Advanced III (Losses for detection and embeddings), ONNX deployment

Parts: **Part 1** (Lectures 1–5) · **Part 2** (Lectures 6–9) · **Part 3** (Lectures 10–13) · **Part 4** (this file, Lectures 14–16 and deployment)

Scope notes:
- **Kept:** convolution, autograd, dynamic graphs, optimizers, custom data loading, memory and mixed precision, focal, triplet, KL, embeddings, IoU, Dice, and ONNX (your resume lists it).
- **Briefly noted, not expanded:** GAN losses, perceptual loss, and CTC. They are outside your resume's detection and LLM work, so they only get a one-paragraph summary at the end.
- **Not executed here:** the PyTorch code in this file was checked by reading, because the PyTorch wheel can't be installed in the sandbox. Run it once in your `.venv` before the interview.

---

## Lecture 14. PyTorch Advanced I

### 14.1 Convolution algorithm implementation

**Key concepts**
- A 2D convolution slides a kernel `K × K` over the input and computes a dot product at each position.
- **Output size:** `H_out = floor((H + 2P − K) / S) + 1`.
- **Naive loops** are clear but slow. The same result can be computed as a **matrix multiplication** using **im2col** (`F.unfold`), which is how many libraries are built.
- **Cross-correlation vs convolution:** deep learning libraries use cross-correlation (no kernel flip). The result is identical for learned weights.

### 14.1 Code examples

```python
import torch
import torch.nn.functional as F

def conv2d_naive(x, w, stride=1, padding=0):
    """x: (N, C, H, W), w: (O, C, K, K). Reference implementation."""
    N, C, H, W = x.shape
    O, _, K, _ = w.shape
    xp = F.pad(x, (padding, padding, padding, padding))
    Ho = (H + 2 * padding - K) // stride + 1
    Wo = (W + 2 * padding - K) // stride + 1
    out = torch.zeros(N, O, Ho, Wo)
    for n in range(N):
        for o in range(O):
            for i in range(Ho):
                for j in range(Wo):
                    patch = xp[n, :, i * stride:i * stride + K, j * stride:j * stride + K]
                    out[n, o, i, j] = (patch * w[o]).sum()
    return out

def conv2d_unfold(x, w, stride=1, padding=0):
    """im2col: turn patches into columns, then one matmul."""
    N, C, H, W = x.shape
    O, _, K, _ = w.shape
    Ho = (H + 2 * padding - K) // stride + 1
    Wo = (W + 2 * padding - K) // stride + 1
    cols = F.unfold(x, kernel_size=K, padding=padding, stride=stride)  # (N, C*K*K, L)
    out = w.view(O, -1) @ cols                                          # (N, O, L)
    return out.view(N, O, Ho, Wo)

torch.manual_seed(0)
x = torch.rand(2, 3, 8, 8)
w = torch.rand(4, 3, 3, 3)
ref = F.conv2d(x, w, stride=2, padding=1)
print(torch.allclose(conv2d_naive(x, w, 2, 1), ref, atol=1e-5))    # True
print(torch.allclose(conv2d_unfold(x, w, 2, 1), ref, atol=1e-5))   # True
```

### 14.2 Autograd mechanics

**Key concepts**
- Operations on tensors with `requires_grad=True` build a **graph**. Each result has a `grad_fn` pointing to the operation that produced it.
- `loss.backward()` walks the graph in reverse and accumulates gradients into `.grad` of leaf tensors.
- **Leaf tensors** are created by the user (parameters, inputs with `requires_grad=True`). Non-leaf tensors do not keep `.grad` by default.
- **Accumulation:** `.grad` adds up across backward calls. Zero it with `optimizer.zero_grad()` or `x.grad = None`.
- **`retain_graph=True`** keeps the graph for a second backward pass. Rarely needed.
- **`detach()`** cuts a tensor from the graph. **`torch.no_grad()`** disables graph building in a block.
- **Custom backward:** subclass `torch.autograd.Function` and implement `forward(ctx, ...)` and `backward(ctx, grad_out)`.
- **Gradient checks:** `torch.autograd.gradcheck` compares analytic gradients with finite differences. Use `float64`.

### 14.2 Code examples

```python
import torch

x = torch.tensor([2.0, 3.0], requires_grad=True)
y = (x ** 2).sum()
print(y.grad_fn is not None, x.is_leaf, y.is_leaf)    # True True False
y.backward()
print(x.grad)                                         # tensor([4., 6.])

y2 = (x * 3).sum()
y2.backward()
print(x.grad)                                         # tensor([7., 9.]) accumulated
x.grad = None                                         # reset

with torch.no_grad():
    z = x * 10
print(z.requires_grad)                                # False

d = (x * 2).detach()
print(d.requires_grad)                                # False

class Square(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp):
        ctx.save_for_backward(inp)
        return inp * inp
    @staticmethod
    def backward(ctx, grad_out):
        (inp,) = ctx.saved_tensors
        return 2 * inp * grad_out

xs = torch.tensor([1.0, 4.0], dtype=torch.double, requires_grad=True)
print(torch.autograd.gradcheck(Square.apply, (xs,)))  # True

# Retain graph for two backward passes
a = torch.tensor(3.0, requires_grad=True)
out = a * a
out.backward(retain_graph=True)
out.backward()
print(a.grad)                                          # tensor(12.)
```

### 14.3 Dynamic computation graph

**Key concepts**
- PyTorch builds the graph **on the fly** as Python runs (define-by-run). Control flow (`if`, `for`, recursion) changes the graph per input.
- Advantages: easy debugging with normal Python tools, flexible models (variable length, tree-structured inputs).
- Trade-off: Python overhead per op. `torch.compile` (PyTorch 2.x) captures and optimizes graphs for speed while keeping the same code.

### 14.3 Code example

```python
import torch
import torch.nn as nn

class Adaptive(nn.Module):
    """Number of loop iterations depends on the input: the graph changes per call."""
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4)
    def forward(self, x, steps):
        for _ in range(steps):
            x = torch.tanh(self.lin(x))
        return x

m = Adaptive()
print(m(torch.rand(2, 4), steps=1).shape, m(torch.rand(2, 4), steps=5).shape)
# torch.compile(m) would optimize the static parts; control flow is handled with guards.
```

### Exercises (Lecture 14)

**P2-L14-E1. Verify your own Conv2d with gradients.** Use `conv2d_unfold` and check `gradcheck` on the weight in `float64`.

<details><summary>Solution</summary>

```python
import torch
import torch.nn.functional as F

def conv2d_unfold(x, w, stride=1, padding=0):
    N, C, H, W = x.shape
    O, _, K, _ = w.shape
    Ho = (H + 2 * padding - K) // stride + 1
    Wo = (W + 2 * padding - K) // stride + 1
    cols = F.unfold(x, kernel_size=K, padding=padding, stride=stride)
    return (w.view(O, -1) @ cols).view(N, O, Ho, Wo)

x = torch.rand(1, 2, 5, 5, dtype=torch.double)
w = torch.rand(3, 2, 3, 3, dtype=torch.double, requires_grad=True)
print(torch.autograd.gradcheck(lambda ww: conv2d_unfold(x, ww, 1, 1), (w,)))   # True
```
</details>

**P2-L14-E2. Explain the accumulation bug** and fix it.

```python
w = torch.ones(2, requires_grad=True)
for _ in range(2):
    loss = (w * 3).sum()
    loss.backward()
print(w.grad)   # what?
```

<details><summary>Solution</summary>

The output is `tensor([6., 6.])`, because gradients accumulate: 3 from each backward. In training loops, call `optimizer.zero_grad()` (or set `w.grad = None`) before each backward. The first iteration gives 3, the second 6 without zeroing.
</details>

**P2-L14-E3. Write a custom `ReLU` with a straight-through estimator** for quantization-aware training, and verify the forward and backward behavior.

<details><summary>Solution</summary>

```python
import torch

class StraightThroughRelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clamp(min=0)
    @staticmethod
    def backward(ctx, grad_out):
        return grad_out                      # pass gradient through as if identity

x = torch.tensor([-1.0, 2.0], requires_grad=True)
y = StraightThroughRelu.apply(x)
y.sum().backward()
print(y.detach(), x.grad)                    # tensor([0., 2.]) tensor([1., 1.])
```
</details>

### Interview Q&A (Lecture 14)

**Q1. What is a leaf tensor?**
A tensor created by the user (not the result of an operation on tensors requiring grad). Only leaves keep `.grad` by default.

**Q2. Why does `backward()` need a scalar loss?**
Gradients are defined for scalars. For non-scalars, pass a `gradient` argument (the vector for the chain rule).

**Q3. `detach()` vs `torch.no_grad()`?**
`detach()` returns a tensor cut from the graph. `no_grad()` disables graph construction for all operations inside its block.

**Q4. What is `retain_graph` for?**
Keeping the graph's saved intermediate values for a second backward. Otherwise PyTorch frees them after the first.

**Q5. What is a dynamic graph and why does it matter?**
The graph is rebuilt on each forward pass, so Python control flow can change per input. Easy to debug, with some Python overhead.

**Q6. How do you verify a custom backward?**
`torch.autograd.gradcheck` in `float64`, which compares analytic and numeric derivatives.

**Q7. How do you implement a non-differentiable operation with a surrogate gradient?**
Custom `autograd.Function` with a straight-through or surrogate backward (used in quantization and spiking networks).

---

## Lecture 15. PyTorch Advanced II

### 15.1 Optimizers and schedulers

**Key concepts**
- **SGD** with momentum: `momentum=0.9` accumulates past gradients. Often generalizes well with a tuned schedule.
- **Adam:** per-parameter adaptive step size using first and second moments.
- **AdamW:** Adam with decoupled weight decay. Preferred for transformers and most modern models.
- **Learning rate schedulers:** `StepLR`, `CosineAnnealingLR`, `OneCycleLR` (warmup plus decay). Call `scheduler.step()` at the right frequency (per epoch or per batch).
- **Param groups:** different learning rates for different layers, such as a lower rate for pretrained backbones.

### 15.1 Code examples

```python
import torch
import torch.nn as nn

model = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2))
backbone, head = model[0], model[2]

opt = torch.optim.AdamW([
    {"params": backbone.parameters(), "lr": 1e-4},   # slower for pretrained part
    {"params": head.parameters(), "lr": 1e-3},
], weight_decay=1e-2)

sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
for epoch in range(10):
    # in a real loop: zero_grad, forward, loss, backward, then opt.step()
    sched.step()                      # once per epoch
print(opt.param_groups[0]["lr"] < 1e-4)   # True: the backbone lr decayed toward 0

sgd = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, nesterov=True)
print(sgd.defaults["momentum"])                       # 0.9
```

### 15.2 Custom data loading

**Key concepts**
- **Map-style Dataset** (`__len__`, `__getitem__`): random access, shuffle-friendly.
- **IterableDataset** (`__iter__`): streams data such as logs or sockets. Handle worker sharding yourself with `torch.utils.data.get_worker_info()`.
- **Samplers:** `WeightedRandomSampler` oversamples rare classes. Essential for attack data with heavy imbalance.
- **Collate:** custom `collate_fn` for variable-size inputs (see Part 3).

### 15.2 Code examples

```python
import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset, WeightedRandomSampler, get_worker_info

class Imbalanced(Dataset):
    def __init__(self):
        self.x = torch.randn(1000, 5)
        self.y = (torch.rand(1000) < 0.03).long()        # ~3% attacks
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.x[i], self.y[i]

ds = Imbalanced()
class_counts = torch.bincount(ds.y).float()
weights = (1.0 / class_counts)[ds.y]                       # per-sample weight
sampler = WeightedRandomSampler(weights, num_samples=len(ds), replacement=True)
dl = DataLoader(ds, batch_size=64, sampler=sampler)
xb, yb = next(iter(dl))
print(yb.float().mean().item())                            # close to 0.5 after balancing

class LogStream(IterableDataset):
    """Yields parsed lines; shards work across DataLoader workers."""
    def __init__(self, lines):
        self.lines = lines
    def __iter__(self):
        info = get_worker_info()
        start, step = (0, 1) if info is None else (info.id, info.num_workers)
        for i in range(start, len(self.lines), step):
            yield float(len(self.lines[i]))

stream = DataLoader(LogStream(["a", "bb", "ccc", "dddd"]), batch_size=2)
print([b.tolist() for b in stream])                         # [[1.0, 2.0], [3.0, 4.0]]
```

### 15.3 TensorBoard integration

Requires `pip install tensorboard`. Launch with `tensorboard --logdir runs`.

```python
# from torch.utils.tensorboard import SummaryWriter   # uncomment after installing tensorboard
# writer = SummaryWriter("runs/detector")
# for step in range(100):
#     writer.add_scalar("train/loss", loss_value, step)
#     writer.add_histogram("weights/lin1", model[0].weight, step)
# writer.add_hparams({"lr": 1e-3, "bs": 64}, {"hparam/acc": 0.91})
# writer.close()
```

Talk track: log loss, learning rate, gradient norms, and per-class metrics. Log histograms of weights to catch dead or exploding layers.

### 15.4 Memory management

**Key concepts**
- Training memory = parameters + gradients + optimizer state + saved activations (Part 3).
- **Reduce activations:** smaller batch, **gradient checkpointing** (`torch.utils.checkpoint.checkpoint`) recomputes activations during backward.
- **Avoid holding tensors:** store `loss.item()` for logs, not the loss tensor (which keeps the graph alive).
- **Inference:** `torch.inference_mode()` or `no_grad()`.
- **In-place ops** (`x.add_()`) save memory but can break autograd when a saved tensor is modified. Use with care.
- **GPU-specific:** `torch.cuda.empty_cache()` returns cached blocks to the driver, and `torch.cuda.max_memory_allocated()` reports peak use. These are no-ops or unavailable on CPU.

### 15.4 Code examples

```python
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

block = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
x = torch.rand(32, 256, requires_grad=True)

y = checkpoint(block, x, use_reentrant=False)   # activations recomputed in backward
y.sum().backward()
print(x.grad.shape)                              # (32, 256)

losses = []
total = 0.0
for _ in range(3):
    loss = block(torch.rand(32, 256)).pow(2).mean()
    losses.append(loss.item())                   # store float, not the graph-bearing tensor
    total += loss.item()
print(len(losses), round(total, 3) > 0)

with torch.inference_mode():
    out = block(torch.rand(4, 256))
print(out.requires_grad)                         # False

def param_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())
print(param_bytes(block) / 1e6, "MB")
```

### 15.5 Half precision training

**Key concepts**
- **float16 (fp16):** half the memory and faster on GPUs with tensor cores. Small range, so gradients can underflow. Needs **loss scaling** (`GradScaler`) on CUDA.
- **bfloat16 (bf16):** same range as fp32, less precision. Usually no scaler needed. Supported on modern CPUs and GPUs.
- **Autocast:** runs eligible ops in lower precision automatically inside a `torch.autocast(...)` block. Master weights stay in fp32.
- **Pattern on GPU:** `scaler = torch.cuda.amp.GradScaler()`, then `with torch.autocast("cuda", dtype=torch.float16):` forward, `scaler.scale(loss).backward()`, `scaler.step(opt)`, `scaler.update()`.

### 15.5 Code example (CPU bfloat16, runs anywhere)

```python
import torch
import torch.nn as nn

model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 2))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
x, y = torch.rand(64, 16), torch.randint(0, 2, (64,))

for _ in range(3):
    opt.zero_grad()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits = model(x)
        loss = nn.functional.cross_entropy(logits.float(), y)   # compute loss in fp32
    loss.backward()
    opt.step()
print(logits.dtype)     # torch.bfloat16 inside autocast (weights stay float32)
print(next(model.parameters()).dtype)    # torch.float32
```

### Exercises (Lecture 15)

**P2-L15-E1. Oversample the minority class** with `WeightedRandomSampler` and report the class balance of one epoch.

<details><summary>Solution</summary>

```python
import torch
from torch.utils.data import WeightedRandomSampler

y = torch.tensor([0] * 950 + [1] * 50)
counts = torch.bincount(y).float()
w = (1.0 / counts)[y]
sampler = WeightedRandomSampler(w, num_samples=len(y), replacement=True)
drawn = y[torch.tensor(list(sampler))]
print(drawn.float().mean().item())   # about 0.5
```
</details>

**P2-L15-E2. Compare optimizer state sizes.** For a model with `N` parameters, how many extra floats does each optimizer store? (SGD without momentum, SGD with momentum, Adam, AdamW.)

<details><summary>Solution</summary>

- SGD (no momentum): 0 extra per parameter.
- SGD with momentum: 1 (the velocity buffer).
- Adam and AdamW: 2 (first and second moment estimates), plus a step counter per parameter group.

So Adam needs about 3N floats in total for optimizer-related memory (weights, plus two state buffers), before gradients.
</details>

**P2-L15-E3. Show that storing the loss tensor keeps the graph alive.** Explain why `history.append(loss)` grows memory and fix it.

<details><summary>Solution</summary>

```python
import torch
import torch.nn as nn

model = nn.Linear(100, 100)
history = []
for _ in range(3):
    loss = model(torch.rand(64, 100)).pow(2).mean()
    history.append(loss)            # keeps each graph alive: memory grows
# Fix:
history = []
for _ in range(3):
    loss = model(torch.rand(64, 100)).pow(2).mean()
    history.append(loss.item())     # plain float, graph freed
print(len(history), type(history[0]).__name__)   # 3 float
```
</details>

### Interview Q&A (Lecture 15)

**Q1. AdamW vs Adam?**
AdamW applies weight decay directly to the weights, not through the adaptive gradient. Better regularization behavior, standard for transformers.

**Q2. When would you use a cosine schedule?**
Long training runs where smooth decay to a small learning rate helps convergence. Pair with warmup for transformers.

**Q3. How do you handle a 3% positive class in training?**
Weighted sampler or class-weighted loss, a focal loss (Lecture 16), and threshold tuning on validation data.

**Q4. What is `IterableDataset` and when is it needed?**
A dataset defined by iteration rather than indexing, for streams and logs. It must shard by worker to avoid duplicate samples.

**Q5. What does gradient checkpointing trade?**
Compute for memory. Activations are recomputed in the backward pass instead of stored.

**Q6. fp16 vs bf16 and why loss scaling?**
fp16 has a small exponent range, so small gradients underflow to zero. Loss scaling multiplies the loss so gradients stay representable. bf16 has the fp32 exponent range, so it usually doesn't need scaling.

**Q7. What does `autocast` keep in fp32?**
The master weights, and ops that need precision such as some reductions and losses.

**Q8. How would you detect a memory leak in a training loop?**
Watch allocated memory per epoch (`torch.cuda.memory_allocated` on GPU, process RSS on CPU). Growth usually comes from storing tensors with graphs, as in the exercise above.

---

## Lecture 16. PyTorch Advanced III: Losses for Detection, Embeddings, and Similarity

These are the losses most relevant to your work on rare-event detection, similarity, and embeddings.

### 16.1 Focal loss (rare attacks)

**Idea:** cross-entropy with `(1 − p_t)^γ` weighting. Easy, well-classified examples contribute less, so training focuses on hard, rare positives.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha                       # optional tensor of per-class weights

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")   # -log p_t
        pt = torch.exp(-ce)                                       # p_t
        loss = (1 - pt) ** self.gamma * ce
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()

torch.manual_seed(0)
logits = torch.tensor([[3.0, -1.0], [0.2, 0.1], [-2.0, 2.0]])
targets = torch.tensor([0, 0, 1])
print(FocalLoss(gamma=0)(logits, targets).item(),        # equals cross entropy
      nn.CrossEntropyLoss()(logits, targets).item())
print(FocalLoss(gamma=2.0)(logits, targets).item())      # smaller, easy example down-weighted
```

Check: with `gamma=0` the focal loss equals cross-entropy. This is a good sanity test to mention in interviews.

### 16.2 Triplet loss (similarity and embeddings)

**Idea:** make the anchor closer to a positive than to a negative by at least a margin.

```python
import torch
import torch.nn as nn

triplet = nn.TripletMarginLoss(margin=1.0, p=2)
anchor = torch.tensor([[0.0, 0.0]], requires_grad=True)
positive = torch.tensor([[0.1, 0.0]])
negative = torch.tensor([[2.0, 0.0]])
loss = triplet(anchor, positive, negative)
print(loss.item())                    # 0.0 : negative is already far enough
loss2 = triplet(anchor, negative, positive)   # swap roles: violated, positive loss
print(loss2.item() > 0)               # True
```

Security use: embed host or process behavior, then keep the same host's behaviors close and different hosts far apart. Mining hard negatives matters, because random negatives are too easy.

### 16.3 KL divergence (distribution matching)

**Idea:** `KL(p || q)` measures how far distribution `q` is from `p`. Use with log-probabilities as the input.

```python
import torch
import torch.nn.functional as F

p = torch.tensor([[0.7, 0.2, 0.1]])                # target distribution
logits = torch.tensor([[1.0, 0.5, 0.0]])
log_q = F.log_softmax(logits, dim=1)              # model's log-probabilities

kl = F.kl_div(log_q, p, reduction="batchmean")    # input = log q, target = p
manual = (p * (p.log() - log_q)).sum(dim=1).mean()
print(round(kl.item(), 6), round(manual.item(), 6))   # equal
```

Common uses: knowledge distillation (matching a teacher's soft outputs), variational models, and calibration against soft labels.

### 16.4 Embeddings

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

vocab = {"<unk>": 0, "dns": 1, "http": 2, "smb": 3}
emb = nn.Embedding(len(vocab), 4, padding_idx=0)     # index 0 stays zero
ids = torch.tensor([1, 2, 3])
vecs = emb(ids)                                      # (3, 4)
print(vecs.shape)
sim = F.cosine_similarity(vecs[0:1], vecs[1:2])      # similarity between dns and http
print(sim.shape)                                     # torch.Size([1])
```

Note on Hugging Face: pretrained encoders produce contextual embeddings. Use `AutoModel`, take the pooled output or mean of token states, then apply the same similarity and triplet ideas. This is the same pattern as your GenAI retrieval work.

### 16.5 IoU (Jaccard) and Dice losses (overlap-based)

Both measure overlap between a predicted mask and a target. Useful when positives are small regions, for example in packet-level or image-based detection.

```python
import torch

def soft_iou_loss(probs, targets, eps=1e-6):
    probs = probs.flatten(1)
    targets = targets.flatten(1).float()
    inter = (probs * targets).sum(1)
    union = probs.sum(1) + targets.sum(1) - inter
    return (1 - (inter + eps) / (union + eps)).mean()

def dice_loss(probs, targets, eps=1e-6):
    probs = probs.flatten(1)
    targets = targets.flatten(1).float()
    inter = (probs * targets).sum(1)
    return (1 - (2 * inter + eps) / (probs.sum(1) + targets.sum(1) + eps)).mean()

p = torch.tensor([[0.9, 0.9, 0.1, 0.1]])
t = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
print(round(soft_iou_loss(p, t).item(), 3), round(dice_loss(p, t).item(), 3))
# both near 0.1 for a good match
```

### 16.6 Brief notes on losses outside this scope

- **GAN losses** (adversarial BCE, Wasserstein, hinge): train a generator against a discriminator. Not used in your detection or LLM work, so skip unless the role mentions synthetic data generation.
- **Perceptual loss:** compares feature maps of a pretrained network. Relevant to image super-resolution and style transfer.
- **CTC loss:** aligns unsegmented sequences (speech, handwriting). Relevant if you add speech or OCR; your resume's translation work uses text, not CTC.

### Exercises (Lecture 16)

**P2-L16-E1. Show that focal loss with `gamma=0` equals cross-entropy, and that a confident correct example is down-weighted by `gamma=2`.** Compute both losses on a confident and an uncertain example.

<details><summary>Solution</summary>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

logits = torch.tensor([[5.0, -5.0], [0.1, 0.0]])   # confident-correct, uncertain
targets = torch.tensor([0, 0])
ce_each = F.cross_entropy(logits, targets, reduction="none")
focal = (1 - torch.exp(-ce_each)) ** 2 * ce_each
print(ce_each.tolist())   # [~0.00001, ~0.69]
print(focal.tolist())     # easy example shrinks by orders of magnitude
```
</details>

**P2-L16-E2. Build a hard-negative triplet batch.** Given embeddings for hosts and labels, for each anchor choose the hardest positive (farthest same-label) and hardest negative (closest different-label), then apply `TripletMarginLoss`.

<details><summary>Solution</summary>

```python
import torch
import torch.nn as nn

def batch_hard_triplet(emb, labels, margin=0.5):
    d = torch.cdist(emb, emb)                             # (N, N) pairwise distances
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool)
    pos_mask = same & ~eye
    neg_mask = ~same
    hardest_pos = torch.where(pos_mask, d, torch.full_like(d, -1.0)).max(dim=1).values
    hardest_neg = torch.where(neg_mask, d, torch.full_like(d, 1e9)).min(dim=1).values
    return torch.clamp(hardest_pos - hardest_neg + margin, min=0).mean()

torch.manual_seed(0)
emb = torch.rand(6, 4)
labels = torch.tensor([0, 0, 1, 1, 2, 2])
print(batch_hard_triplet(emb, labels).item() >= 0)   # True
```
Note: rows with no positives would produce a -1 distance and inflate the result. Real code masks those anchors out.
</details>

**P2-L16-E3. Make Dice loss robust to an all-negative batch.** Explain why the `eps` term matters.

<details><summary>Solution</summary>

With no positives in the target, the intersection is 0 and the denominator can also be 0 if the prediction is zero. The `eps` term keeps the ratio defined:

```python
import torch

def dice_loss(probs, targets, eps=1e-6):
    inter = (probs * targets).flatten(1).sum(1)
    denom = probs.flatten(1).sum(1) + targets.flatten(1).sum(1)
    return (1 - (2 * inter + eps) / (denom + eps)).mean()

print(dice_loss(torch.zeros(2, 4), torch.zeros(2, 4)).item())   # 0.0, not NaN
```
</details>

### Interview Q&A (Lecture 16)

**Q1. Why does focal loss help with rare attacks?**
It down-weights well-classified examples by `(1 − p_t)^γ`, so the many easy benign samples stop dominating the gradient.

**Q2. What does `gamma=0` give?**
Plain cross-entropy. A good sanity test for the implementation.

**Q3. Why do triplet losses need hard negatives?**
Random negatives are usually easy and give zero loss, so the model stops learning. Hard or semi-hard mining keeps the signal strong.

**Q4. What input does `F.kl_div` expect?**
Log-probabilities as the first argument and probabilities as the target. Reversing them is a common bug.

**Q5. IoU vs Dice?**
Both measure overlap. Dice weights the intersection more heavily relative to the union, and it is often smoother for small regions.

**Q6. Why are embeddings useful for security?**
They turn sparse categorical or behavioral data into dense vectors where similar behaviors are close, enabling clustering and nearest-neighbor matching.

**Q7. What is a common failure mode of similarity losses?**
Collapse: all embeddings become identical, giving zero loss for trivially satisfied margins. Hard mining and normalization help.

---

## Deployment: Exporting to ONNX

Your resume lists ONNX, so expect questions about exporting a trained model for an inference engine or NGFW-style deployment.

### Key concepts
- **ONNX** (Open Neural Network Exchange) is a portable graph format. Run it with ONNX Runtime, TensorRT, or OpenVINO.
- **Export** traces the model with a dummy input (`torch.onnx.export`). Control-flow that depends on input values needs care.
- **Dynamic axes** let the batch size vary at inference time.
- **Verify parity:** compare PyTorch and ONNX outputs on the same inputs before deployment.
- **Opset version:** pin it. Newer opsets support more operators.

### Code example

```python
import torch
import torch.nn as nn
import numpy as np

model = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 2))
model.eval()
dummy = torch.randn(1, 12)

torch.onnx.export(
    model, dummy, "detector.onnx",
    input_names=["features"], output_names=["logits"],
    dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
)

# Parity check (requires: pip install onnxruntime)
# import onnxruntime as ort
# sess = ort.InferenceSession("detector.onnx", providers=["CPUExecutionProvider"])
# x = np.random.rand(5, 12).astype(np.float32)
# onnx_out = sess.run(None, {"features": x})[0]
# with torch.no_grad():
#     torch_out = model(torch.from_numpy(x)).numpy()
# print(np.allclose(onnx_out, torch_out, atol=1e-5))
```

### Exercises (Deployment)

**P2-D-E1. Explain why you must call `model.eval()` before export.**

<details><summary>Solution</summary>

Dropout and BatchNorm behave differently in training mode. Exporting in train mode bakes training behavior into the graph (random dropout, batch statistics), so inference outputs would be wrong or non-deterministic.
</details>

**P2-D-E2. Predict what happens if you export with a fixed batch size and then run a batch of 5.** Explain the fix.

<details><summary>Solution</summary>

Without `dynamic_axes`, the exported graph expects the traced batch size (1), so a batch of 5 fails at runtime with a shape error. Fix by declaring the batch axis dynamic, as in the example above.
</details>

### Interview Q&A (Deployment)

**Q1. What is ONNX and why use it?**
A portable model format decoupling training framework from inference engine. Enables optimized runtimes and cross-language serving.

**Q2. Tracing vs scripting for export?**
Tracing records one execution with a dummy input, so Python control flow that depends on data is frozen. Scripting (TorchScript) preserves control flow but needs supported Python.

**Q3. How do you verify an exported model?**
Compare outputs on identical inputs within a tolerance (`np.allclose`), and benchmark latency at the batch size you will serve.

**Q4. What are dynamic axes?**
Dimensions in the exported graph that can change at runtime, such as batch size or sequence length.

**Q5. Common export failures?**
Unsupported operators for the chosen opset, data-dependent control flow, in-place ops on inputs, and training-mode layers.

---

## Summary Checklist (Part 4)

- [ ] Convolution output size, naive vs im2col, verify with `F.conv2d`
- [ ] Autograd: leaf tensors, `grad_fn`, accumulation, `detach`, `no_grad`, custom `Function`, `gradcheck`
- [ ] Dynamic graphs and what `torch.compile` changes
- [ ] Optimizers (SGD momentum, Adam vs AdamW), schedulers, param groups
- [ ] Weighted sampling, IterableDataset with worker sharding, TensorBoard logging
- [ ] Memory: storing `.item()` vs tensors, checkpointing, inference mode
- [ ] Mixed precision: fp16 vs bf16, autocast, GradScaler
- [ ] Losses: focal (with `gamma=0` check), triplet with hard negatives, KL with log inputs, embeddings, IoU and Dice
- [ ] ONNX export: `eval()`, dynamic axes, parity check, opset

---

## Consolidated Interview Drill (across Phase 2)

1. Write a `Dataset` for flow records with a `collate_fn`, and explain the shapes at each step.
2. Implement a custom `nn.Module` with registered sub-layers, and show `named_parameters()`.
3. Write a training loop with validation, early stopping, and a checkpoint, from memory.
4. Explain the difference between `detach`, `no_grad`, and `inference_mode`.
5. Compute MACs and parameter memory for a small CNN on paper, then check with a hook.
6. Implement focal loss and verify it reduces to cross-entropy at `gamma=0`.
7. Explain how you would deploy a detector to an edge device: export, quantize or use bf16, verify parity, measure latency.
8. Describe a `dataclass` you would use for a flow record and why it is immutable (`frozen=True`).
