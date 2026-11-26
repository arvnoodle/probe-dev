# probe-inspect

A one-call inspection print for ML research. See tensor shapes, dtypes, stats, NaN warnings, and your exact location — without writing a single f-string.

Built for researchers who just want to check what's happening at line 3432 of their transformer.

## Install

```bash
pip install probe-inspect
```

## Quick Start

```python
from probe_inspect import pb    # short and sweet
# or: from probe_inspect import probe   # full name, same function

# Works on everything
x = 42
pb(x)
# [train.py:4] x = 42  (int)

name = "gpt-nano"
pb(name)
# [train.py:7] name = 'gpt-nano'  (str)

config = {"d_model": 512, "n_heads": 8, "layers": 12}
pb(config)
# [train.py:10] config = {
#   'd_model': 512,
#   'n_heads': 8,
#   'layers': 12
# }  (dict)

# Tensors get the full treatment
import torch
hidden = torch.randn(8, 128, 512, device="cuda")
pb(hidden)
# [train.py:18] hidden: float32 (8, 128, 512) 524.3K params | μ=-0.001 σ=1.002 rms=1.002 ∈[-4.10, 3.89] |x|max@[3, 17, 511] — cuda:0
#   ↳ [0.3124, -1.207, 0.0451, ..., 0.8812, -0.4436, 1.193]   (first 10 ... last 10 values)

# Small tensors just show their values
idx = torch.arange(0, 8, 2, dtype=torch.float64, device="cuda")
pb(idx)
# [train.py:22] idx: float64 (4) [0, 2, 4, 6] — cuda:0
```

## Works in Jupyter

Line numbers are **cell-local** — `[Cell 3 L5]` means Cell 3, Line 5. Re-run a cell, numbers still make sense. A `pb()` inside a function points to the cell the function was **defined** in, so `[Cell 2 L4 | forward()]` means line 4 of `In [2]`.

```python
# Cell [3]:
embeddings = model.embed(tokens)     # L1
pb(embeddings)                        # L2
# [Cell 3 L2] embeddings: float32 (32, 128, 768) 3.15M params | μ=0.002 σ=0.881 ∈[-3.41, 3.52] — cuda:0
```

Set output to stdout so it shows in cell output:
```python
import sys
from probe_inspect import probe_config
probe_config.output = sys.stdout
```

### Only this cell's probes — `cell_only`
Functions from earlier cells keep their `pb()` calls, so calling `forward()` again floods the output. To silence them:
```python
pb.configure(cell_only=True)
```
Now only `pb()` calls **written in the running cell** print. Probes inside functions defined in earlier cells, or in imported `.py` files, stay quiet (they still return their value). The same goes for `@pb.watch`, `pb.diff`, `pb.model_summary`, and `pb.hooks` registered in an earlier cell. Turn it back off with `pb.configure(cell_only=False)`. Outside Jupyter/IPython it does nothing.

```python
# In [2]
def forward(x):
    pb(x)              # silent when forward() is called from another cell
    return x * 2

# In [5]
out = forward(x)
pb(out)                # [Cell 5 L2] out: float32 (2, 20) ...   ← the only line printed
```

## Features

### Any value, any type
```python
pb(42)                  # [file:1] x = 42  (int)
pb("hello")             # [file:2] name = 'hello'  (str)
pb(True)                # [file:3] flag = True  (bool)
pb([1, 2, 3])           # [file:4] dims = [1, 2, 3]  (list)
pb(my_custom_object)    # [file:5] obj = MyClass(...)  (MyClass)
```

### Tensor inspection (torch, numpy, jax, tensorflow)
```python
pb(attention_weights)
# [model.py:42 | forward()] attention_weights: float32 (8, 12, 128, 128) 1.57M params | μ=0.008 σ=0.029 ∈[0.000, 1.000] — cuda:0
```

### NaN / Inf warnings — lights up red
```python
pb(gradient)
# [model.py:87 | backward()] gradient: float32 (512, 512) 262.1K params | μ=0.03 σ=1.45 ∈[-8.2, 7.1] 3 NaN 1 Inf
```

### Quick-glance extras (v1.2.0)
```python
pb(x)        # bf16 / fp16 work too — stats are computed on-device, only scalars hit the CPU
# ... | μ=0.012 σ=0.98 rms=0.98 ∈[-6.1, 412.0] |x|max@[3, 17, 511] — cuda:0
#   rms        → residual-stream scale; spot blow-up/collapse across layers
#   |x|max@[…] → where the biggest |value| lives (outlier channel / bad token)

pb(tiny)     # ≤ 8 elements → prints the actual values (probe_config.max_values)
# tiny: float32 (3) [0.5, 1, 2] — cpu

pb(mask)     # bool  → mask: bool (8, 128) 1.02K params | 73.0% True
pb(ids)      # ints  → ids: int64 (8, 128) 1.02K params | unique=412 ∈[0, 50256]
```

### First / last values (v1.3.0)
Tensors too big to print in full get a second line with their first 10 and last 10 values (flattened, row-major), so you can see real numbers, not just stats:
```python
pb(x32)
# [Cell 10 L12 | forward()] x32: float32 (1, 5, 64) 320 params | μ=0.0447 σ=9.2347 rms=9.2348 ∈[-26.1332, 34.1050] |x|max@[0, 0, 59] — cpu
#   ↳ [-11.26, -11.52, -2.506, -4.339, 8.487, 6.92, -3.16, -21.15, 3.223, -12.63, ..., -1.166, -10.17, -11.98, 4.784, -12.3, -13.7, 15.44, -0.3321, -4.186, -2.556]

pb(x, preview=3)              # per call: first/last 3
pb(x, preview=0)              # per call: off
probe_config.preview = 0      # globally off
```
If a tensor has ≤ 2×`preview` values, the `↳` line shows all of them in their real shape. Only 2×`preview` values are copied to the host (bf16/fp16 work too).

Health flags appear only when something looks off:

| Flag | Meaning |
|------|---------|
| `all zeros` / `constant` | dead layer, broadcast bug, masking bug |
| `95% zeros` (red ≥ 90%, dim ≥ 10%) | dead ReLU/GELU, padding leak |
| `|x|max near float16 max` | about to overflow |
| `3 NaN` / `1 Inf` | as before |

### Multiple values
```python
pb(Q, K, V)
# [model.py:35 | attention()]
#   Q: float32 (8, 64, 512) ...
#   K: float32 (8, 64, 512) ...
#   V: float32 (8, 64, 512) ...
```

### Tags for filtering
```python
pb(attn_scores, tag="ATTN")    # [model.py:42 | ATTN] attn_scores: ...
pb(gradient, tag="GRAD")        # [model.py:87 | GRAD] gradient: ...
```

### Pass-through return
```python
# pb returns the value — no need to restructure your code
output = pb(model(x))
loss = pb(criterion(output, labels))
```

### Function context — automatic
```python
def scaled_dot_product(Q, K, V):
    pb(Q)
    # [model.py:42 | scaled_dot_product()] Q: float32 (8, 64, 512) ...
```

### Timestamps
```python
pb(loss, show_time=True)
# 14:32:01.234 [train.py:89] loss = 0.4523  (float)
```

### `@pb.watch` — auto-probe function I/O
```python
@pb.watch
def scaled_dot_product(Q, K, V):
    scores = Q @ K.T / math.sqrt(Q.shape[-1])
    return softmax(scores) @ V

output = scaled_dot_product(Q, K, V)
# [scaled_dot_product] → called  (Q: float32 (64, 512), K: float32 (64, 512), V: float32 (64, 512))
# [scaled_dot_product] ← done   return: float32 (64, 512) | μ=0.001 σ=0.312 ∈[-1.27, 1.53]

# With options:
@pb.watch(tag="ATTN", show_return=False)
def attention(Q, K, V):
    ...
```

### `pb.model_summary()` — scan all parameters
```python
pb.model_summary(model)
# [MODEL] transformer.wte.weight         : float32 (50257, 768)  38.60M params | μ=-0.0002 σ=0.0200
# [MODEL] transformer.wpe.weight         : float32 (1024, 768)   786.4K params | μ=0.0001 σ=0.0100
# [MODEL] transformer.ln_f.weight        : float32 (768,)           768 params | μ=1.0000 σ=0.0000
# ...
# [MODEL] Total: 124.44M parameters (473.89 MB)
```

### `pb.diff()` — compare two tensors
```python
pb.diff(my_output, reference_output, names=("mine", "ref"))
# [DIFF] mine: float32 (8, 128, 512) | μ=0.002 σ=0.998 ...
# [DIFF] ref:  float32 (8, 128, 512) | μ=0.001 σ=1.001 ...
# [DIFF] Δ: max_abs=0.0312 mean_abs=0.0001 max_rel=0.0524 mean_rel=0.0002  (≈ allclose)
```

### `pb.hooks()` — auto-probe PyTorch layer outputs
```python
handles = pb.hooks(model, layers=["attn", "mlp"])
output = model(x)
# [HOOK | encoder.layer.0.attn] output: float32 (8, 128, 512) | μ=...
# [HOOK | encoder.layer.0.mlp]  output: float32 (8, 128, 512) | μ=...
# ...

for h in handles: h.remove()  # clean up
```

## Global Config

```python
pb.configure(cell_only=True, preview=5)   # set several options at once

from probe_inspect import probe_config    # or set them one by one
probe_config.cell_only = True        # Jupyter: only probes written in the running cell print
probe_config.show_time = True       # Always show timestamps
probe_config.color = False           # No ANSI colors (for log files)
probe_config.show_stats = False      # Hide μ, σ, min, max
probe_config.stat_fmt = ".2f"        # Fewer decimal places
probe_config.max_values = 8          # Print values for tensors this small (0 = off)
probe_config.preview = 10            # First/last N values on a ↳ line for bigger tensors (0 = off)
probe_config.show_rms = False        # Hide rms=
probe_config.show_argmax = False     # Hide |x|max@[...]
probe_config.show_health = False     # Hide zeros/constant/near-max flags
probe_config.compact = True          # Force single-line output
probe_config.enabled = False         # Silence everything
probe_config.tag = "LAYER3"          # Persistent tag on all output
probe_config.output = open("run.log", "a")  # Log to file
```

## All Options

| Option         | Default       | Description                            |
|----------------|---------------|----------------------------------------|
| `enabled`      | `True`        | Master on/off switch                   |
| `cell_only`    | `False`       | Jupyter: only the running cell's probes print |
| `color`        | `True`        | ANSI terminal colors                   |
| `show_name`    | `True`        | Variable / expression name             |
| `show_type`    | `True`        | Type for non-tensors: `(int)`, `(str)` |
| `show_loc`     | `True`        | `[file.py:42 \| func()]`              |
| `show_stats`   | `True`        | Tensor μ, σ, min, max                 |
| `show_device`  | `True`        | Tensor device (cuda:0, cpu)            |
| `max_values`   | `8`           | Show values for tensors with ≤ N elems |
| `preview`      | `10`          | First/last N values for bigger tensors (0 = off) |
| `show_rms`     | `True`        | Tensor rms                             |
| `show_argmax`  | `True`        | Location of largest \|value\|          |
| `show_health`  | `True`        | zeros / constant / near-dtype-max flags |
| `show_time`    | `False`       | Timestamp prefix                       |
| `compact`      | `False`       | Force single-line for collections      |
| `stat_fmt`     | `".4f"`       | Float format for tensor stats          |
| `time_fmt`     | `%H:%M:%S.%f` | Timestamp format                      |
| `output`       | `sys.stderr`  | Output stream                          |
| `tag`          | `""`          | Persistent tag on all output           |

## Naming

The package installs as `probe-inspect` (via pip) and imports as `probe_inspect`:

```python
from probe_inspect import pb          # recommended — short alias
from probe_inspect import probe       # full name — same function
```

Both `pb` and `probe` are identical — `pb` is just an alias for quick typing.

## License

MIT