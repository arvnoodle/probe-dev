"""
probe core — inspect anything, one call.

Works on every type:
  - Scalars, strings, bools, None → clean repr with type
  - Lists, dicts, tuples, sets   → pretty-printed with depth control
  - Tensors (torch/numpy/jax/tf) → dtype, shape, param count, stats, device, NaN/Inf warnings

Jupyter-aware: shows cell-local line numbers like [Cell 3 L5].
"""

import inspect
import os
import re
import sys
from dataclasses import dataclass, field, fields
from datetime import datetime
from typing import Any, Optional, TextIO


# ─── ANSI Colors ────────────────────────────────────────────────────────────

class _C:
    """Color palette — muted for long sessions."""
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"

    GRAY    = "\033[90m"
    WHITE   = "\033[97m"
    CYAN    = "\033[36m"
    YELLOW  = "\033[93m"
    GREEN   = "\033[32m"
    MAGENTA = "\033[35m"
    RED     = "\033[91m"
    BLUE    = "\033[94m"

    # Semantic
    LOC      = "\033[90m"
    NAME     = "\033[1;97m"
    SHAPE    = "\033[36m"
    DTYPE    = "\033[33m"
    STAT     = "\033[32m"
    WARN     = "\033[91m"
    VAL      = "\033[93m"
    STR_VAL  = "\033[32m"
    BOOL_VAL = "\033[35m"
    COLL     = "\033[33m"
    SEP      = "\033[90m"
    DEVICE   = "\033[94m"


class _NoColor:
    """Stand-in when colors are off."""
    def __getattr__(self, _):
        return ""

_NO = _NoColor()


# ─── Environment Detection ──────────────────────────────────────────────────

def _ipython_shell():
    """The running IPython/Jupyter shell, or None. Never imports IPython itself."""
    mod = sys.modules.get("IPython")
    if mod is None:
        return None
    try:
        return mod.get_ipython()
    except Exception:
        return None


_IPY_INPUT_RE = re.compile(r"<ipython-input-(\d+)-")


def _cell_map(shell) -> Optional[dict]:
    """IPython >= 8: compiled-cell filename → In[N]."""
    return getattr(getattr(shell, "compile", None), "_filename_map", None)


def _running_cell(shell) -> Optional[int]:
    """In[N] of the executing cell: the outermost cell-code frame on the stack.
    (Not shell.execution_count: newer IPython bumps it to N+1 before the cell runs.)"""
    fmap = _cell_map(shell)
    if fmap is None:  # IPython < 8
        return shell.execution_count
    cell = None
    f = sys._getframe(1)
    while f is not None:
        n = fmap.get(f.f_code.co_filename)
        if n is not None:
            cell = n
        f = f.f_back
    return cell


def _cell_of(filename: str, shell) -> Optional[int]:
    """In[N] of the cell whose code lives in `filename`; None if it isn't cell code."""
    fmap = _cell_map(shell)
    if fmap is None:
        # IPython < 8 can't map files to cells: assume the running cell (old behavior)
        m = _IPY_INPUT_RE.match(filename)
        return int(m.group(1)) if m else shell.execution_count
    n = fmap.get(filename)
    if n is not None:
        return n
    if filename.startswith("<"):
        # <timed exec> (%%time), <string> (exec): compiled on the fly by the running cell
        return _running_cell(shell)
    return None  # an imported .py file


def _outside_current_cell(filename: Optional[str]) -> bool:
    """probe_config.cell_only: True if the probe was written outside the running cell
    (in an earlier cell, or in an imported .py file)."""
    if not probe_config.cell_only or not filename:
        return False
    shell = _ipython_shell()
    if shell is None:
        return False
    try:
        running = _running_cell(shell)
        if running is None:  # not inside a cell (e.g. a background thread): can't tell, show
            return False
        return _cell_of(filename, shell) != running
    except Exception:
        return False


def _caller_frame(depth: int):
    """Frame `depth` levels above the function calling this (1 = its caller)."""
    try:
        return sys._getframe(depth + 1)
    except ValueError:
        return None


# ─── Source Introspection ────────────────────────────────────────────────────

def _get_call_info(frame):
    """
    Caller's location and source line.
    In Jupyter: [Cell N Lk] — the cell the code was written in, cell-local line.
    In scripts / imported files: filename:lineno.
    """
    if frame is None:
        return "?", ""

    info = inspect.getframeinfo(frame)
    lineno = info.lineno
    func = info.function
    source_line = info.code_context[0].strip() if info.code_context else ""

    func_str = ""
    if func != "<module>" and not func.startswith("<cell line"):
        func_str = f" | {func}()"

    # ── Jupyter ──
    shell = _ipython_shell()
    if shell is not None:
        try:
            cell = _cell_of(info.filename, shell)
        except Exception:
            cell = None
        if cell is not None:
            return f"Cell {cell} L{lineno}{func_str}", source_line

    # ── Script ──
    filename = os.path.basename(info.filename)
    return f"{filename}:{lineno}{func_str}", source_line


def _extract_arg_names(source_line: str) -> list[str]:
    """Parse `probe(x, model.weight, 2+2)` or `pb(x, ...)` → ['x', 'model.weight', '2+2']."""
    match = re.search(r'\b(?:probe|pb)\s*\(', source_line)
    if not match:
        return []

    start = match.end()
    depth = 1
    args: list[list[str]] = [[]]
    i = start

    while i < len(source_line) and depth > 0:
        ch = source_line[i]
        if ch in "([{":
            depth += 1
            args[-1].append(ch)
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                break
            args[-1].append(ch)
        elif ch == "," and depth == 1:
            args.append([])
        elif ch in ('"', "'"):
            quote = ch
            args[-1].append(ch)
            i += 1
            while i < len(source_line) and source_line[i] != quote:
                if source_line[i] == "\\":
                    args[-1].append(source_line[i])
                    i += 1
                if i < len(source_line):
                    args[-1].append(source_line[i])
                i += 1
            if i < len(source_line):
                args[-1].append(source_line[i])
        else:
            args[-1].append(ch)
        i += 1

    raw = ["".join(a).strip() for a in args]

    # Filter out probe's own kwargs
    _probe_kwargs = {
        "tag", "show_time", "color", "compact", "show_type", "show_name",
        "show_loc", "show_stats", "show_device", "stat_fmt", "prefix", "output",
        "preview",
    }
    return [
        a for a in raw
        if a and not (
            (m := re.match(r"^(\w+)\s*=", a)) and m.group(1) in _probe_kwargs
        )
    ]


# ─── Tensor Detection & Summary ─────────────────────────────────────────────

def _is_tensor(val: Any) -> bool:
    """Check for tensor/ndarray from any major framework via duck typing."""
    return (
        hasattr(val, "shape")
        and hasattr(val, "dtype")
        and not isinstance(val, type)
    )


_DTYPE_MAX = {
    "float16": 65504.0,
    "bfloat16": 3.3895e38,
    "float32": 3.4028e38,
    "float64": 1.7977e308,
}


def _dtype_name(val: Any) -> str:
    return str(val.dtype).replace("torch.", "").replace("numpy.", "").replace("tf.", "")


def _fmt_count(numel: int) -> str:
    if numel >= 1_000_000_000:
        return f"{numel / 1e9:.2f}B"
    if numel >= 1_000_000:
        return f"{numel / 1e6:.2f}M"
    if numel >= 1_000:
        return f"{numel / 1e3:.1f}K"
    return str(numel)


def _tensor_summary(
    val: Any, c, show_stats: bool, show_device: bool, stat_fmt: str,
    preview: Optional[int] = None,
) -> str:
    """Tensor summary: dtype shape [values | params stats] — device.

    Tensors too big to print in full get a second, indented line with their
    first/last `preview` values in flat (row-major) order.
    """
    cfg = probe_config
    k = cfg.preview if preview is None else preview
    parts = []

    dtype_str = _dtype_name(val)
    parts.append(f"{c.DTYPE}{dtype_str}{c.RESET}")

    shape = tuple(val.shape)
    shape_str = f"({', '.join(str(d) for d in shape)})" if shape else "(scalar)"
    parts.append(f"{c.SHAPE}{shape_str}{c.RESET}")

    numel = 1
    for d in shape:
        numel *= d
    small = numel <= cfg.max_values

    # small tensors show their values instead of a count
    if numel > 1 and not small:
        parts.append(f"{c.DIM}{_fmt_count(numel)} params{c.RESET}")

    if numel > 0 and (show_stats or small):
        stat_str = _compute_stats(
            val, stat_fmt, c,
            max_values=cfg.max_values,
            show_summary=show_stats,
            show_argmax=cfg.show_argmax,
        )
        if stat_str:
            sep = "" if small else f"{c.SEP}|{c.RESET} "
            parts.append(f"{sep}{stat_str}")

    if show_device and hasattr(val, "device"):
        dev = str(val.device)
        if dev and dev != "cpu":
            parts.append(f"{c.SEP}—{c.RESET} {c.DEVICE}{dev}{c.RESET}")
        elif dev == "cpu":
            parts.append(f"{c.SEP}—{c.RESET} {c.DIM}cpu{c.RESET}")

    line = " ".join(parts)
    if k > 0 and numel > 0 and not small:
        prev = _preview_str(val, k, c)
        if prev:
            line += f"\n  {c.DIM}↳{c.RESET} {prev}"
    return line


def _preview_values(val: Any, k: int) -> tuple:
    """First/last k values in flat order → (head, tail).
    If there are <= 2k values, returns (all values, nested by shape, None)."""
    if _is_torch(val):
        import torch
        t = val.detach()
        if t.numel() <= 2 * k:
            return t.cpu().tolist(), None
        flat = t.reshape(-1)
        both = torch.cat([flat[:k], flat[-k:]]).cpu().tolist()  # one transfer
        return both[:k], both[k:]

    import numpy as np
    arr = np.asarray(_to_numpy(val))
    if arr.size <= 2 * k:
        return arr.tolist(), None
    flat = arr.reshape(-1)
    return flat[:k].tolist(), flat[-k:].tolist()


def _preview_str(val: Any, k: int, c) -> Optional[str]:
    try:
        head, tail = _preview_values(val, k)
    except Exception:
        return None
    if tail is None:
        return f"{c.VAL}{_fmt_values(head)}{c.RESET}"
    h = ", ".join(_fmt_values(v) for v in head)
    t = ", ".join(_fmt_values(v) for v in tail)
    return f"{c.VAL}[{h}{c.RESET}{c.DIM}, ..., {c.RESET}{c.VAL}{t}]{c.RESET}"


def _indent_cont(s: str, pad: str = "  ") -> str:
    """Indent continuation lines (e.g. the ↳ preview) under a nested entry."""
    return s.replace("\n", "\n" + pad)


# ─── Stats gathering ─────────────────────────────────────────────────────────
#
# Both paths return a dict:
#   n, kind ("float" | "int" | "bool"), values (only if n <= max_values)
#   float: nan, inf, all_bad, mean, std, rms, min, max, zeros, absmax, argmax
#   int:   min, max, unique
#   bool:  true_frac

def _is_torch(val: Any) -> bool:
    return type(val).__module__.split(".")[0] == "torch"


def _unravel(flat: int, shape: tuple) -> tuple:
    idx = []
    for d in reversed(shape):
        idx.append(flat % d)
        flat //= d
    return tuple(reversed(idx))


def _torch_stats(t, max_values: int) -> Optional[dict]:
    """Stats computed on the tensor's own device; only scalars cross to host.
    Works for bf16/fp16 (numpy has no bfloat16)."""
    import torch

    t = t.detach()
    n = t.numel()
    if n == 0:
        return None
    st: dict = {"n": n}
    if n <= max_values:
        st["values"] = t.cpu().tolist()

    if t.dtype == torch.bool:
        st["kind"] = "bool"
        st["true_frac"] = t.float().mean().item()
        return st

    if not t.is_floating_point() and not t.is_complex():
        st["kind"] = "int"
        mn, mx = torch.stack([t.min(), t.max()]).tolist()
        st.update(min=int(mn), max=int(mx), unique=int(torch.unique(t).numel()))
        return st

    if t.is_complex():
        t = t.abs()  # magnitude stats
    x = t.double() if t.dtype == torch.float64 else t.float()
    finite = torch.isfinite(x)
    zero = torch.zeros((), dtype=x.dtype, device=x.device)
    inf_t = torch.full((), float("inf"), dtype=x.dtype, device=x.device)

    n_finite = finite.sum()
    cnt = n_finite.clamp(min=1).to(x.dtype)
    xs = torch.where(finite, x, zero)
    mean = xs.sum() / cnt
    var = torch.where(finite, (x - mean) ** 2, zero).sum() / cnt
    rms = torch.sqrt((xs * xs).sum() / cnt)
    mn = torch.where(finite, x, inf_t).min()
    mx = torch.where(finite, x, -inf_t).max()
    a = torch.where(finite, x.abs(), -torch.ones((), dtype=x.dtype, device=x.device))
    flat = a.reshape(-1).argmax()
    absmax = a.reshape(-1)[flat]

    ints = torch.stack([
        torch.isnan(x).sum(), torch.isinf(x).sum(), n_finite, (x == 0).sum(), flat,
    ]).tolist()
    floats = torch.stack([mean, var.sqrt(), rms, mn, mx, absmax]).tolist()

    n_nan, n_inf, n_fin, n_zero, flat_i = (int(v) for v in ints)
    st.update(kind="float", nan=n_nan, inf=n_inf, all_bad=(n_fin == 0))
    if n_fin:
        st.update(
            mean=floats[0], std=floats[1], rms=floats[2], min=floats[3], max=floats[4],
            absmax=floats[5], zeros=n_zero / n, argmax=_unravel(flat_i, tuple(x.shape)),
        )
    return st


def _numpy_stats(arr, max_values: int) -> Optional[dict]:
    import numpy as np

    arr = np.asarray(arr)
    n = int(arr.size)
    if n == 0:
        return None
    st: dict = {"n": n}
    if n <= max_values:
        st["values"] = arr.tolist()

    if arr.dtype == np.bool_:
        st["kind"] = "bool"
        st["true_frac"] = float(arr.mean())
        return st

    if np.issubdtype(arr.dtype, np.integer):
        st["kind"] = "int"
        st.update(min=int(arr.min()), max=int(arr.max()), unique=int(np.unique(arr).size))
        return st

    if np.iscomplexobj(arr):
        arr = np.abs(arr)  # magnitude stats
    x = arr.astype(np.float64)
    finite = np.isfinite(x)
    n_fin = int(finite.sum())
    st.update(
        kind="float",
        nan=int(np.isnan(x).sum()),
        inf=int(np.isinf(x).sum()),
        all_bad=(n_fin == 0),
    )
    if n_fin:
        f = x[finite]
        a = np.where(finite, np.abs(x), -1.0)
        flat = int(a.argmax())
        st.update(
            mean=float(f.mean()), std=float(f.std()), rms=float(np.sqrt((f * f).mean())),
            min=float(f.min()), max=float(f.max()),
            absmax=float(a.reshape(-1)[flat]), zeros=float((x == 0).sum()) / n,
            argmax=tuple(int(i) for i in np.unravel_index(flat, x.shape)),
        )
    return st


def _gather_stats(val: Any, max_values: int) -> Optional[dict]:
    if _is_torch(val):
        return _torch_stats(val, max_values)
    return _numpy_stats(_to_numpy(val), max_values)


def _fmt_values(v) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(_fmt_values(x) for x in v) + "]"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (float, complex)):
        return f"{v:.4g}"
    return str(v)


def _compute_stats(
    val: Any, fmt: str, c, *,
    max_values: int = 0,
    show_summary: bool = True,
    show_argmax: bool = False,
    health: bool = True,
) -> Optional[str]:
    """Format values (small tensors) or μ/σ/rms/range, plus health flags."""
    cfg = probe_config
    try:
        st = _gather_stats(val, max_values)
    except Exception:
        return None
    if st is None:
        return None

    parts = []
    small = "values" in st
    if small:
        parts.append(f"{c.VAL}{_fmt_values(st['values'])}{c.RESET}")

    kind = st["kind"]
    if kind == "bool":
        if not small and show_summary:
            parts.append(f"{c.STAT}{st['true_frac'] * 100:.1f}% True{c.RESET}")
        return " ".join(parts) or None

    if kind == "int":
        if not small and show_summary:
            parts.append(f"{c.STAT}unique={st['unique']} ∈[{st['min']}, {st['max']}]{c.RESET}")
        return " ".join(parts) or None

    # float
    if st["all_bad"]:
        parts.append(f"{c.WARN}all NaN/Inf!{c.RESET}")
        return " ".join(parts)

    if not small and show_summary:
        rms = f" rms={st['rms']:{fmt}}" if cfg.show_rms else ""
        s = (
            f"{c.STAT}μ={st['mean']:{fmt}} σ={st['std']:{fmt}}{rms} "
            f"∈[{st['min']:{fmt}}, {st['max']:{fmt}}]{c.RESET}"
        )
        if show_argmax and st["argmax"]:
            idx = ", ".join(str(i) for i in st["argmax"])
            s += f" {c.DIM}|x|max@[{idx}]{c.RESET}"
        parts.append(s)

    warnings = []
    if health and cfg.show_health and show_summary:
        if not small:
            z = st["zeros"]
            if z == 1.0:
                warnings.append(f"{c.WARN}all zeros{c.RESET}")
            elif st["std"] == 0.0 and st["n"] > 1:
                warnings.append(f"{c.WARN}constant{c.RESET}")
            elif z >= 0.9:
                warnings.append(f"{c.WARN}{z * 100:.0f}% zeros{c.RESET}")
            elif z >= 0.1:
                warnings.append(f"{c.DIM}{z * 100:.0f}% zeros{c.RESET}")
        dname = _dtype_name(val)
        lim = _DTYPE_MAX.get(dname)
        if lim and st["absmax"] >= 0.5 * lim:
            warnings.append(f"{c.WARN}|x|max near {dname} max{c.RESET}")
    if st["nan"] > 0:
        warnings.append(f"{c.WARN}{st['nan']} NaN{c.RESET}")
    if st["inf"] > 0:
        warnings.append(f"{c.WARN}{st['inf']} Inf{c.RESET}")
    parts.extend(warnings)
    return " ".join(parts) or None


# ─── Value Formatting (non-tensor) ──────────────────────────────────────────

def _format_value(
    val: Any, c, compact: bool,
    max_depth: int = 3, max_items: int = 20, depth: int = 0,
) -> str:
    """Pretty-format any non-tensor value."""
    if depth > max_depth:
        return f"{c.DIM}...{c.RESET}"

    if val is None:
        return f"{c.BOOL_VAL}None{c.RESET}"
    if isinstance(val, bool):
        return f"{c.BOOL_VAL}{val}{c.RESET}"
    if isinstance(val, (int, float, complex)):
        return f"{c.VAL}{val}{c.RESET}"
    if isinstance(val, str):
        preview = (val[:200] + "...") if len(val) > 200 else val
        return f"{c.STR_VAL}'{preview}'{c.RESET}"
    if isinstance(val, bytes):
        return f"{c.STR_VAL}{val!r}{c.RESET}"

    if compact:
        r = repr(val)
        return f"{c.VAL}{r[:117] + '...' if len(r) > 120 else r}{c.RESET}"

    indent = "  " * (depth + 1)
    close = "  " * depth

    if isinstance(val, dict):
        if not val:
            return f"{c.COLL}{{}}{c.RESET}"
        items = list(val.items())[:max_items]
        parts = [
            f"{indent}{_format_value(k, c, False, max_depth, max_items, depth+1)}"
            f"{c.SEP}: {c.RESET}"
            f"{_format_value(v, c, False, max_depth, max_items, depth+1)}"
            for k, v in items
        ]
        extra = f"\n{indent}{c.DIM}... +{len(val) - max_items} more{c.RESET}" if len(val) > max_items else ""
        return f"{c.COLL}{{{c.RESET}\n" + ",\n".join(parts) + extra + f"\n{close}{c.COLL}}}{c.RESET}"

    if isinstance(val, (list, tuple, set, frozenset)):
        if not val:
            br = "[]" if isinstance(val, list) else ("()" if isinstance(val, tuple) else "{}")
            return f"{c.COLL}{br}{c.RESET}"
        items = list(val)[:max_items]
        parts = [
            f"{indent}{_format_value(v, c, False, max_depth, max_items, depth+1)}"
            for v in items
        ]
        extra = f"\n{indent}{c.DIM}... +{len(val) - max_items} more{c.RESET}" if len(val) > max_items else ""
        ob, cb = {list: ("[", "]"), tuple: ("(", ")"), set: ("{", "}"), frozenset: ("{", "}")}.get(type(val), ("[", "]"))
        return f"{c.COLL}{ob}{c.RESET}\n" + ",\n".join(parts) + extra + f"\n{close}{c.COLL}{cb}{c.RESET}"

    r = repr(val)
    if len(r) > 300:
        r = r[:297] + "..."
    return f"{c.VAL}{r}{c.RESET}"


# ─── Config ─────────────────────────────────────────────────────────────────

@dataclass
class ProbeConfig:
    """Global settings for probe. Modify the singleton `probe_config`."""

    enabled: bool = True
    cell_only: bool = False       # Jupyter: only probes written in the running cell print
    color: bool = True
    show_name: bool = True
    show_type: bool = True        # for non-tensors: (int), (str)
    show_loc: bool = True
    show_stats: bool = True       # tensor μ, σ, min, max
    show_device: bool = True      # tensor device
    show_time: bool = False
    compact: bool = False
    stat_fmt: str = ".4f"
    max_values: int = 8           # tensors with <= this many elements print their values
    preview: int = 10             # bigger tensors: show first/last N values on a ↳ line (0 = off)
    show_rms: bool = True        # add rms= to tensor stats
    show_argmax: bool = True      # add |x|max@[i, j, ...] location
    show_health: bool = True      # flag all-zeros / constant / mostly-zeros / near dtype max
    time_fmt: str = "%H:%M:%S.%f"
    output: TextIO = field(default_factory=lambda: sys.stderr)
    prefix: str = ""
    tag: str = ""


# Singleton
probe_config = ProbeConfig()


def configure(**options: Any) -> None:
    """
    Set several `probe_config` options in one call.

        pb.configure(cell_only=True)              # Jupyter: only this cell's probes print
        pb.configure(preview=5, stat_fmt=".2f")
    """
    valid = {f.name for f in fields(ProbeConfig)}
    unknown = sorted(set(options) - valid)
    if unknown:
        raise TypeError(
            f"configure() got unknown option(s): {', '.join(unknown)}. "
            f"Valid: {', '.join(sorted(valid))}"
        )
    for name, value in options.items():
        setattr(probe_config, name, value)


# ─── Main Function ──────────────────────────────────────────────────────────

def probe(
    *values: Any,
    tag: Optional[str] = None,
    show_time: Optional[bool] = None,
    color: Optional[bool] = None,
    compact: Optional[bool] = None,
    show_type: Optional[bool] = None,
    show_name: Optional[bool] = None,
    show_loc: Optional[bool] = None,
    show_stats: Optional[bool] = None,
    show_device: Optional[bool] = None,
    stat_fmt: Optional[str] = None,
    prefix: Optional[str] = None,
    output: Optional[TextIO] = None,
    preview: Optional[int] = None,
    _stack_depth: int = 2,
) -> Any:
    """
    Inspect any value — scalars, strings, dicts, tensors, anything.

    Tensors get shape/dtype/stats/device.
    Everything else gets a clean repr with type.
    Returns the value for inline use: `result = probe(model(x))`.

    Args:
        *values:      One or more values to inspect.
        tag:          Label for filtering output, e.g. "ATTN", "GRAD".
        show_time:    Prepend timestamp.
        color:        ANSI colors on/off.
        compact:      Force single-line repr for collections.
        show_type:    Show (int), (str) for non-tensors.
        show_name:    Show variable name extracted from source.
        show_loc:     Show [file:line | func()] location.
        show_stats:   Show μ, σ, min, max for tensors.
        show_device:  Show tensor device.
        stat_fmt:     Float format for stats (default ".4f").
        prefix:       Custom string prefix.
        output:       Output stream (default stderr).
        preview:      First/last N tensor values to show (default 10, 0 = off).

    Returns:
        The original value (single arg) or tuple (multiple args).
    """
    cfg = probe_config
    if not cfg.enabled:
        return values[0] if len(values) == 1 else values

    frame = _caller_frame(_stack_depth - 1)
    if frame is not None and _outside_current_cell(frame.f_code.co_filename):
        return values[0] if len(values) == 1 else values

    # Resolve per-call overrides
    _color     = color if color is not None else cfg.color
    _show_time = show_time if show_time is not None else cfg.show_time
    _compact   = compact if compact is not None else cfg.compact
    _show_type = show_type if show_type is not None else cfg.show_type
    _show_name = show_name if show_name is not None else cfg.show_name
    _show_loc  = show_loc if show_loc is not None else cfg.show_loc
    _show_stat = show_stats if show_stats is not None else cfg.show_stats
    _show_dev  = show_device if show_device is not None else cfg.show_device
    _stat_fmt  = stat_fmt if stat_fmt is not None else cfg.stat_fmt
    _prefix    = prefix if prefix is not None else cfg.prefix
    _tag       = tag if tag is not None else cfg.tag
    _output    = output if output is not None else cfg.output

    c = _C() if _color else _NO

    # Introspect call site
    location, source_line = _get_call_info(frame)
    arg_names = _extract_arg_names(source_line)

    # ── Location bracket ──
    loc_parts = []
    if _show_loc:
        loc_parts.append(location)
    if _tag:
        loc_parts.append(_tag)

    loc_str = ""
    if loc_parts:
        inner = " | ".join(loc_parts)
        loc_str = f"{c.LOC}[{inner}]{c.RESET}"

    # ── Timestamp ──
    time_str = ""
    if _show_time:
        now = datetime.now().strftime(cfg.time_fmt)
        if cfg.time_fmt.endswith("%f"):
            now = now[:-3]
        time_str = f"{c.DIM}{now}{c.RESET} "

    # ── Prefix ──
    pfx = f"{_prefix} " if _prefix else ""

    # ── Format each value ──
    entries = []
    for i, val in enumerate(values):
        name = arg_names[i] if i < len(arg_names) else None

        if _is_tensor(val):
            summary = _tensor_summary(val, c, _show_stat, _show_dev, _stat_fmt, preview)
            if _show_name and name:
                entry = f"{c.NAME}{name}{c.RESET}{c.SEP}:{c.RESET} {summary}"
            else:
                entry = summary
        else:
            val_str = _format_value(val, c, _compact)
            type_str = f"  {c.DIM}({type(val).__name__}){c.RESET}" if _show_type else ""
            if _show_name and name and not name.startswith("arg"):
                entry = f"{c.NAME}{name}{c.RESET} {c.SEP}={c.RESET} {val_str}{type_str}"
            else:
                entry = f"{val_str}{type_str}"

        entries.append(entry)

    # ── Assemble ──
    if len(entries) == 1:
        body = entries[0]
    elif _compact:
        body = f"{c.SEP}, {c.RESET}".join(entries)
    else:
        body = "\n" + "\n".join(f"  {_indent_cont(e)}" for e in entries)

    line = f"{time_str}{pfx}{loc_str} {body}" if loc_str else f"{time_str}{pfx}{body}"

    print(line.strip(), file=_output)

    return values[0] if len(values) == 1 else values


# ─── Decorator: @probe.watch ────────────────────────────────────────────────

def watch(fn=None, *, tag: Optional[str] = None, show_args: bool = True, show_return: bool = True):
    """
    Decorator — auto-probe function inputs and outputs.

    Usage:
        @probe.watch
        def forward(self, x, mask=None):
            ...

        @probe.watch(tag="ATTN", show_args=False)
        def attention(Q, K, V):
            ...
    """
    import functools

    def decorator(func):
        _tag = tag or func.__name__
        _file = getattr(getattr(func, "__code__", None), "co_filename", None)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            cfg = probe_config
            if not cfg.enabled or _outside_current_cell(_file):
                return func(*args, **kwargs)

            _output = cfg.output
            c = _C() if cfg.color else _NO

            # Input summary
            sig_parts = []
            params = list(inspect.signature(func).parameters.keys())
            if show_args:
                for i, a in enumerate(args):
                    name = params[i] if i < len(params) else f"arg{i}"
                    if name == "self":
                        continue
                    if _is_tensor(a):
                        dtype_s = str(a.dtype).replace("torch.", "").replace("numpy.", "")
                        shape_s = "(" + ", ".join(str(d) for d in a.shape) + ")"
                        sig_parts.append(f"{c.NAME}{name}{c.RESET}{c.SEP}:{c.RESET} {c.DTYPE}{dtype_s}{c.RESET} {c.SHAPE}{shape_s}{c.RESET}")
                    else:
                        sig_parts.append(f"{c.NAME}{name}{c.RESET}{c.SEP}={c.RESET}{c.VAL}{repr(a)[:60]}{c.RESET}")

            header = f"{c.LOC}[{_tag}]{c.RESET} {c.DIM}→ called{c.RESET}"
            if sig_parts:
                header += f"  {c.SEP}({c.RESET}{f'{c.SEP}, {c.RESET}'.join(sig_parts)}{c.SEP}){c.RESET}"
            print(header, file=_output)

            result = func(*args, **kwargs)

            if show_return:
                if _is_tensor(result):
                    summary = _tensor_summary(result, c, cfg.show_stats, cfg.show_device, cfg.stat_fmt)
                    ret_str = f"{c.NAME}return{c.RESET}{c.SEP}:{c.RESET} {summary}"
                elif isinstance(result, tuple) and any(_is_tensor(r) for r in result):
                    parts = []
                    for j, r in enumerate(result):
                        if _is_tensor(r):
                            s = _tensor_summary(r, c, cfg.show_stats, cfg.show_device, cfg.stat_fmt)
                            parts.append(f"[{j}]{c.SEP}:{c.RESET} {s}")
                        else:
                            parts.append(f"[{j}]{c.SEP}={c.RESET}{c.VAL}{repr(r)[:60]}{c.RESET}")
                    ret_str = f"{c.NAME}return{c.RESET}\n" + "\n".join(f"  {_indent_cont(p)}" for p in parts)
                else:
                    ret_str = f"{c.NAME}return{c.RESET} {c.SEP}={c.RESET} {c.VAL}{repr(result)[:120]}{c.RESET}  {c.DIM}({type(result).__name__}){c.RESET}"

                print(f"{c.LOC}[{_tag}]{c.RESET} {c.DIM}← done{c.RESET}   {ret_str}", file=_output)

            return result
        return wrapper

    if fn is not None:
        return decorator(fn)
    return decorator


# ─── Model Parameter Scanner ────────────────────────────────────────────────

def model_summary(model, tag: str = "MODEL") -> None:
    """
    Probe all parameters in a PyTorch nn.Module.

    Usage:
        probe.model_summary(model)
        # [MODEL] transformer.wte.weight         : float32 (50257, 768)  38.60M params
        # [MODEL] transformer.wpe.weight         : float32 (1024, 768)   786.4K params
        # ...
        # [MODEL] Total: 124.44M parameters (473.89 MB)
    """
    cfg = probe_config
    if not cfg.enabled or _outside_current_cell(sys._getframe(1).f_code.co_filename):
        return

    c = _C() if cfg.color else _NO
    _output = cfg.output

    total_params = 0
    trainable_params = 0
    max_name_len = 0

    param_list = []
    try:
        for name, param in model.named_parameters():
            param_list.append((name, param))
            max_name_len = max(max_name_len, len(name))
    except AttributeError:
        print(f"{c.LOC}[{tag}]{c.RESET} {c.WARN}Not a PyTorch module (no named_parameters){c.RESET}", file=_output)
        return

    if not param_list:
        print(f"{c.LOC}[{tag}]{c.RESET} {c.DIM}No parameters found{c.RESET}", file=_output)
        return

    for name, param in param_list:
        numel = param.numel()
        total_params += numel
        if param.requires_grad:
            trainable_params += numel

        dtype_s = str(param.dtype).replace("torch.", "")
        shape_s = "(" + ", ".join(str(d) for d in param.shape) + ")"

        if numel >= 1_000_000:
            n_str = f"{numel / 1e6:.2f}M"
        elif numel >= 1_000:
            n_str = f"{numel / 1e3:.1f}K"
        else:
            n_str = str(numel)

        padded_name = name.ljust(max_name_len)
        frozen = "" if param.requires_grad else f" {c.DIM}(frozen){c.RESET}"

        stat_str = ""
        if cfg.show_stats:
            stat_result = _compute_stats(param, cfg.stat_fmt, c, health=False)
            if stat_result:
                stat_str = f" {c.SEP}|{c.RESET} {stat_result}"

        line = (
            f"{c.LOC}[{tag}]{c.RESET} "
            f"{c.NAME}{padded_name}{c.RESET} {c.SEP}:{c.RESET} "
            f"{c.DTYPE}{dtype_s}{c.RESET} {c.SHAPE}{shape_s}{c.RESET} "
            f"{c.DIM}{n_str:>8s} params{c.RESET}"
            f"{stat_str}{frozen}"
        )
        print(line, file=_output)

    # Summary
    if total_params >= 1_000_000_000:
        total_str = f"{total_params / 1e9:.2f}B"
    elif total_params >= 1_000_000:
        total_str = f"{total_params / 1e6:.2f}M"
    else:
        total_str = f"{total_params:,}"

    try:
        bytes_per = param_list[0][1].element_size()
    except Exception:
        bytes_per = 4

    total_bytes = total_params * bytes_per
    mem_str = f"{total_bytes / 1e9:.2f} GB" if total_bytes >= 1e9 else f"{total_bytes / 1e6:.2f} MB"

    frozen_count = total_params - trainable_params
    frozen_str = f"  {c.DIM}({frozen_count:,} frozen){c.RESET}" if frozen_count > 0 else ""

    print(
        f"{c.LOC}[{tag}]{c.RESET} {c.BOLD}Total: {total_str} parameters ({mem_str}){c.RESET}{frozen_str}",
        file=_output,
    )


# ─── Tensor Diff ─────────────────────────────────────────────────────────────

def diff(a, b, names: Optional[tuple] = None, tag: str = "DIFF") -> None:
    """
    Compare two tensors — shapes, stats, max absolute/relative difference.

    Usage:
        probe.diff(tensor_before, tensor_after)
        probe.diff(my_attn, reference_attn, names=("mine", "ref"))
    """
    cfg = probe_config
    if not cfg.enabled or _outside_current_cell(sys._getframe(1).f_code.co_filename):
        return

    c = _C() if cfg.color else _NO
    _output = cfg.output
    fmt = cfg.stat_fmt

    name_a = names[0] if names else "a"
    name_b = names[1] if names else "b"

    if _is_tensor(a):
        sa = _tensor_summary(a, c, cfg.show_stats, cfg.show_device, fmt)
        print(f"{c.LOC}[{tag}]{c.RESET} {c.NAME}{name_a}{c.RESET}{c.SEP}:{c.RESET} {sa}", file=_output)
    else:
        print(f"{c.LOC}[{tag}]{c.RESET} {c.NAME}{name_a}{c.RESET} {c.SEP}={c.RESET} {c.VAL}{repr(a)[:120]}{c.RESET}", file=_output)

    if _is_tensor(b):
        sb = _tensor_summary(b, c, cfg.show_stats, cfg.show_device, fmt)
        print(f"{c.LOC}[{tag}]{c.RESET} {c.NAME}{name_b}{c.RESET}{c.SEP}:{c.RESET} {sb}", file=_output)
    else:
        print(f"{c.LOC}[{tag}]{c.RESET} {c.NAME}{name_b}{c.RESET} {c.SEP}={c.RESET} {c.VAL}{repr(b)[:120]}{c.RESET}", file=_output)

    if _is_tensor(a) and _is_tensor(b):
        try:
            import numpy as np
            arr_a = _to_numpy(a)
            arr_b = _to_numpy(b)

            if arr_a.shape != arr_b.shape:
                print(f"{c.LOC}[{tag}]{c.RESET} {c.WARN}shape mismatch: {arr_a.shape} vs {arr_b.shape}{c.RESET}", file=_output)
                return

            delta = arr_a.astype(np.float64) - arr_b.astype(np.float64)
            abs_delta = np.abs(delta)
            max_abs = float(abs_delta.max())
            mean_abs = float(abs_delta.mean())

            denom = np.maximum(np.abs(arr_b.astype(np.float64)), 1e-12)
            max_rel = float((abs_delta / denom).max())
            mean_rel = float((abs_delta / denom).mean())

            if max_abs == 0.0:
                print(f"{c.LOC}[{tag}]{c.RESET} {c.STAT}identical ✓{c.RESET}", file=_output)
            else:
                allclose = np.allclose(arr_a, arr_b, atol=1e-6, rtol=1e-5)
                close_str = f"  {c.STAT}(≈ allclose){c.RESET}" if allclose else ""
                print(
                    f"{c.LOC}[{tag}]{c.RESET} {c.NAME}Δ{c.RESET}{c.SEP}:{c.RESET} "
                    f"{c.STAT}max_abs={max_abs:{fmt}} mean_abs={mean_abs:{fmt}} "
                    f"max_rel={max_rel:{fmt}} mean_rel={mean_rel:{fmt}}{c.RESET}{close_str}",
                    file=_output,
                )
        except Exception as e:
            print(f"{c.LOC}[{tag}]{c.RESET} {c.WARN}diff failed: {e}{c.RESET}", file=_output)


def _to_numpy(val):
    """Convert any tensor to numpy."""
    import numpy as np
    v = val
    if hasattr(v, "detach"):
        v = v.detach()
    if hasattr(v, "cpu"):
        v = v.cpu()
    if _is_torch(v) and str(v.dtype) in ("torch.bfloat16",):
        v = v.float()  # numpy has no bfloat16
    if hasattr(v, "numpy"):
        try:
            return v.numpy()
        except Exception:
            pass
    if hasattr(v, "asnumpy"):
        return v.asnumpy()
    return np.asarray(v)


# ─── PyTorch Forward Hooks ──────────────────────────────────────────────────

def hooks(model, layers: Optional[list] = None, tag: str = "HOOK") -> list:
    """
    Register forward hooks on a PyTorch model to auto-probe layer outputs.

    Usage:
        handles = probe.hooks(model)                           # all layers
        handles = probe.hooks(model, layers=["attn", "mlp"])   # filter by name
        model(x)  # each hooked layer prints its output
        for h in handles: h.remove()                           # clean up

    Returns:
        List of hook handles.
    """
    cfg = probe_config
    handles = []
    reg_file = sys._getframe(1).f_code.co_filename  # cell_only: hooks belong to the registering cell

    try:
        named_modules = list(model.named_modules())
    except AttributeError:
        c = _C() if cfg.color else _NO
        print(f"{c.LOC}[{tag}]{c.RESET} {c.WARN}Not a PyTorch module{c.RESET}", file=cfg.output)
        return handles

    for name, module in named_modules:
        if not name:
            continue
        if layers is not None:
            if not any(f in name for f in layers):
                continue

        def _make_hook(layer_name):
            def hook_fn(mod, inp, output):
                if not cfg.enabled or _outside_current_cell(reg_file):
                    return
                c = _C() if cfg.color else _NO
                if _is_tensor(output):
                    s = _tensor_summary(output, c, cfg.show_stats, cfg.show_device, cfg.stat_fmt)
                    print(f"{c.LOC}[{tag} | {layer_name}]{c.RESET} {c.NAME}output{c.RESET}{c.SEP}:{c.RESET} {s}", file=cfg.output)
                elif isinstance(output, tuple):
                    for j, o in enumerate(output):
                        if _is_tensor(o):
                            s = _tensor_summary(o, c, cfg.show_stats, cfg.show_device, cfg.stat_fmt)
                            print(f"{c.LOC}[{tag} | {layer_name}]{c.RESET} {c.NAME}out[{j}]{c.RESET}{c.SEP}:{c.RESET} {s}", file=cfg.output)
            return hook_fn

        h = module.register_forward_hook(_make_hook(name))
        handles.append(h)

    c = _C() if cfg.color else _NO
    print(f"{c.LOC}[{tag}]{c.RESET} {c.DIM}Registered {len(handles)} hooks{c.RESET}", file=cfg.output)
    return handles


# ─── Attach utilities as methods on the probe function ───────────────────────

probe.configure = configure
probe.watch = watch
probe.model_summary = model_summary
probe.diff = diff
probe.hooks = hooks