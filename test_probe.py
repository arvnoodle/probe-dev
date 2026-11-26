"""Tests for probe — covers scalars, collections, tensors, config, and output."""

import io
import re
import sys
import pytest
import numpy as np

from probe_inspect import probe, pb, probe_config, ProbeConfig


@pytest.fixture(autouse=True)
def _capture_to_buffer(monkeypatch):
    """Redirect probe output to a buffer for assertions."""
    buf = io.StringIO()
    monkeypatch.setattr(probe_config, "output", buf)
    monkeypatch.setattr(probe_config, "color", False)
    yield buf


def _lines(buf: io.StringIO) -> list[str]:
    return buf.getvalue().strip().split("\n")


def last_line(buf: io.StringIO) -> str:
    """Last summary line — skips the ↳ value-preview line under big tensors."""
    return [l for l in _lines(buf) if not l.lstrip().startswith("↳")][-1]


def preview_line(buf: io.StringIO) -> str:
    return [l for l in _lines(buf) if l.lstrip().startswith("↳")][-1]


# ─── Basic Values ────────────────────────────────────────────────────────────

class TestScalars:
    def test_int(self, _capture_to_buffer):
        probe(42)
        assert "42" in last_line(_capture_to_buffer)
        assert "(int)" in last_line(_capture_to_buffer)

    def test_float(self, _capture_to_buffer):
        probe(3.14)
        assert "3.14" in last_line(_capture_to_buffer)
        assert "(float)" in last_line(_capture_to_buffer)

    def test_string(self, _capture_to_buffer):
        probe("hello world")
        assert "'hello world'" in last_line(_capture_to_buffer)
        assert "(str)" in last_line(_capture_to_buffer)

    def test_bool(self, _capture_to_buffer):
        probe(True)
        assert "True" in last_line(_capture_to_buffer)
        assert "(bool)" in last_line(_capture_to_buffer)

    def test_none(self, _capture_to_buffer):
        probe(None)
        assert "None" in last_line(_capture_to_buffer)
        assert "(NoneType)" in last_line(_capture_to_buffer)

    def test_complex(self, _capture_to_buffer):
        probe(1 + 2j)
        assert "(1+2j)" in last_line(_capture_to_buffer)


# ─── Collections ─────────────────────────────────────────────────────────────

class TestCollections:
    def test_list(self, _capture_to_buffer):
        probe([1, 2, 3])
        out = _capture_to_buffer.getvalue()
        assert "(list)" in out
        assert "1" in out
        assert "3" in out

    def test_dict(self, _capture_to_buffer):
        probe({"a": 1, "b": 2})
        out = _capture_to_buffer.getvalue()
        assert "(dict)" in out
        assert "'a'" in out

    def test_tuple(self, _capture_to_buffer):
        probe((10, 20))
        out = _capture_to_buffer.getvalue()
        assert "(tuple)" in out
        assert "10" in out

    def test_empty_list(self, _capture_to_buffer):
        probe([])
        assert "[]" in last_line(_capture_to_buffer)

    def test_nested(self, _capture_to_buffer):
        probe({"layers": [512, 1024, 512]})
        out = _capture_to_buffer.getvalue()
        assert "512" in out
        assert "1024" in out

    def test_compact(self, _capture_to_buffer):
        probe({"a": 1, "b": 2}, compact=True)
        # Compact should be single line
        lines = _capture_to_buffer.getvalue().strip().split("\n")
        assert len(lines) == 1


# ─── Numpy Tensors ───────────────────────────────────────────────────────────

class TestNumpy:
    def test_shape_and_dtype(self, _capture_to_buffer):
        x = np.zeros((8, 64, 512), dtype=np.float32)
        probe(x)
        out = last_line(_capture_to_buffer)
        assert "float32" in out
        assert "(8, 64, 512)" in out

    def test_stats(self, _capture_to_buffer):
        x = np.random.randn(100).astype(np.float32)
        probe(x)
        out = last_line(_capture_to_buffer)
        assert "μ=" in out
        assert "σ=" in out
        assert "∈[" in out

    def test_nan_warning(self, _capture_to_buffer):
        x = np.array([1.0, float("nan"), 3.0])
        probe(x)
        out = last_line(_capture_to_buffer)
        assert "1 NaN" in out

    def test_inf_warning(self, _capture_to_buffer):
        x = np.array([1.0, float("inf"), -float("inf")])
        probe(x)
        out = last_line(_capture_to_buffer)
        assert "2 Inf" in out

    def test_param_count(self, _capture_to_buffer):
        x = np.zeros((1000, 1000), dtype=np.float32)
        probe(x)
        assert "1.00M params" in last_line(_capture_to_buffer)

    def test_param_count_K(self, _capture_to_buffer):
        x = np.zeros((100, 100), dtype=np.float32)
        probe(x)
        assert "10.0K params" in last_line(_capture_to_buffer)

    def test_scalar_tensor(self, _capture_to_buffer):
        x = np.float32(42.0)
        probe(x)
        out = last_line(_capture_to_buffer)
        assert "float32" in out


# ─── Multiple Values ─────────────────────────────────────────────────────────

class TestMultipleValues:
    def test_two_values(self, _capture_to_buffer):
        probe(42, "hello")
        out = _capture_to_buffer.getvalue()
        assert "42" in out
        assert "'hello'" in out

    def test_mixed_tensor_scalar(self, _capture_to_buffer):
        x = np.zeros((4, 8))
        probe(x, 42)
        out = _capture_to_buffer.getvalue()
        assert "(4, 8)" in out
        assert "42" in out


# ─── Pass-through Return ─────────────────────────────────────────────────────

class TestReturn:
    def test_single_returns_value(self, _capture_to_buffer):
        result = probe(42)
        assert result == 42

    def test_single_returns_tensor(self, _capture_to_buffer):
        x = np.zeros((2, 3))
        result = probe(x)
        assert result is x

    def test_multiple_returns_tuple(self, _capture_to_buffer):
        result = probe(1, 2, 3)
        assert result == (1, 2, 3)


# ─── Tags ────────────────────────────────────────────────────────────────────

class TestTags:
    def test_tag_in_output(self, _capture_to_buffer):
        probe(42, tag="ATTN")
        assert "ATTN" in last_line(_capture_to_buffer)

    def test_global_tag(self, _capture_to_buffer, monkeypatch):
        monkeypatch.setattr(probe_config, "tag", "GLOBAL")
        probe(42)
        assert "GLOBAL" in last_line(_capture_to_buffer)

    def test_per_call_overrides_global(self, _capture_to_buffer, monkeypatch):
        monkeypatch.setattr(probe_config, "tag", "GLOBAL")
        probe(42, tag="LOCAL")
        out = last_line(_capture_to_buffer)
        assert "LOCAL" in out


# ─── Config ──────────────────────────────────────────────────────────────────

class TestConfig:
    def test_disabled(self, _capture_to_buffer, monkeypatch):
        monkeypatch.setattr(probe_config, "enabled", False)
        result = probe(42)
        assert result == 42
        assert _capture_to_buffer.getvalue() == ""

    def test_no_type(self, _capture_to_buffer):
        probe(42, show_type=False)
        assert "(int)" not in last_line(_capture_to_buffer)

    def test_no_location(self, _capture_to_buffer):
        probe(42, show_loc=False)
        # Should not contain the [file:line] bracket
        out = last_line(_capture_to_buffer)
        assert "[" not in out or "test_" not in out

    def test_no_stats(self, _capture_to_buffer):
        x = np.random.randn(100).astype(np.float32)
        probe(x, show_stats=False)
        assert "μ=" not in last_line(_capture_to_buffer)

    def test_timestamp(self, _capture_to_buffer):
        probe(42, show_time=True)
        out = last_line(_capture_to_buffer)
        assert ":" in out.split("[")[0]  # time before location

    def test_stat_fmt(self, _capture_to_buffer):
        x = np.array([1.0, 2.0, 3.0] * 4, dtype=np.float32)  # > max_values, so stats print
        probe(x, stat_fmt=".2f")
        out = last_line(_capture_to_buffer)
        # With .2f, mean of [1,2,3] = 2.00
        assert "2.00" in out


# ─── Location ────────────────────────────────────────────────────────────────

class TestLocation:
    def test_shows_filename(self, _capture_to_buffer):
        probe(42)
        assert "test_probe.py" in last_line(_capture_to_buffer)

    def test_shows_function_name(self, _capture_to_buffer):
        def my_custom_function():
            probe(42)
        my_custom_function()
        assert "my_custom_function()" in last_line(_capture_to_buffer)

    def test_shows_line_number(self, _capture_to_buffer):
        probe(42)
        out = last_line(_capture_to_buffer)
        # Should have file:NUMBER pattern
        assert re.search(r":\d+", out)


# ─── Edge Cases ──────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_long_string(self, _capture_to_buffer):
        probe("a" * 500)
        out = _capture_to_buffer.getvalue()
        assert "..." in out

    def test_deeply_nested(self, _capture_to_buffer):
        val = {"a": {"b": {"c": {"d": {"e": "deep"}}}}}
        probe(val)
        out = _capture_to_buffer.getvalue()
        assert "..." in out  # Should hit depth limit

    def test_empty_dict(self, _capture_to_buffer):
        probe({})
        assert "{}" in last_line(_capture_to_buffer)

    def test_bytes(self, _capture_to_buffer):
        probe(b"hello")
        assert "b'hello'" in last_line(_capture_to_buffer)

    def test_custom_object(self, _capture_to_buffer):
        class Foo:
            def __repr__(self):
                return "Foo(bar=42)"
        probe(Foo())
        assert "Foo(bar=42)" in last_line(_capture_to_buffer)

    def test_all_nan_tensor(self, _capture_to_buffer):
        x = np.array([float("nan"), float("nan")])
        probe(x)
        assert "all NaN/Inf!" in last_line(_capture_to_buffer)


# ─── pb alias ────────────────────────────────────────────────────────────────

class TestPbAlias:
    def test_pb_is_probe(self):
        assert pb is probe

    def test_pb_works(self, _capture_to_buffer):
        pb(42)
        assert "42" in last_line(_capture_to_buffer)
        assert "(int)" in last_line(_capture_to_buffer)

    def test_pb_tensor(self, _capture_to_buffer):
        x = np.ones((4, 8), dtype=np.float32)
        pb(x)
        out = last_line(_capture_to_buffer)
        assert "float32" in out
        assert "(4, 8)" in out

    def test_pb_returns_value(self, _capture_to_buffer):
        result = pb(42)
        assert result == 42

    def test_pb_watch(self, _capture_to_buffer):
        @pb.watch
        def add(a, b):
            return a + b

        result = add(3, 4)
        assert result == 7
        out = _capture_to_buffer.getvalue()
        assert "add" in out
        assert "called" in out

    def test_pb_diff(self, _capture_to_buffer):
        a = np.ones((4, 4), dtype=np.float32)
        pb.diff(a, a)
        out = _capture_to_buffer.getvalue()
        assert "identical" in out


# ─── @probe.watch Decorator ─────────────────────────────────────────────────

class TestWatch:
    def test_watch_basic(self, _capture_to_buffer):
        @probe.watch
        def add(a, b):
            return a + b

        result = add(3, 4)
        assert result == 7
        out = _capture_to_buffer.getvalue()
        assert "add" in out
        assert "called" in out
        assert "done" in out
        assert "7" in out

    def test_watch_with_tag(self, _capture_to_buffer):
        @probe.watch(tag="MATH")
        def multiply(a, b):
            return a * b

        multiply(3, 4)
        out = _capture_to_buffer.getvalue()
        assert "MATH" in out

    def test_watch_tensor_args(self, _capture_to_buffer):
        @probe.watch
        def process(x):
            return x * 2

        t = np.ones((4, 8), dtype=np.float32)
        result = process(t)
        assert result.shape == (4, 8)
        out = _capture_to_buffer.getvalue()
        assert "(4, 8)" in out

    def test_watch_no_return(self, _capture_to_buffer):
        @probe.watch(show_return=False)
        def side_effect(x):
            return x + 1

        side_effect(5)
        out = _capture_to_buffer.getvalue()
        assert "called" in out
        assert "done" not in out

    def test_watch_no_args(self, _capture_to_buffer):
        @probe.watch(show_args=False)
        def process(x):
            return x + 1

        process(5)
        out = _capture_to_buffer.getvalue()
        # Should have called but not arg details
        assert "called" in out

    def test_watch_disabled(self, _capture_to_buffer, monkeypatch):
        monkeypatch.setattr(probe_config, "enabled", False)

        @probe.watch
        def add(a, b):
            return a + b

        result = add(3, 4)
        assert result == 7
        assert _capture_to_buffer.getvalue() == ""


# ─── probe.diff ──────────────────────────────────────────────────────────────

class TestDiff:
    def test_identical(self, _capture_to_buffer):
        x = np.ones((4, 4), dtype=np.float32)
        probe.diff(x, x)
        out = _capture_to_buffer.getvalue()
        assert "identical" in out

    def test_different(self, _capture_to_buffer):
        a = np.zeros((4, 4), dtype=np.float32)
        b = np.ones((4, 4), dtype=np.float32)
        probe.diff(a, b)
        out = _capture_to_buffer.getvalue()
        assert "max_abs=" in out
        assert "mean_abs=" in out

    def test_custom_names(self, _capture_to_buffer):
        a = np.zeros((2,), dtype=np.float32)
        b = np.ones((2,), dtype=np.float32)
        probe.diff(a, b, names=("before", "after"))
        out = _capture_to_buffer.getvalue()
        assert "before" in out
        assert "after" in out

    def test_shape_mismatch(self, _capture_to_buffer):
        a = np.zeros((4, 4), dtype=np.float32)
        b = np.zeros((3, 3), dtype=np.float32)
        probe.diff(a, b)
        out = _capture_to_buffer.getvalue()
        assert "shape mismatch" in out

    def test_custom_tag(self, _capture_to_buffer):
        a = np.zeros((2,), dtype=np.float32)
        b = np.ones((2,), dtype=np.float32)
        probe.diff(a, b, tag="ATTN")
        assert "ATTN" in _capture_to_buffer.getvalue()

    def test_close_tensors(self, _capture_to_buffer):
        a = np.ones((4, 4), dtype=np.float64)
        b = a + 1e-7
        probe.diff(a, b)
        out = _capture_to_buffer.getvalue()
        assert "allclose" in out

    def test_disabled(self, _capture_to_buffer, monkeypatch):
        monkeypatch.setattr(probe_config, "enabled", False)
        probe.diff(np.zeros(4), np.ones(4))
        assert _capture_to_buffer.getvalue() == ""

# ─── v1.2.0: quick-glance additions ──────────────────────────────────────────

class TestSmallValues:
    def test_small_tensor_shows_values(self, _capture_to_buffer):
        probe(np.arange(0, 8, 2, dtype=np.float64))
        out = last_line(_capture_to_buffer)
        assert "[0, 2, 4, 6]" in out
        assert "μ=" not in out
        assert "params" not in out

    def test_small_2d_nested(self, _capture_to_buffer):
        probe(np.array([[1.5, 2.0], [3.0, 4.0]]))
        assert "[[1.5, 2], [3, 4]]" in last_line(_capture_to_buffer)

    def test_above_threshold_shows_stats(self, _capture_to_buffer):
        probe(np.arange(9, dtype=np.float32))
        out = last_line(_capture_to_buffer)
        assert "μ=" in out
        assert "[0, 1, 2" not in out

    def test_threshold_configurable(self, _capture_to_buffer, monkeypatch):
        monkeypatch.setattr(probe_config, "max_values", 0)
        probe(np.array([1.0, 2.0, 3.0]))
        assert "μ=" in last_line(_capture_to_buffer)

    def test_small_keeps_nan_flag(self, _capture_to_buffer):
        probe(np.array([1.0, float("nan")]))
        out = last_line(_capture_to_buffer)
        assert "nan" in out
        assert "1 NaN" in out

    def test_small_int_and_bool(self, _capture_to_buffer):
        probe(np.array([3, 1, 2]))
        assert "[3, 1, 2]" in last_line(_capture_to_buffer)
        probe(np.array([True, False]))
        assert "[True, False]" in last_line(_capture_to_buffer)


class TestRmsAndArgmax:
    def test_rms(self, _capture_to_buffer):
        probe(np.full(16, -2.0, dtype=np.float32) * np.tile([1, -1], 8))
        out = last_line(_capture_to_buffer)
        assert "rms=2.0000" in out
        assert "μ=0.0000" in out

    def test_rms_off(self, _capture_to_buffer, monkeypatch):
        monkeypatch.setattr(probe_config, "show_rms", False)
        probe(np.random.randn(32))
        assert "rms=" not in last_line(_capture_to_buffer)

    def test_argmax_location(self, _capture_to_buffer):
        x = np.zeros((4, 8, 16), dtype=np.float32) + 0.1
        x[2, 5, 11] = -40.0
        probe(x)
        assert "|x|max@[2, 5, 11]" in last_line(_capture_to_buffer)

    def test_argmax_ignores_nan(self, _capture_to_buffer):
        x = np.ones(20)
        x[3] = float("nan")
        x[7] = 9.0
        probe(x)
        assert "|x|max@[7]" in last_line(_capture_to_buffer)


class TestHealthFlags:
    def test_all_zeros(self, _capture_to_buffer):
        probe(np.zeros((4, 16)))
        assert "all zeros" in last_line(_capture_to_buffer)

    def test_constant(self, _capture_to_buffer):
        probe(np.ones((4, 16)))
        assert "constant" in last_line(_capture_to_buffer)

    def test_mostly_zeros(self, _capture_to_buffer):
        x = np.zeros(100)
        x[:5] = np.arange(1, 6)
        probe(x)
        assert "95% zeros" in last_line(_capture_to_buffer)

    def test_some_zeros(self, _capture_to_buffer):
        x = np.random.randn(100) + 10
        x[:30] = 0
        probe(x)
        assert "30% zeros" in last_line(_capture_to_buffer)

    def test_healthy_has_no_flags(self, _capture_to_buffer):
        probe(np.random.randn(1000) + 0.5)
        out = last_line(_capture_to_buffer)
        assert "zeros" not in out
        assert "constant" not in out
        assert "near" not in out

    def test_near_fp16_max(self, _capture_to_buffer):
        x = np.random.randn(64).astype(np.float16)
        x[0] = 60000
        probe(x)
        assert "near float16 max" in last_line(_capture_to_buffer)

    def test_health_off(self, _capture_to_buffer, monkeypatch):
        monkeypatch.setattr(probe_config, "show_health", False)
        probe(np.zeros((4, 16)))
        assert "all zeros" not in last_line(_capture_to_buffer)


class TestIntBoolSummary:
    def test_bool_mask(self, _capture_to_buffer):
        m = np.zeros(100, dtype=bool)
        m[:73] = True
        probe(m)
        out = last_line(_capture_to_buffer)
        assert "73.0% True" in out
        assert "μ=" not in out

    def test_int_tokens(self, _capture_to_buffer):
        ids = np.array([5, 5, 7, 50256, 0] * 10)
        probe(ids)
        out = last_line(_capture_to_buffer)
        assert "unique=4" in out
        assert "∈[0, 50256]" in out
        assert "μ=" not in out


try:
    import torch  # noqa: F811
except ImportError:  # pragma: no cover
    torch = None

needs_torch = pytest.mark.skipif(torch is None, reason="torch not installed")


@needs_torch
class TestTorch:
    def test_bf16_stats(self, _capture_to_buffer):
        x = torch.randn(64, 32).to(torch.bfloat16)
        probe(x)
        out = last_line(_capture_to_buffer)
        assert "bfloat16" in out
        assert "μ=" in out
        assert "rms=" in out

    def test_bf16_small_values(self, _capture_to_buffer):
        probe(torch.tensor([1.0, 2.0], dtype=torch.bfloat16))
        assert "[1, 2]" in last_line(_capture_to_buffer)

    def test_fp16_nan_inf(self, _capture_to_buffer):
        x = torch.randn(32).half()
        x[0] = float("nan")
        x[1] = float("inf")
        probe(x)
        out = last_line(_capture_to_buffer)
        assert "1 NaN" in out
        assert "1 Inf" in out

    def test_torch_matches_numpy(self, _capture_to_buffer):
        a = np.random.randn(10, 20)
        probe(a)
        np_line = re.search(r"μ=[^—]*", last_line(_capture_to_buffer)).group().strip()
        probe(torch.from_numpy(a))
        t_line = re.search(r"μ=[^—]*", last_line(_capture_to_buffer)).group().strip()
        assert np_line == t_line

    def test_argmax(self, _capture_to_buffer):
        x = torch.zeros(2, 3, 4) + 0.5
        x[1, 2, 3] = 100
        probe(x)
        assert "|x|max@[1, 2, 3]" in last_line(_capture_to_buffer)

    def test_requires_grad(self, _capture_to_buffer):
        w = torch.randn(16, 16, requires_grad=True)
        probe(w * 2)
        assert "μ=" in last_line(_capture_to_buffer)

    def test_bool_and_int(self, _capture_to_buffer):
        probe(torch.arange(100) < 25)
        assert "25.0% True" in last_line(_capture_to_buffer)
        probe(torch.tensor([3, 3, 9] * 5))
        assert "unique=2 ∈[3, 9]" in last_line(_capture_to_buffer)

    def test_diff_bf16(self, _capture_to_buffer):
        a = torch.randn(32).to(torch.bfloat16)
        probe.diff(a, a.clone())
        assert "identical" in _capture_to_buffer.getvalue()

    def test_rope_example(self, _capture_to_buffer):
        idx = torch.arange(0, 8, 2, dtype=torch.float64)
        pb(idx)
        out = last_line(_capture_to_buffer)
        assert "idx: float64 (4) [0, 2, 4, 6]" in out

    def test_preview_head_tail(self, _capture_to_buffer):
        probe(torch.arange(320, dtype=torch.float32).reshape(1, 5, 64))
        assert preview_line(_capture_to_buffer).strip() == (
            "↳ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, ..., "
            "310, 311, 312, 313, 314, 315, 316, 317, 318, 319]"
        )

    def test_preview_bf16_noncontiguous(self, _capture_to_buffer):
        x = torch.arange(64, dtype=torch.float32).reshape(8, 8).t().to(torch.bfloat16)
        probe(x, preview=2)
        assert preview_line(_capture_to_buffer).strip() == "↳ [0, 8, ..., 55, 63]"


# ─── v1.3.0: first/last value preview ────────────────────────────────────────

class TestPreview:
    def test_head_and_tail(self, _capture_to_buffer):
        probe(np.arange(320, dtype=np.float32).reshape(1, 5, 64))
        out = _capture_to_buffer.getvalue()
        lines = out.strip().split("\n")
        assert len(lines) == 2
        assert "320 params" in lines[0] and "μ=" in lines[0]
        assert lines[1] == (
            "  ↳ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, ..., "
            "310, 311, 312, 313, 314, 315, 316, 317, 318, 319]"
        )

    def test_few_values_shows_all_nested(self, _capture_to_buffer):
        probe(np.arange(12).reshape(3, 4))  # 8 < 12 <= 20 → all values, no ellipsis
        assert preview_line(_capture_to_buffer).strip() == (
            "↳ [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]"
        )

    def test_small_tensor_has_no_preview(self, _capture_to_buffer):
        probe(np.arange(4.0))
        assert "↳" not in _capture_to_buffer.getvalue()

    def test_float_formatting(self, _capture_to_buffer):
        x = np.full(100, 0.123456789)
        x[-1] = float("nan")
        probe(x, preview=2)
        assert preview_line(_capture_to_buffer).strip() == "↳ [0.1235, 0.1235, ..., 0.1235, nan]"

    def test_per_call_count(self, _capture_to_buffer):
        probe(np.arange(100), preview=3)
        assert preview_line(_capture_to_buffer).strip() == "↳ [0, 1, 2, ..., 97, 98, 99]"

    def test_preview_kwarg_not_a_name(self, _capture_to_buffer):
        probe(np.arange(100), 42, preview=3)
        out = _capture_to_buffer.getvalue()
        assert "preview=" not in out
        assert "42 = 42" in out

    def test_off_per_call(self, _capture_to_buffer):
        probe(np.arange(100), preview=0)
        assert "↳" not in _capture_to_buffer.getvalue()

    def test_off_globally(self, _capture_to_buffer, monkeypatch):
        monkeypatch.setattr(probe_config, "preview", 0)
        probe(np.arange(100))
        assert "↳" not in _capture_to_buffer.getvalue()

    def test_multi_value_indented(self, _capture_to_buffer):
        probe(np.arange(100), np.arange(50), preview=1)
        lines = _capture_to_buffer.getvalue().strip().split("\n")
        assert lines[1].startswith("  ") and "(100)" in lines[1]
        assert lines[2] == "    ↳ [0, ..., 99]"
        assert lines[4] == "    ↳ [0, ..., 49]"

    def test_watch_return_has_preview(self, _capture_to_buffer):
        @probe.watch
        def double(x):
            return x * 2

        double(np.arange(100))
        assert preview_line(_capture_to_buffer).strip().startswith("↳ [0, 2, 4")

    def test_bool_preview(self, _capture_to_buffer):
        m = np.zeros(100, dtype=bool)
        m[:2] = True
        probe(m, preview=3)
        assert preview_line(_capture_to_buffer).strip() == "↳ [True, True, False, ..., False, False, False]"


# ─── v1.4.0: configure() + Jupyter cell_only ────────────────────────────────

class TestConfigure:
    def test_sets_options(self, _capture_to_buffer, monkeypatch):
        monkeypatch.setattr(probe_config, "preview", probe_config.preview)
        monkeypatch.setattr(probe_config, "cell_only", probe_config.cell_only)
        pb.configure(preview=2, cell_only=True)
        assert probe_config.preview == 2
        assert probe_config.cell_only is True

    def test_unknown_option_raises(self):
        with pytest.raises(TypeError, match="jupyter"):
            pb.configure(jupyter=True)

    def test_cell_only_is_noop_outside_ipython(self, _capture_to_buffer, monkeypatch):
        monkeypatch.setattr(probe_config, "cell_only", True)
        probe(42)
        assert "42" in last_line(_capture_to_buffer)


try:
    from IPython.core.interactiveshell import InteractiveShell
except ImportError:  # pragma: no cover
    InteractiveShell = None

needs_ipython = pytest.mark.skipif(InteractiveShell is None, reason="IPython not installed")


def _imported_helper(x):
    """Lives in a .py file — stands in for a user's model.py."""
    probe(x, tag="PYFILE")
    return x


@pytest.fixture
def shell(monkeypatch, tmp_path):
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path))
    sh = InteractiveShell.instance()
    sh.user_ns["helper"] = _imported_helper
    run_cell(sh, "from probe_inspect import pb")
    yield sh
    InteractiveShell.clear_instance()


def run_cell(sh, code: str) -> int:
    """Run code as a real notebook cell; return its In[N] number."""
    n = sh.execution_count
    sh.run_cell(code, store_history=True).raise_error()
    return n


DEF_F = "def f(x):\n    pb(x, tag='IN_F')\n    return x"


@needs_ipython
class TestJupyterCells:
    def test_label_names_defining_cell(self, _capture_to_buffer, shell):
        a = run_cell(shell, DEF_F)
        b = run_cell(shell, "f(1)\npb(2, tag='HERE')")
        out = _capture_to_buffer.getvalue()
        assert f"[Cell {a} L2 | f() | IN_F]" in out
        assert f"[Cell {b} L2 | HERE]" in out
        assert a != b

    def test_imported_file_label(self, _capture_to_buffer, shell):
        run_cell(shell, "helper(1)")
        assert "test_probe.py:" in _capture_to_buffer.getvalue()

    def test_default_shows_earlier_cells(self, _capture_to_buffer, shell):
        run_cell(shell, DEF_F)
        run_cell(shell, "f(1)")
        assert "IN_F" in _capture_to_buffer.getvalue()

    def test_cell_only_hides_earlier_cells(self, _capture_to_buffer, shell, monkeypatch):
        monkeypatch.setattr(probe_config, "cell_only", True)
        run_cell(shell, DEF_F)
        run_cell(shell, "f(1)\npb(2, tag='HERE')")
        out = _capture_to_buffer.getvalue()
        assert "HERE" in out
        assert "IN_F" not in out

    def test_cell_only_keeps_same_cell_functions(self, _capture_to_buffer, shell, monkeypatch):
        monkeypatch.setattr(probe_config, "cell_only", True)
        run_cell(shell, "def g(x):\n    pb(x, tag='SAME')\ng(1)")
        assert "SAME" in _capture_to_buffer.getvalue()

    def test_cell_only_hides_imported_files(self, _capture_to_buffer, shell, monkeypatch):
        monkeypatch.setattr(probe_config, "cell_only", True)
        run_cell(shell, "helper(1)")
        assert "PYFILE" not in _capture_to_buffer.getvalue()

    def test_cell_only_rerun_defining_cell(self, _capture_to_buffer, shell, monkeypatch):
        monkeypatch.setattr(probe_config, "cell_only", True)
        run_cell(shell, DEF_F + "\nf(1)")
        assert "IN_F" in _capture_to_buffer.getvalue()

    def test_cell_only_exec_in_cell(self, _capture_to_buffer, shell, monkeypatch):
        monkeypatch.setattr(probe_config, "cell_only", True)
        run_cell(shell, "exec(\"pb(1, tag='EXEC')\")")
        assert "EXEC" in _capture_to_buffer.getvalue()

    def test_cell_only_returns_value(self, _capture_to_buffer, shell, monkeypatch):
        monkeypatch.setattr(probe_config, "cell_only", True)
        run_cell(shell, "def h(x):\n    return pb(x) * 2")
        run_cell(shell, "result = h(21)")
        assert shell.user_ns["result"] == 42
        assert _capture_to_buffer.getvalue() == ""

    def test_cell_only_watch(self, _capture_to_buffer, shell, monkeypatch):
        monkeypatch.setattr(probe_config, "cell_only", True)
        run_cell(shell, "@pb.watch(tag='OLD')\ndef w(x):\n    return x")
        run_cell(shell, "w(1)")
        assert "OLD" not in _capture_to_buffer.getvalue()
        run_cell(shell, "@pb.watch(tag='NEW')\ndef w2(x):\n    return x\nw2(1)")
        assert "NEW" in _capture_to_buffer.getvalue()

    def test_cell_only_diff(self, _capture_to_buffer, shell, monkeypatch):
        monkeypatch.setattr(probe_config, "cell_only", True)
        run_cell(shell, "import numpy as np\ndef cmp(a):\n    pb.diff(a, a)")
        run_cell(shell, "cmp(np.ones(4))")
        assert "identical" not in _capture_to_buffer.getvalue()
        run_cell(shell, "pb.diff(np.ones(4), np.ones(4))")
        assert "identical" in _capture_to_buffer.getvalue()

    @needs_torch
    def test_cell_only_hooks(self, _capture_to_buffer, shell, monkeypatch):
        monkeypatch.setattr(probe_config, "cell_only", True)
        run_cell(shell, "import torch\nm = torch.nn.Sequential(torch.nn.Linear(4, 4))\nhs = pb.hooks(m)")
        run_cell(shell, "m(torch.ones(2, 4))")
        assert "output" not in _capture_to_buffer.getvalue()
        run_cell(shell, "hs2 = pb.hooks(m, tag='NOW')\nm(torch.ones(2, 4))")
        assert "[NOW | 0] output" in _capture_to_buffer.getvalue()
