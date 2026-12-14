"""Parity and autotune checks for the FLA causal conv1d route of the DeltaNet short convolution.

Runs only where CUDA, Triton and FLA are available (the training hosts); elsewhere the whole module is skipped.
Run it with output enabled to see the per-call latency report: ``pytest -q -s tests/test_fla_causal_conv1d.py``.
"""

from __future__ import annotations

import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("fla")
pytest.importorskip("transformers")

if not torch.cuda.is_available():
    pytest.skip("FLA causal conv1d route is CUDA-only", allow_module_level=True)

from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m  # noqa: E402

from refinedml.train.triton_kernels import enable_fla_causal_conv1d, warmup_fla_causal_conv1d  # noqa: E402

# Qwen4-35B-A3B DeltaNet short conv: `key_dim * 2 + value_dim` channels and `linear_conv_kernel_dim` taps.
CHANNELS, WIDTH = 16 * 128 * 2 + 32 * 128, 4
DTYPE = torch.bfloat16


@pytest.fixture(scope="module")
def patched():
    assert enable_fla_causal_conv1d()
    warmup_fla_causal_conv1d("cuda", DTYPE, CHANNELS, WIDTH)
    return q4m.causal_conv1d_forward


def _conv(dtype: torch.dtype, dilation: int = 1) -> torch.nn.Conv1d:
    torch.manual_seed(0)
    conv = torch.nn.Conv1d(CHANNELS, CHANNELS, WIDTH, groups=CHANNELS, bias=True, dilation=dilation)
    with torch.no_grad():
        conv.weight.normal_(0.0, 0.05)
        conv.bias.normal_(0.0, 0.05)
    return conv.to(device="cuda", dtype=dtype)


def _run(fn, base: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One forward+backward through `fn` the way DeltaNet calls it: `[B, D, T]` view in, contiguous `[B, T, D]` out."""
    conv = _conv(base.dtype)
    x_btd = base.clone().requires_grad_(True)
    y_btd = fn(conv, x_btd.transpose(1, 2), None, 0, activation="silu").transpose(1, 2)
    y_btd.float().square().sum().backward()
    return y_btd.detach().clone(), x_btd.grad.detach().clone(), conv.weight.grad.detach().clone()


def _autotuner_cache(kernel):
    """The tuned-config cache of a Triton kernel, unwrapping the heuristic/dispatch layers FLA stacks on it."""
    node = kernel
    for _ in range(4):
        if isinstance(getattr(node, "cache", None), dict):
            return node.cache
        node = getattr(node, "fn", None)
    pytest.skip("FLA autotuner does not expose its tuned-config cache")


@pytest.mark.parametrize(
    ("batch", "length", "dtype"), [(2, 392, DTYPE), (1, 1024, DTYPE), (3, 72, DTYPE), (2, 392, torch.float32)]
)
def test_route_matches_reference_forward_and_backward(patched, batch: int, length: int, dtype: torch.dtype) -> None:
    base = torch.randn(batch, length, CHANNELS, device="cuda", dtype=dtype)
    reference = _run(patched._refinedml_orig, base)
    route = _run(patched, base)
    for name, want, got in zip(("output", "dx", "dweight"), reference, route, strict=True):
        print(f"  {dtype!s:16} ({batch}, {length}): {name:8} max|diff|={(got.float() - want.float()).abs().max():.3e}")
    if dtype == torch.float32:
        # Same algorithm: everything, the weight gradient included, agrees to fp32 round-off.
        for want, got in zip(reference, route, strict=True):
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
        return
    # bf16 in and out with fp32 accumulation on both paths: a few bf16 ulps of the ~0.05-magnitude outputs.
    torch.testing.assert_close(route[0], reference[0], rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(route[1], reference[1], rtol=2e-2, atol=2e-3)
    # The weight gradient sums over every token and the two paths add in a different order, so entries that nearly
    # cancel differ by a few bf16 ulps of the largest entry. Training never reads it: the conv is frozen.
    ulp = torch.finfo(dtype).eps
    scale = max(1.0, reference[2].abs().max().item())
    torch.testing.assert_close(route[2], reference[2], rtol=2 * ulp, atol=4 * ulp * scale)


def test_variable_lengths_reuse_one_tuned_config(patched) -> None:
    from fla.modules.causal_conv1d import ops

    kernels = (ops.causal_conv1d_fwd_kernel, ops.causal_conv1d_bwd_kernel)
    # The autotuner keys on (channels, width, dtypes) only: one entry per dtype set, whatever ran before this test.
    before = {len(_autotuner_cache(kernel)) for kernel in kernels}
    assert before and all(n >= 1 for n in before)

    conv = _conv(DTYPE)
    for length in (96, 160, 392, 1024, 2048, 4096, 8192):
        x_btd = torch.randn(1, length, CHANNELS, device="cuda", dtype=DTYPE, requires_grad=True)
        y = patched(conv, x_btd.transpose(1, 2), None, 0, activation="silu")
        y.transpose(1, 2).float().sum().backward()
    # Seven different lengths must not add a tuned config to either kernel.
    assert {len(_autotuner_cache(kernel)) for kernel in kernels} == before


def test_unsupported_calls_fall_back_to_the_reference(patched) -> None:
    base = torch.randn(2, 128, CHANNELS, device="cuda", dtype=DTYPE)
    reference = patched._refinedml_orig
    with torch.no_grad():
        # An activation FLA does not implement, and a dilated conv, both take the pristine path.
        assert torch.equal(
            patched(_conv(DTYPE), base.transpose(1, 2), None, 0, activation="gelu"),
            reference(_conv(DTYPE), base.transpose(1, 2), None, 0, activation="gelu"),
        )
        assert torch.equal(
            patched(_conv(DTYPE, dilation=2), base.transpose(1, 2), None, 0, activation="silu"),
            reference(_conv(DTYPE, dilation=2), base.transpose(1, 2), None, 0, activation="silu"),
        )


def test_report_per_call_latency(patched) -> None:
    print("\nshape (B, T)      reference ms   fla ms   speedup   (forward+backward, 10-call mean)")
    for batch, length in ((8, 392), (1, 2048), (1, 8192), (1, 15716)):
        base = torch.randn(batch, length, CHANNELS, device="cuda", dtype=DTYPE)
        ms: dict[str, float] = {}
        for name, fn in (("reference", patched._refinedml_orig), ("fla", patched)):
            for _ in range(3):
                _run(fn, base)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                _run(fn, base)
            torch.cuda.synchronize()
            ms[name] = (time.perf_counter() - t0) * 100.0
        print(f"({batch}, {length:<6}) {ms['reference']:13.2f} {ms['fla']:8.2f} {ms['reference'] / ms['fla']:8.2f}x")
