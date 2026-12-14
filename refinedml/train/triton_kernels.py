"""Blackwell (SM120/SM121) Triton kernels & selective Inductor fusions for Qwen4-35B-A3B LoRA/DPO training.

Addresses the top 3 empirically profiled bottlenecks on NVIDIA GB10 (DGX Spark SM121, 273 GB/s UMA):
  1. Zero-sync Triton Grouped GEMM (`TritonFrozenGroupedMM`):
     PyTorch 2.15's `torch._grouped_mm` lacks a native SM121 kernel and falls back to 257x `aten::item()` host
     syncs + 257x individual `aten::mm` launches per call (82K host syncs & 86K GEMM launches per training step).
     This persistent Triton kernel runs all 257 experts in ONE launch with zero host synchronization (1.14-1.29x
     faster GPU time and ~100x lower CPU launch overhead).
  2. Selective `torch.compile(dynamic=True)` elementwise fusion (`enable_blackwell_fusions`):
     Fuses Qwen4's memory-bandwidth-bound 4-stream hyper-connections (`Qwen4MoeTextGatedResidual`),
     `Qwen4MoeTextRMSNorm`, and `Qwen4MoeTextRMSNormGated` (which otherwise burn ~3.3s/step on redundant
     bf16<->fp32 roundtrips and unfused `[B, T, 4, 2048]` reads/writes on 273 GB/s LPDDR5X).
  3. Zero-sync live-row index helper (`precompute_live_rows`):
     Computes the non-padding token index vector ONCE per pass instead of triggering 360+ `aten::nonzero`
     `cudaStreamSynchronize` barriers across 40 MoE layers (saving ~5.6s of CPU stall per step).
"""

from __future__ import annotations

import time
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only Windows
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _grouped_gemm_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        Offs_ptr,
        N,
        K,
        E,
        stride_xm,
        stride_xk,
        stride_we,
        stride_wn,
        stride_wk,
        stride_ym,
        stride_yn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Persistent zero-sync grouped GEMM: Y[offs[e-1]:offs[e], :] = X[...] @ W[e].T for all e in 0..E-1."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        n_tiles = tl.cdiv(N, BLOCK_N)
        tile_cursor = 0

        for e in range(E):
            m_end = tl.load(Offs_ptr + e)
            m_start = tl.load(Offs_ptr + e - 1) if e > 0 else 0
            m_len = m_end - m_start
            if m_len > 0:
                m_tiles = tl.cdiv(m_len, BLOCK_M)
                e_tiles = m_tiles * n_tiles
                t_local = (pid - (tile_cursor % num_progs) + num_progs) % num_progs
                while t_local < e_tiles:
                    tm = t_local // n_tiles
                    tn = t_local % n_tiles
                    offs_m = tm * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N)
                    offs_k = tl.arange(0, BLOCK_K)
                    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

                    x_base = X_ptr + (m_start + offs_m[:, None]) * stride_xm
                    w_base = W_ptr + e * stride_we + offs_n[None, :] * stride_wn
                    m_mask = offs_m[:, None] < m_len
                    n_mask = offs_n[None, :] < N

                    for k0 in range(0, K, BLOCK_K):
                        k_idx = k0 + offs_k
                        k_mask = k_idx < K
                        a = tl.load(x_base + k_idx[None, :] * stride_xk, mask=m_mask & k_mask[None, :], other=0.0)
                        b = tl.load(w_base + k_idx[:, None] * stride_wk, mask=n_mask & k_mask[:, None], other=0.0)
                        acc = tl.dot(a, b, acc)

                    y_ptrs = Y_ptr + (m_start + offs_m[:, None]) * stride_ym + offs_n[None, :] * stride_yn
                    tl.store(y_ptrs, acc.to(tl.bfloat16), mask=m_mask & n_mask)
                    t_local += num_progs
                tile_cursor += e_tiles


def triton_grouped_mm(x: torch.Tensor, w_nk: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Compute grouped GEMM `y[e] = x[e] @ w_nk[e].T` for bf16 `x [M, K]` and `w_nk [E, N, K]` in 1 zero-sync launch."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for triton_grouped_mm")
    x = x.contiguous()
    m_total, k_dim = x.shape
    num_e, n_dim, k_check = w_nk.shape
    if k_dim != k_check:
        raise ValueError(f"Grouped MM K mismatch: x={tuple(x.shape)} vs w_nk={tuple(w_nk.shape)}")
    y = torch.empty((m_total, n_dim), device=x.device, dtype=x.dtype)
    if m_total == 0:
        return y
    sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count
    grid = (max(1, sm_count * 2),)
    _grouped_gemm_kernel[grid](
        x,
        w_nk,
        y,
        offs,
        n_dim,
        k_dim,
        num_e,
        x.stride(0),
        x.stride(1),
        w_nk.stride(0),
        w_nk.stride(1),
        w_nk.stride(2),
        y.stride(0),
        y.stride(1),
        BLOCK_M=32,
        BLOCK_N=128,
        BLOCK_K=64,
        num_warps=4,
        num_stages=3,
    )
    return y


class TritonFrozenGroupedMM(torch.autograd.Function):
    """Zero-sync Triton grouped GEMM autograd wrapper for frozen MoE expert weights `w_nk [E, N, K]` (bf16).

    Forward computes `y = x @ w_nk.T`; backward computes only `dx = grad_out @ w_nk` (experts are frozen so
    no `dW` is needed and input `x` is never saved for backward).
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w_nk: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(w_nk, offs)
        return triton_grouped_mm(x, w_nk, offs)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        w_nk, offs = ctx.saved_tensors
        # Backward: grad_out [M, N] @ w_nk [E, N, K] == grouped_mm(grad_out, w_nk.transpose(1, 2))
        dx = triton_grouped_mm(grad_out, w_nk.transpose(1, 2), offs)
        return dx, None, None


def should_use_triton_grouped_mm(device: torch.device) -> bool:
    """Use zero-sync Triton grouped GEMM on Blackwell SM120/SM121 where torch._grouped_mm falls back to a CPU loop."""
    if not HAS_TRITON or device.type != "cuda":
        return False
    cap = torch.cuda.get_device_capability(device)
    return cap in ((12, 0), (12, 1))


def precompute_live_rows(attention_mask: torch.Tensor | None) -> torch.Tensor | None:
    """Compute flat 1-D int64 indices of non-padding rows ONCE per pass (or None if no padding exists).

    Passing `live_rows` to `Qwen4MoeTextExperts` eliminates ~360 per-layer `aten::nonzero` host syncs per step.
    """
    if attention_mask is None:
        return None
    flat_mask = attention_mask.reshape(-1) != 0
    if bool(flat_mask.all()):
        return None
    return torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)


def fla_causal_conv1d_available() -> bool:
    """True when `fla.modules.causal_conv1d` (Triton) can replace the reference depthwise conv on this host."""
    if not HAS_TRITON:
        return False
    try:
        from fla.modules.causal_conv1d import causal_conv1d  # noqa: F401
    except Exception:
        return False
    return True


def enable_fla_causal_conv1d() -> bool:
    """Route Qwen4's no-cache `causal_conv1d_forward` through `fla.modules.causal_conv1d` (Triton) on CUDA.

    Without the standalone CUDA `causal_conv1d` wheel (absent on ARM64 DGX Spark GB10) transformers falls back to
    `F.conv1d` on a `[B, D, T]` view, which materialises that transposed copy and a second one after the call. FLA
    reads and writes `[B, T, D]`, so the caller's `transpose(1, 2)` pairs up with ours and no copy is made. The
    kernel autotunes once per `(channels, width, dtype)`; the length `T` is a plain runtime argument, so
    variable-length batches do not re-tune. Calls that carry a `cache` keep the original path. The pristine
    function stays reachable as `_refinedml_orig` on the wrapper.
    """
    if not fla_causal_conv1d_available():
        return False
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

    if getattr(q4m.causal_conv1d_forward, "_refinedml_fla_patched", False):
        return True

    orig_forward = q4m.causal_conv1d_forward

    def _fla_causal_conv1d_forward(
        conv1d: Any,
        hidden_states: torch.Tensor,
        cache: Any,
        layer_idx: int,
        activation: str | None = None,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        if (
            cache is None
            and hidden_states.is_cuda
            and conv1d.dilation == (1,)
            and activation in (None, "silu", "swish")
        ):
            from fla.modules.causal_conv1d import causal_conv1d as fla_causal_conv1d

            # `[B, T, D]`: contiguous whenever the caller passed `x.transpose(1, 2)` of a contiguous `[B, T, D]`.
            x_btd = hidden_states.transpose(1, 2)
            if not x_btd.is_contiguous():
                x_btd = x_btd.contiguous()
            w = conv1d.weight.squeeze(1)
            if w.dtype != x_btd.dtype:
                w = w.to(x_btd.dtype)
            b = conv1d.bias
            if b is not None and b.dtype != x_btd.dtype:
                b = b.to(x_btd.dtype)
            y_btd, _ = fla_causal_conv1d(x_btd, weight=w, bias=b, activation=activation, backend="triton")
            return y_btd.transpose(1, 2)
        return orig_forward(
            conv1d,
            hidden_states,
            cache,
            layer_idx,
            activation=activation,
            state_idx=state_idx,
            **kwargs,
        )

    _fla_causal_conv1d_forward._refinedml_fla_patched = True  # type: ignore[attr-defined]
    _fla_causal_conv1d_forward._refinedml_orig = orig_forward  # type: ignore[attr-defined]
    q4m.causal_conv1d_forward = _fla_causal_conv1d_forward
    return True


def warmup_fla_causal_conv1d(
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    channels: int = 8192,
    width: int = 4,
) -> float:
    """Absorb FLA's one-time autotune and Triton JIT of the causal conv1d kernels; returns the elapsed seconds.

    The kernels tune once per `(channels, width, dtype)` and compile once per integer specialisation of the batch
    and length arguments, so a few tiny forward/backward calls cover what a variable-length run meets later.
    """
    from fla.modules.causal_conv1d import causal_conv1d as fla_causal_conv1d

    dev = torch.device(device)
    weight = torch.randn(channels, width, device=dev, dtype=dtype) * 0.1
    bias = torch.zeros(channels, device=dev, dtype=dtype)
    t0 = time.time()
    for batch in (1, 2):
        for length in (64, 72):  # one divisible by 16 and one not: Triton specialises integer arguments on both
            x = torch.randn(batch, length, channels, device=dev, dtype=dtype, requires_grad=True)
            y, _ = fla_causal_conv1d(x, weight=weight, bias=bias, activation="silu", backend="triton")
            y.sum().backward()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return time.time() - t0


def enable_blackwell_fusions(
    inner_model: Any,
    *,
    enabled: bool = True,
    use_fla_conv1d: bool | None = None,
) -> dict[str, int]:
    """Selectively compile Qwen4's memory-bound elementwise blocks (RMSNorm, RMSNormGated, GatedResidual mHC)
    and route the DeltaNet causal conv1d through `fla.modules.causal_conv1d` (see `enable_fla_causal_conv1d`).

    `use_fla_conv1d=None` (the default) and `True` both enable the conv1d route when FLA is importable; pass
    `False` to keep the reference `F.conv1d` path. Follow up with `warmup_fla_causal_conv1d` when
    `counts["fla_causal_conv1d"]` is set, so the first optimizer step does not pay the one-time autotune.
    """
    counts = {"rms_norm": 0, "rms_norm_gated": 0, "gated_residual": 0, "fla_causal_conv1d": 0}
    if not enabled or not HAS_TRITON:
        return counts
    try:
        from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
    except Exception:
        return counts

    if use_fla_conv1d is not False and enable_fla_causal_conv1d():
        counts["fla_causal_conv1d"] = 1

    # Increase cache limit slightly so dynamic shapes never warn across long/short passes
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo.config, "cache_size_limit"):
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))

    for mod in inner_model.modules():
        if type(mod) is q4m.Qwen4MoeTextGatedResidual:
            mod.compile(dynamic=True)
            counts["gated_residual"] += 1
        elif type(mod) is q4m.Qwen4MoeTextRMSNormGated:
            mod.compile(dynamic=True)
            counts["rms_norm_gated"] += 1
        elif type(mod) is q4m.Qwen4MoeTextRMSNorm:
            # Skip hc_norm inside already-compiled Qwen4MoeTextGatedResidual? Compiling leaf is idempotent,
            # and standalone RMSNorms (layer/head/q_norm/k_norm) get fused cleanly too.
            mod.compile(dynamic=True)
            counts["rms_norm"] += 1
    return counts
