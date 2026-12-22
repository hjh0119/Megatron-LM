# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Straight-through fake-quant helpers that mirror vLLM's DeepSeek-V4.1 caches and GEMMs."""

import logging
import os

import torch

logger = logging.getLogger('mcore_bridge')

_LOGGED = False


def v41_fake_qat_enabled() -> bool:
    """Whether V4.1 trainer forwards emulate vLLM's low-precision QDQ operators."""
    return os.getenv('MCORE_BRIDGE_V41_FAKE_QAT', '') in ('1', 'true', 'True')


def _log_enabled_once():
    global _LOGGED
    if not _LOGGED:
        _LOGGED = True
        logger.info('DeepSeek-V4.1 fake QAT/QDQ forward rounding enabled '
                    '(MCORE_BRIDGE_V41_FAKE_QAT=1)')


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, fn):
        return fn(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def _mxfp8_qdq_forward(x: torch.Tensor, amax_floor: float = 1e-4) -> torch.Tensor:
    """MXFP8 round-trip: per-32 detached E8M0 scale + E4M3 values, matching vLLM cache writes."""
    orig_shape = x.shape
    xf = x.float().reshape(*orig_shape[:-1], -1, 32)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(amax_floor)
    exponent = torch.ceil(torch.log2(amax / 448.0))
    scale = torch.exp2(exponent)
    q = torch.clamp(xf / scale, -448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).to(x.dtype).reshape(orig_shape)


def _nvfp4_qdq_forward(x: torch.Tensor) -> torch.Tensor:
    """NVFP4 compressed-latent round-trip: per-16 E4M3 scale + E2M1 values (vLLM 288B record)."""
    orig_shape = x.shape
    xf = x.float().reshape(*orig_shape[:-1], -1, 16)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax * (1.0 / 6.0)).clamp(1.0 / 512.0, 448.0).to(torch.float8_e4m3fn).float()
    scaled = torch.clamp(xf / scale, -6.0, 6.0)
    mag = scaled.abs()
    step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
    qmag = torch.round(mag / step) * step
    q = torch.where(scaled < 0, -qmag, qmag)
    return (q * scale).to(x.dtype).reshape(orig_shape)


def _fp8_indexer_qdq_forward(x: torch.Tensor) -> torch.Tensor:
    """Per-token FP8 indexer cache round-trip (128-wide block, power-of-two scale, floor 1e-4)."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    exponent = torch.ceil(torch.log2(amax / 448.0))
    scale = torch.exp2(exponent)
    q = torch.clamp(xf / scale, -448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * scale).to(x.dtype)


def mxfp8_kv_qdq(x: torch.Tensor) -> torch.Tensor:
    """Sliding-window KV cache MXFP8 QDQ (all 512 dims after RoPE)."""
    if not v41_fake_qat_enabled():
        return x
    _log_enabled_once()
    return _StraightThrough.apply(x, lambda t: _mxfp8_qdq_forward(t, 1e-4))


def nvfp4_compressed_kv_qdq(x: torch.Tensor) -> torch.Tensor:
    """Compressed-latent NVFP4 QDQ after RoPE."""
    if not v41_fake_qat_enabled():
        return x
    _log_enabled_once()
    return _StraightThrough.apply(x, _nvfp4_qdq_forward)


def fp8_indexer_qdq(x: torch.Tensor) -> torch.Tensor:
    """Indexer Q/K FP8 cache QDQ."""
    if not v41_fake_qat_enabled():
        return x
    _log_enabled_once()
    return _StraightThrough.apply(x, _fp8_indexer_qdq_forward)


def mxfp8_activation_qdq(x: torch.Tensor) -> torch.Tensor:
    """Attention-output MXFP8 cast QDQ consumed by wo_a."""
    if not v41_fake_qat_enabled():
        return x
    _log_enabled_once()
    return _StraightThrough.apply(x, lambda t: _mxfp8_qdq_forward(t, 1e-38))
