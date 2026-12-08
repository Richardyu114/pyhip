# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Weight preparation (weight-static: run once per weight at load time).

Input = the standard aiter mxfp4 MoE preshuffle (what aiter's a16w4 / a8w4 paths
consume):
  w1       [E, 2I, H/2]  fp4x2 / uint8, rows [gate (I); up (I)], preshuffled with
                         ``shuffle_weight_a16w4(w1, 16, False)``
  w2       [E, H, I/2]   fp4x2 / uint8, ``shuffle_weight_a16w4(w2, 16, False)``
  w*_scale e8m0 per 1x32 K group, ``shuffle_scale_a16w4(s, E, False)``
``shuffle_mxfp4`` does that from unshuffled checkpoint tensors.

Output (one dict for every kernel, TP and EP): the "fd2" fast-decode form
  w1, w2            nibble order k0..k7 -> (k_j | k_{j+4} << 4) per dword, -0 -> +0,
                    W of groups that decode to 0 (scale <= channel max - 12) zeroed
  w1_scale,         flat bytes. Per 32-K group: min(channel max code - group code, 11)
  w2_scale          * 8, followed by the weight's per-channel max codes (int32 [E*2I] /
                    [E*H]); the TP gemm2 / fused kernels read W2's at that offset
  w1_exp, w2_exp    per-output-channel max e8m0 code (int32 [E, 2I] / [E, H]): views
                    into the tails of ``w1_scale`` / ``w2_scale`` (no copy)
  w1_fast_dec, w2_fast_dec = 2
Bit-exact with decoding the original weights (``doc-mimo`` README section 7).

The four tensors are the whole of it: ``weight_dict`` rebuilds the dict from them, so
they can travel as the ``w1, w2, w1_scale, w2_scale`` arguments of another API
(aiter's ``fused_moe``, which runs these kernels as one of its backends).
"""

import torch

from ._vendor.a8w4_ops import channel_exponents
from .kernels.tp_gemm1 import prep_w1_fast

FAST_DEC = 2
# Weight bytes ``_prepare`` transforms at a time: the transform takes about 10 times its
# input in scratch memory, and a model's experts are loaded when it runs.
PREP_CHUNK_BYTES = 64 << 20


def prepare_weights(w1, w2, w1_scale, w2_scale):
    """Preshuffled mxfp4 W1 / W2 + preshuffled e8m0 scales -> the weight dict used by
    ``a8w4_moe`` (see the module docstring). Shapes: w1 [E, 2I, H/2], w2 [E, H, I/2]."""
    E, n2, hk = w1.shape
    assert w2.shape[0] == E and w2.shape[1] == hk * 2 and w2.shape[2] * 2 == n2 // 2, (
        w1.shape, w2.shape)
    w1, w1_scale = _prepare(w1, w1_scale)
    w2, w2_scale = _prepare(w2, w2_scale)
    return weight_dict(w1, w2, w1_scale, w2_scale)


def _prepare(w, scale):
    """One preshuffled weight [E, N, K/2] and its scales -> (the fd2 weight, its scale
    bytes followed by the per-channel exponents), written a few experts at a time
    into tensors of the final size."""
    w_u8 = w.contiguous().view(torch.uint8)
    s_u8 = scale.view(torch.uint8).contiguous().view(-1)
    experts = w_u8.shape[0]
    group_bytes = _group_scale_bytes(w_u8)
    assert s_u8.numel() == group_bytes, (s_u8.numel(), group_bytes)
    exp = channel_exponents(w_u8, s_u8)  # from the ORIGINAL scales
    wf = torch.empty_like(w_u8)
    sf = torch.empty(group_bytes + 4 * exp.numel(), dtype=torch.uint8, device=w_u8.device)
    sf[group_bytes:].view(torch.int32).copy_(exp.view(-1))
    per_expert = group_bytes // experts
    step = max(1, PREP_CHUNK_BYTES // (w_u8.numel() // experts))
    for e0 in range(0, experts, step):
        e1 = min(e0 + step, experts)
        scales = slice(e0 * per_expert, e1 * per_expert)
        wf[e0:e1], sf[scales] = prep_w1_fast(w_u8[e0:e1], s_u8[scales], exp[e0:e1], FAST_DEC)
    return wf, sf


def _group_scale_bytes(w):
    """Bytes of the per-group scales of ``w`` [E, N, K/2]: aiter's scale shuffle pads
    the K / 32 groups of a channel to a multiple of 8."""
    experts, n, kp = w.shape
    return experts * n * ((kp * 2 + 255) // 256) * 8


def is_prepared(w1, w2, w1_scale, w2_scale):
    """Whether the four tensors are in the ``prepare_weights`` layout: flat byte scales
    with 4 more bytes per output channel (its exponent) than aiter's own layouts."""
    return all(
        torch.is_tensor(s) and s.dtype == torch.uint8 and s.dim() == 1 and w.dim() == 3
        and s.numel() == _group_scale_bytes(w) + 4 * w.shape[0] * w.shape[1]
        for w, s in ((w1, w1_scale), (w2, w2_scale)))


def weight_dict(w1, w2, w1_scale, w2_scale):
    """The ``prepare_weights`` dict of its four tensors (``is_prepared``); no copy."""
    out = dict(w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale, w1_fast_dec=FAST_DEC,
               w2_fast_dec=FAST_DEC)
    for name, w, s in (("w1_exp", w1, w1_scale), ("w2_exp", w2, w2_scale)):
        # the offset is a multiple of 8, so the int32 view of the tail is aligned
        out[name] = s[_group_scale_bytes(w):].view(torch.int32).view(w.shape[:2])
    return out


def shuffle_mxfp4(w1q, w1s, w2q, w2s):
    """Unshuffled mxfp4 checkpoint tensors -> the preshuffled inputs of
    ``prepare_weights`` (uses aiter's shuffles).
    w1q [E, 2I, H/2] u8, w1s [E, 2I, H/32] e8m0, w2q [E, H, I/2], w2s [E, H, I/32]."""
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    E = w1q.shape[0]
    return (shuffle_weight_a16w4(w1q, 16, False),
            shuffle_weight_a16w4(w2q, 16, False),
            shuffle_scale_a16w4(w1s.reshape(-1, w1s.shape[-1]), E, False),
            shuffle_scale_a16w4(w2s.reshape(-1, w2s.shape[-1]), E, False))


def weight_shape(W):
    """(experts, model_dim H, inter_dim I) of a prepared weight dict."""
    E, H, ik = W["w2"].shape
    return E, H, ik * 2
