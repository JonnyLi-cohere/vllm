# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton kernels for the Cohere ASR v2 Conformer encoder."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["N", "stride_r", "stride_x", "stride_o"])
def _fused_scaled_add_rms_norm_kernel(
    residual_ptr,
    x_ptr,
    weight_ptr,
    out_ptr,
    N,
    stride_r,
    stride_x,
    stride_o,
    scale,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= N:
        return

    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    r_ptrs = residual_ptr + row * stride_r + offs
    x_ptrs = x_ptr + row * stride_x + offs

    r = tl.load(r_ptrs, mask=mask, other=0.0)
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    r_f32 = r.to(tl.float32)
    x_f32 = x.to(tl.float32)
    new_r_f32 = r_f32 + x_f32 * scale if HAS_SCALE else r_f32 + x_f32

    # Round to residual dtype so residual stream matches unfused add+norm.
    new_r = new_r_f32.to(r.dtype)
    tl.store(r_ptrs, new_r, mask=mask)

    norm_in = new_r.to(tl.float32)
    mean_sq = tl.sum(norm_in * norm_in, axis=0) / D
    inv_rms = tl.rsqrt(mean_sq + eps)

    w = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = (norm_in * inv_rms * w).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_o + offs, out, mask=mask)


def fused_scaled_add_rms_norm(
    residual: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: float,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place `residual = residual + x * scale`, returning `RMSNorm(residual)`.

    Args:
        residual: Residual tensor of shape `(N, D)`, updated in place.
        x: Branch output of shape `(N, D)`.
        weight: RMSNorm weight of shape `(D,)`.
        scale: Residual scale factor (e.g. 0.5 for Macaron FFN, 1.0 otherwise).
        eps: RMSNorm epsilon.
        out: Optional preallocated output tensor of shape `(N, D)`.

    Returns:
        Normalized tensor of shape `(N, D)`.

    """
    N, D = residual.shape
    if out is None:
        out = torch.empty_like(residual)
    if N == 0:
        return out
    if residual.stride(-1) != 1 or x.stride(-1) != 1 or out.stride(-1) != 1:
        raise ValueError(
            "fused_scaled_add_rms_norm requires contiguous last dimension."
        )
    BLOCK_D = triton.next_power_of_2(D)
    num_warps = 2 if BLOCK_D <= 2048 else 4
    _fused_scaled_add_rms_norm_kernel[(N,)](
        residual,
        x,
        weight,
        out,
        N,
        residual.stride(0),
        x.stride(0),
        out.stride(0),
        float(scale),
        float(eps),
        D=D,
        BLOCK_D=BLOCK_D,
        HAS_SCALE=(scale != 1.0),
        num_warps=num_warps,
    )
    return out


@triton.jit(
    do_not_specialize=[
        "N",
        "stride_qkv_n",
        "stride_qkv_3",
        "stride_qkv_h",
        "stride_out_n",
        "stride_out_h",
        "stride_cs_t",
    ]
)
def _fused_qkv_qk_norm_rope_kernel(
    qkv_ptr,
    q_weight_ptr,
    k_weight_ptr,
    positions_ptr,
    cos_sin_ptr,
    q_out_ptr,
    k_out_ptr,
    N,
    stride_qkv_n,
    stride_qkv_3,
    stride_qkv_h,
    stride_out_n,
    stride_out_h,
    stride_cs_t,
    eps,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_QK_NORM: tl.constexpr,
):
    pid_n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_mask = n_offs < N

    d_offs = tl.arange(0, BLOCK_HALF).to(tl.int64)
    d_mask = d_offs < HALF_DIM
    mask_2d = n_mask[:, None] & d_mask[None, :]

    pos = tl.load(positions_ptr + n_offs, mask=n_mask, other=0).to(tl.int64)
    cs_base = pos[:, None] * stride_cs_t + d_offs[None, :]
    cos = tl.load(cos_sin_ptr + cs_base, mask=mask_2d, other=0.0).to(tl.float32)
    sin = tl.load(cos_sin_ptr + cs_base + HALF_DIM, mask=mask_2d, other=0.0).to(
        tl.float32
    )

    if HAS_QK_NORM:
        qw1 = tl.load(q_weight_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        qw2 = tl.load(q_weight_ptr + HALF_DIM + d_offs, mask=d_mask, other=0.0).to(
            tl.float32
        )
        kw1 = tl.load(k_weight_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        kw2 = tl.load(k_weight_ptr + HALF_DIM + d_offs, mask=d_mask, other=0.0).to(
            tl.float32
        )

    # Process Q
    q_base = n_offs[:, None] * stride_qkv_n + pid_h * stride_qkv_h + d_offs[None, :]
    q1_raw = tl.load(qkv_ptr + q_base, mask=mask_2d, other=0.0)
    q2_raw = tl.load(qkv_ptr + q_base + HALF_DIM, mask=mask_2d, other=0.0)
    q1 = q1_raw.to(tl.float32)
    q2 = q2_raw.to(tl.float32)

    if HAS_QK_NORM:
        q_sq = tl.sum(q1 * q1 + q2 * q2, axis=1) / HEAD_DIM
        q_inv_rms = tl.rsqrt(q_sq + eps)[:, None]
        q1 = (q1 * q_inv_rms * qw1[None, :]).to(q1_raw.dtype).to(tl.float32)
        q2 = (q2 * q_inv_rms * qw2[None, :]).to(q2_raw.dtype).to(tl.float32)

    q_rot1 = (q1 * cos - q2 * sin).to(q_out_ptr.dtype.element_ty)
    q_rot2 = (q2 * cos + q1 * sin).to(q_out_ptr.dtype.element_ty)

    out_base = n_offs[:, None] * stride_out_n + pid_h * stride_out_h + d_offs[None, :]
    tl.store(q_out_ptr + out_base, q_rot1, mask=mask_2d)
    tl.store(q_out_ptr + out_base + HALF_DIM, q_rot2, mask=mask_2d)

    # Process K
    k_base = q_base + stride_qkv_3
    k1_raw = tl.load(qkv_ptr + k_base, mask=mask_2d, other=0.0)
    k2_raw = tl.load(qkv_ptr + k_base + HALF_DIM, mask=mask_2d, other=0.0)
    k1 = k1_raw.to(tl.float32)
    k2 = k2_raw.to(tl.float32)

    if HAS_QK_NORM:
        k_sq = tl.sum(k1 * k1 + k2 * k2, axis=1) / HEAD_DIM
        k_inv_rms = tl.rsqrt(k_sq + eps)[:, None]
        k1 = (k1 * k_inv_rms * kw1[None, :]).to(k1_raw.dtype).to(tl.float32)
        k2 = (k2 * k_inv_rms * kw2[None, :]).to(k2_raw.dtype).to(tl.float32)

    k_rot1 = (k1 * cos - k2 * sin).to(k_out_ptr.dtype.element_ty)
    k_rot2 = (k2 * cos + k1 * sin).to(k_out_ptr.dtype.element_ty)

    tl.store(k_out_ptr + out_base, k_rot1, mask=mask_2d)
    tl.store(k_out_ptr + out_base + HALF_DIM, k_rot2, mask=mask_2d)


def fused_qkv_qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
    q_weight: torch.Tensor | None = None,
    k_weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + NeoX RoPE directly from packed QKV projection output.

    Supports arbitrary even `head_dim` (including 160 in Cohere ASR v2, which is
    not covered by `torch.ops._C.fused_qk_norm_rope`). Reads `(N, 3 * H * D)`
    once, applies optional per-head Q/K RMSNorm and split-half (NeoX) rotary
    embeddings in registers, and writes contiguous `q` and `k` of shape
    `(N, H, D)` while returning `v` as a view.
    """
    N = qkv.shape[0]
    qkv_4d = qkv.view(N, 3, num_heads, head_dim)
    v = qkv_4d[:, 2]
    q_out = torch.empty((N, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    k_out = torch.empty((N, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
    if N == 0:
        return q_out, k_out, v

    half_dim = head_dim // 2
    BLOCK_HALF = triton.next_power_of_2(half_dim)
    BLOCK_N = 4
    has_qk_norm = q_weight is not None and k_weight is not None
    dummy_w = qkv if not has_qk_norm else q_weight

    grid = (triton.cdiv(N, BLOCK_N), num_heads)
    _fused_qkv_qk_norm_rope_kernel[grid](
        qkv_4d,
        dummy_w if not has_qk_norm else q_weight,
        dummy_w if not has_qk_norm else k_weight,
        positions,
        cos_sin,
        q_out,
        k_out,
        N,
        qkv_4d.stride(0),
        qkv_4d.stride(1),
        qkv_4d.stride(2),
        q_out.stride(0),
        q_out.stride(1),
        cos_sin.stride(0),
        float(eps),
        HEAD_DIM=head_dim,
        HALF_DIM=half_dim,
        BLOCK_HALF=BLOCK_HALF,
        BLOCK_N=BLOCK_N,
        HAS_QK_NORM=has_qk_norm,
        num_warps=2,
    )
    return q_out, k_out, v


@triton.jit(
    do_not_specialize=[
        "B",
        "T",
        "stride_in_n",
        "stride_out_n",
        "num_t_chunks",
    ]
)
def _fused_conformer_conv_k9_kernel(
    pw1_ptr,
    lengths_ptr,
    cu_seqlens_ptr,
    dw_weight_ptr,
    dw_bias_ptr,
    bn_scale_ptr,
    bn_bias_ptr,
    out_ptr,
    B,
    T,
    stride_in_n,
    stride_out_n,
    num_t_chunks,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CHUNK_T: tl.constexpr,
    LEFT_PAD: tl.constexpr,
    IS_PACKED: tl.constexpr,
    HAS_CONV_BIAS: tl.constexpr,
):
    """Fused GLU + mask/pad + K=9 depthwise Conv1d + BatchNorm + SiLU.

    Uses a 9-tap register shift register along time so each input element is
    loaded and GLU-activated once (plus boundary halo), with zero shared memory
    or intermediate tensors.
    """
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)

    b = pid_bt // num_t_chunks
    t_chunk = pid_bt - b * num_t_chunks
    if b >= B:
        return

    t0 = t_chunk * CHUNK_T

    if IS_PACKED:
        row_start = tl.load(cu_seqlens_ptr + b).to(tl.int64)
        row_end = tl.load(cu_seqlens_ptr + b + 1).to(tl.int64)
        seq_len = row_end - row_start
        t_limit = seq_len
    else:
        row_start = b * T
        seq_len = tl.load(lengths_ptr + b).to(tl.int64)
        t_limit = T

    if t0 >= t_limit:
        return

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < D

    w_base = d_offs * 9
    w0 = tl.load(dw_weight_ptr + w_base + 0, mask=d_mask, other=0.0).to(tl.float32)
    w1 = tl.load(dw_weight_ptr + w_base + 1, mask=d_mask, other=0.0).to(tl.float32)
    w2 = tl.load(dw_weight_ptr + w_base + 2, mask=d_mask, other=0.0).to(tl.float32)
    w3 = tl.load(dw_weight_ptr + w_base + 3, mask=d_mask, other=0.0).to(tl.float32)
    w4 = tl.load(dw_weight_ptr + w_base + 4, mask=d_mask, other=0.0).to(tl.float32)
    w5 = tl.load(dw_weight_ptr + w_base + 5, mask=d_mask, other=0.0).to(tl.float32)
    w6 = tl.load(dw_weight_ptr + w_base + 6, mask=d_mask, other=0.0).to(tl.float32)
    w7 = tl.load(dw_weight_ptr + w_base + 7, mask=d_mask, other=0.0).to(tl.float32)
    w8 = tl.load(dw_weight_ptr + w_base + 8, mask=d_mask, other=0.0).to(tl.float32)

    if HAS_CONV_BIAS:
        cb = tl.load(dw_bias_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    else:
        cb = tl.zeros((BLOCK_D,), dtype=tl.float32)

    bn_s = tl.load(bn_scale_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    bn_b = tl.load(bn_bias_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    t_pre = t0 - LEFT_PAD
    m0 = d_mask & ((t_pre + 0) >= 0) & ((t_pre + 0) < seq_len)
    p0 = (row_start + t_pre + 0) * stride_in_n + d_offs
    r0 = tl.load(pw1_ptr + p0, mask=m0, other=0.0).to(tl.float32) * tl.sigmoid(
        tl.load(pw1_ptr + p0 + D, mask=m0, other=0.0).to(tl.float32)
    )
    r0 = tl.where(m0, r0, 0.0)

    m1 = d_mask & ((t_pre + 1) >= 0) & ((t_pre + 1) < seq_len)
    p1 = (row_start + t_pre + 1) * stride_in_n + d_offs
    r1 = tl.load(pw1_ptr + p1, mask=m1, other=0.0).to(tl.float32) * tl.sigmoid(
        tl.load(pw1_ptr + p1 + D, mask=m1, other=0.0).to(tl.float32)
    )
    r1 = tl.where(m1, r1, 0.0)

    m2 = d_mask & ((t_pre + 2) >= 0) & ((t_pre + 2) < seq_len)
    p2 = (row_start + t_pre + 2) * stride_in_n + d_offs
    r2 = tl.load(pw1_ptr + p2, mask=m2, other=0.0).to(tl.float32) * tl.sigmoid(
        tl.load(pw1_ptr + p2 + D, mask=m2, other=0.0).to(tl.float32)
    )
    r2 = tl.where(m2, r2, 0.0)

    m3 = d_mask & ((t_pre + 3) >= 0) & ((t_pre + 3) < seq_len)
    p3 = (row_start + t_pre + 3) * stride_in_n + d_offs
    r3 = tl.load(pw1_ptr + p3, mask=m3, other=0.0).to(tl.float32) * tl.sigmoid(
        tl.load(pw1_ptr + p3 + D, mask=m3, other=0.0).to(tl.float32)
    )
    r3 = tl.where(m3, r3, 0.0)

    m4 = d_mask & ((t_pre + 4) >= 0) & ((t_pre + 4) < seq_len)
    p4 = (row_start + t_pre + 4) * stride_in_n + d_offs
    r4 = tl.load(pw1_ptr + p4, mask=m4, other=0.0).to(tl.float32) * tl.sigmoid(
        tl.load(pw1_ptr + p4 + D, mask=m4, other=0.0).to(tl.float32)
    )
    r4 = tl.where(m4, r4, 0.0)

    m5 = d_mask & ((t_pre + 5) >= 0) & ((t_pre + 5) < seq_len)
    p5 = (row_start + t_pre + 5) * stride_in_n + d_offs
    r5 = tl.load(pw1_ptr + p5, mask=m5, other=0.0).to(tl.float32) * tl.sigmoid(
        tl.load(pw1_ptr + p5 + D, mask=m5, other=0.0).to(tl.float32)
    )
    r5 = tl.where(m5, r5, 0.0)

    m6 = d_mask & ((t_pre + 6) >= 0) & ((t_pre + 6) < seq_len)
    p6 = (row_start + t_pre + 6) * stride_in_n + d_offs
    r6 = tl.load(pw1_ptr + p6, mask=m6, other=0.0).to(tl.float32) * tl.sigmoid(
        tl.load(pw1_ptr + p6 + D, mask=m6, other=0.0).to(tl.float32)
    )
    r6 = tl.where(m6, r6, 0.0)

    m7 = d_mask & ((t_pre + 7) >= 0) & ((t_pre + 7) < seq_len)
    p7 = (row_start + t_pre + 7) * stride_in_n + d_offs
    r7 = tl.load(pw1_ptr + p7, mask=m7, other=0.0).to(tl.float32) * tl.sigmoid(
        tl.load(pw1_ptr + p7 + D, mask=m7, other=0.0).to(tl.float32)
    )
    r7 = tl.where(m7, r7, 0.0)

    t_end = tl.minimum(t0 + CHUNK_T, t_limit)
    for t in range(t0, t_end):
        t_in = t - LEFT_PAD + 8
        m8 = d_mask & (t_in >= 0) & (t_in < seq_len)
        p8 = (row_start + t_in) * stride_in_n + d_offs
        r8 = tl.load(pw1_ptr + p8, mask=m8, other=0.0).to(tl.float32) * tl.sigmoid(
            tl.load(pw1_ptr + p8 + D, mask=m8, other=0.0).to(tl.float32)
        )
        r8 = tl.where(m8, r8, 0.0)

        y = (
            cb
            + r0 * w0
            + r1 * w1
            + r2 * w2
            + r3 * w3
            + r4 * w4
            + r5 * w5
            + r6 * w6
            + r7 * w7
            + r8 * w8
        )
        y = y * bn_s + bn_b
        y = y * tl.sigmoid(y)

        out_offs = (row_start + t) * stride_out_n + d_offs
        tl.store(out_ptr + out_offs, y.to(out_ptr.dtype.element_ty), mask=d_mask)

        r0 = r1
        r1 = r2
        r2 = r3
        r3 = r4
        r4 = r5
        r5 = r6
        r6 = r7
        r7 = r8


@triton.jit(
    do_not_specialize=[
        "B",
        "T",
        "stride_in_n",
        "stride_out_n",
        "num_t_chunks",
    ]
)
def _fused_conformer_conv_generic_kernel(
    pw1_ptr,
    lengths_ptr,
    cu_seqlens_ptr,
    dw_weight_ptr,
    dw_bias_ptr,
    bn_scale_ptr,
    bn_bias_ptr,
    out_ptr,
    B,
    T,
    stride_in_n,
    stride_out_n,
    num_t_chunks,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CHUNK_T: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    LEFT_PAD: tl.constexpr,
    IS_PACKED: tl.constexpr,
    HAS_CONV_BIAS: tl.constexpr,
):
    """Generic-kernel-size fused GLU + mask/pad + depthwise Conv1d + BN + SiLU."""
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)

    b = pid_bt // num_t_chunks
    t_chunk = pid_bt - b * num_t_chunks
    if b >= B:
        return

    t0 = t_chunk * CHUNK_T

    if IS_PACKED:
        row_start = tl.load(cu_seqlens_ptr + b).to(tl.int64)
        row_end = tl.load(cu_seqlens_ptr + b + 1).to(tl.int64)
        seq_len = row_end - row_start
        t_limit = seq_len
    else:
        row_start = b * T
        seq_len = tl.load(lengths_ptr + b).to(tl.int64)
        t_limit = T

    if t0 >= t_limit:
        return

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D).to(tl.int64)
    d_mask = d_offs < D

    if HAS_CONV_BIAS:
        cb = tl.load(dw_bias_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    else:
        cb = tl.zeros((BLOCK_D,), dtype=tl.float32)
    bn_s = tl.load(bn_scale_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
    bn_b = tl.load(bn_bias_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

    t_end = tl.minimum(t0 + CHUNK_T, t_limit)
    for t in range(t0, t_end):
        acc = cb
        for k in tl.static_range(KERNEL_SIZE):
            t_in = t - LEFT_PAD + k
            mk = d_mask & (t_in >= 0) & (t_in < seq_len)
            pk = (row_start + t_in) * stride_in_n + d_offs
            a = tl.load(pw1_ptr + pk, mask=mk, other=0.0).to(tl.float32)
            g = tl.load(pw1_ptr + pk + D, mask=mk, other=0.0).to(tl.float32)
            val = tl.where(mk, a * tl.sigmoid(g), 0.0)
            wk = tl.load(
                dw_weight_ptr + d_offs * KERNEL_SIZE + k, mask=d_mask, other=0.0
            ).to(tl.float32)
            acc += val * wk
        y = acc * bn_s + bn_b
        y = y * tl.sigmoid(y)
        out_offs = (row_start + t) * stride_out_n + d_offs
        tl.store(out_ptr + out_offs, y.to(out_ptr.dtype.element_ty), mask=d_mask)


def fused_conformer_conv_glu_dwconv_bn_silu(
    pw1_out: torch.Tensor,
    dw_weight: torch.Tensor,
    dw_bias: torch.Tensor | None,
    bn_scale: torch.Tensor,
    bn_bias: torch.Tensor,
    batch: int,
    max_time: int,
    left_pad: int,
    is_packed: bool,
    lengths: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused GLU + padding mask + depthwise Conv1d + BatchNorm + SiLU.

    Args:
        pw1_out: Output of `pointwise_conv1` linear projection, shape `(N, 2*D)`.
        dw_weight: Depthwise conv weight reshaped to contiguous `(D, K)`.
        dw_bias: Optional depthwise conv bias of shape `(D,)`.
        bn_scale: Precomputed fp32 BatchNorm scale `gamma / sqrt(var + eps)` `(D,)`.
        bn_bias: Precomputed fp32 BatchNorm bias `beta - mean * bn_scale` `(D,)`.
        batch: Number of clips `B`.
        max_time: Maximum frame count `T`.
        left_pad: Left padding of the depthwise conv (`(K - 1) // 2` for symmetric).
        is_packed: True for `PackedFrames` (`cu_seqlens`), False for grid layout
            (`lengths`).
        lengths: Device tensor `(B,)` when `is_packed=False`.
        cu_seqlens: Device tensor `(B + 1,)` when `is_packed=True`.

    Returns:
        Tensor of shape `(N, D)` ready for `pointwise_conv2`.

    """
    N, two_D = pw1_out.shape
    D = two_D // 2
    K = dw_weight.shape[1]
    out = torch.empty((N, D), device=pw1_out.device, dtype=pw1_out.dtype)
    if N == 0 or batch == 0 or max_time == 0:
        return out

    BLOCK_D = 128 if D % 128 == 0 else 64
    CHUNK_T = 32
    num_t_chunks = triton.cdiv(max_time, CHUNK_T)
    grid = (batch * num_t_chunks, triton.cdiv(D, BLOCK_D))

    dummy_len = pw1_out if lengths is None else lengths
    dummy_cu = pw1_out if cu_seqlens is None else cu_seqlens
    dummy_bias = pw1_out if dw_bias is None else dw_bias

    if K == 9:
        _fused_conformer_conv_k9_kernel[grid](
            pw1_out,
            dummy_len,
            dummy_cu,
            dw_weight,
            dummy_bias,
            bn_scale,
            bn_bias,
            out,
            batch,
            max_time,
            pw1_out.stride(0),
            out.stride(0),
            num_t_chunks,
            D=D,
            BLOCK_D=BLOCK_D,
            CHUNK_T=CHUNK_T,
            LEFT_PAD=left_pad,
            IS_PACKED=is_packed,
            HAS_CONV_BIAS=(dw_bias is not None),
            num_warps=2,
        )
    else:
        _fused_conformer_conv_generic_kernel[grid](
            pw1_out,
            dummy_len,
            dummy_cu,
            dw_weight,
            dummy_bias,
            bn_scale,
            bn_bias,
            out,
            batch,
            max_time,
            pw1_out.stride(0),
            out.stride(0),
            num_t_chunks,
            D=D,
            BLOCK_D=BLOCK_D,
            CHUNK_T=CHUNK_T,
            KERNEL_SIZE=K,
            LEFT_PAD=left_pad,
            IS_PACKED=is_packed,
            HAS_CONV_BIAS=(dw_bias is not None),
            num_warps=4,
        )
    return out


@triton.jit(do_not_specialize=["B", "T", "FC", "stride_b", "stride_t"])
def _zero_padding_nhwc_kernel(
    x_ptr,
    lengths_ptr,
    B,
    T,
    FC,
    stride_b,
    stride_t,
    BLOCK_FC: tl.constexpr,
):
    """Zero padded frames `t >= lengths[b]` in-place on channels-last `(B,C,T,F)`.

    Valid frames (`t < lengths[b]`) exit immediately without touching memory.
    """
    t = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    if b >= B or t >= T:
        return
    seq_len = tl.load(lengths_ptr + b).to(tl.int64)
    if t < seq_len:
        return

    base = b * stride_b + t * stride_t
    zeros = tl.zeros((BLOCK_FC,), dtype=x_ptr.dtype.element_ty)
    for off in range(0, FC, BLOCK_FC):
        idx = off + tl.arange(0, BLOCK_FC).to(tl.int64)
        tl.store(x_ptr + base + idx, zeros, mask=idx < FC)


def zero_padding_nhwc(x: torch.Tensor, lengths: torch.Tensor) -> None:
    """In-place zero of padded time frames on a channels-last `(B, C, T, F)` tensor.

    Zero-sync with host (reads `lengths` on device), safe for CUDA graph capture.
    """
    B, C, T, F_dim = x.shape
    if B == 0 or T == 0:
        return
    if not x.is_contiguous(memory_format=torch.channels_last):
        raise ValueError("zero_padding_nhwc requires a channels_last tensor.")
    # In channels-last (N, C, H=T, W=F), strides are (T*F*C, 1, F*C, C),
    # so each (b, t) slice is a contiguous block of F*C elements.
    stride_b = x.stride(0)
    stride_t = x.stride(2)
    FC = F_dim * C
    BLOCK_FC = 1024
    _zero_padding_nhwc_kernel[(T, B)](
        x,
        lengths,
        B,
        T,
        FC,
        stride_b,
        stride_t,
        BLOCK_FC=BLOCK_FC,
        num_warps=4,
    )
