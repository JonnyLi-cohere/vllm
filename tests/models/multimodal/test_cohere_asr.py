# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm import _custom_ops as ops
from vllm.config import SpeechToTextConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.models.cohere_asr import (
    CohereAsrForConditionalGeneration,
    CohereASRModel,
    ConformerConvolution,
    MacaronConformerLayer,
    MaskedConvSequential,
    PackedFrames,
    RelPositionMultiHeadAttention,
)
from vllm.model_executor.models.cohere_asr_kernels import (
    fused_conformer_conv_glu_dwconv_bn_silu,
    fused_qkv_qk_norm_rope,
    fused_scaled_add_rms_norm,
    zero_padding_nhwc,
)
from vllm.utils.torch_utils import set_default_torch_dtype


class _ReferenceRelPositionMultiHeadAttention(RelPositionMultiHeadAttention):
    """Relative attention implementation before score accumulation is fused."""

    def forward(self, query, key, value, mask, pos_emb=None):
        q, k, v = self.forward_qkv(query, key, value)
        q = q.transpose(1, 2)

        assert pos_emb is not None
        n_batch_pos = pos_emb.size(0)
        p = self.linear_pos(pos_emb).view(n_batch_pos, -1, self.h, self.d_k)
        p = p.transpose(1, 2)

        q_with_bias_u = (q + self.pos_bias_u).transpose(1, 2)
        q_with_bias_v = (q + self.pos_bias_v).transpose(1, 2)

        matrix_bd = torch.matmul(q_with_bias_v, p.transpose(-2, -1))
        matrix_bd = self.rel_shift(matrix_bd)
        matrix_ac = torch.matmul(q_with_bias_u, k.transpose(-2, -1))
        matrix_bd = matrix_bd[:, :, :, : matrix_ac.size(-1)]
        scores = (matrix_ac + matrix_bd) / self.s_d_k
        return self.forward_attention(v, scores, mask)


@pytest.mark.parametrize(("query_len", "key_len"), [(2, 2), (3, 5)])
def test_relative_attention_fuses_score_accumulation(monkeypatch, query_len, key_len):
    torch.manual_seed(7)
    batch, heads, model_dim = 2, 4, 32
    optimized = RelPositionMultiHeadAttention(heads, model_dim, None, None)
    reference = _ReferenceRelPositionMultiHeadAttention(heads, model_dim, None, None)
    reference.load_state_dict(optimized.state_dict())

    query = torch.randn(batch, query_len, model_dim)
    key = torch.randn(batch, key_len, model_dim)
    value = torch.randn(batch, key_len, model_dim)
    pos_emb = torch.randn(1, query_len + key_len - 1, model_dim)
    expected = reference(query, key, value, None, pos_emb)

    original_baddbmm = torch.baddbmm
    calls = 0

    def tracked_baddbmm(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_baddbmm(*args, **kwargs)

    monkeypatch.setattr(torch, "baddbmm", tracked_baddbmm)
    actual = optimized(query, key, value, None, pos_emb)

    torch.testing.assert_close(actual, expected)
    assert calls == 1


@pytest.mark.parametrize(
    ("audio_duration_s", "expected_tokens"),
    # window_stride=0.01s @ 16kHz -> 160-sample hop; subsampling_factor=8.
    # frames = floor(duration * 16000 / 160); tokens = ceil(frames / 8).
    [(1.0, 13), (10.0, 125), (30.0, 375)],
)
def test_get_num_audio_tokens_streaming_estimate(audio_duration_s, expected_tokens):
    """The duration-based estimate must convert `window_stride` (seconds) to a
    sample hop and divide by the encoder subsampling factor. Values are pinned to
    concrete numbers so a rounding regression is actually caught."""
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            preprocessor={"window_stride": 0.01, "sample_rate": 16000},
            encoder={"subsampling_factor": 8},
        )
    )
    stt_config = SpeechToTextConfig(sample_rate=16000)

    got = CohereAsrForConditionalGeneration.get_num_audio_tokens(
        audio_duration_s, stt_config, model_config
    )

    assert got == expected_tokens


class _CohereASRWeightLoadingModel(CohereASRModel):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.register_buffer("pos_bias_u", torch.zeros(2, 2))
        self.register_buffer("pos_bias_v", torch.zeros(2, 2))
        self.attention = RelPositionMultiHeadAttention(
            n_head=2,
            n_feat=4,
            pos_bias_u=self.pos_bias_u,
            pos_bias_v=self.pos_bias_v,
        )


@pytest.mark.cpu_test
def test_load_weights_preserves_runtime_bias_dtype() -> None:
    with set_default_torch_dtype(torch.float16):
        model = _CohereASRWeightLoadingModel()

    loaded_weight = torch.ones_like(model.pos_bias_u, dtype=torch.float32)
    model.load_weights([("pos_bias_u", loaded_weight), ("pos_bias_v", loaded_weight)])

    assert model.pos_bias_u.dtype == torch.float16
    assert model.pos_bias_v.dtype == torch.float16
    assert model.attention.pos_bias_u.dtype == torch.float16
    assert model.attention.pos_bias_v.dtype == torch.float16
    torch.testing.assert_close(model.pos_bias_u, loaded_weight.half())

    output = model.attention(
        query=torch.randn(1, 3, 4, dtype=torch.float16),
        key=torch.randn(1, 3, 4, dtype=torch.float16),
        value=torch.randn(1, 3, 4, dtype=torch.float16),
        mask=None,
        pos_emb=torch.randn(1, 5, 4, dtype=torch.float16),
    )

    assert output.dtype == torch.float16
    assert output.shape == (1, 3, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("scale", [0.5, 1.0])
@pytest.mark.parametrize("num_tokens", [1, 37, 512])
def test_fused_scaled_add_rms_norm_parity(scale: float, num_tokens: int) -> None:
    """Verify fused_scaled_add_rms_norm matches unfused scaled add + nn.RMSNorm,
    including on non-zero-offset views."""
    torch.manual_seed(0)
    hidden = 1280
    eps = 2.44140625e-10
    dtype = torch.bfloat16

    residual_base = torch.randn(num_tokens + 3, hidden, device="cuda", dtype=dtype)
    x_base = torch.randn(num_tokens + 3, hidden, device="cuda", dtype=dtype)
    residual = residual_base[2 : 2 + num_tokens]
    x = x_base[1 : 1 + num_tokens]
    weight = torch.randn(hidden, device="cuda", dtype=dtype)

    ref_norm = nn.RMSNorm(hidden, eps=eps).to(device="cuda", dtype=dtype)
    ref_norm.weight.data.copy_(weight)
    expected_residual = residual + x * scale
    expected_out = ref_norm(expected_residual)

    actual_residual = residual.clone()
    actual_out = fused_scaled_add_rms_norm(actual_residual, x, weight, scale, eps)

    torch.testing.assert_close(actual_residual, expected_residual, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_out, expected_out, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("qk_norm", [True, False])
def test_fused_qkv_qk_norm_rope_parity(qk_norm: bool) -> None:
    """Verify fused_qkv_qk_norm_rope matches unbind + Q/K RMSNorm + NeoX RoPE
    for Cohere ASR v2's non-power-of-two head_dim=160."""
    torch.manual_seed(1)
    num_tokens, num_heads, head_dim = 197, 8, 160
    eps = 2.44140625e-10
    dtype = torch.bfloat16

    qkv = torch.randn(num_tokens, 3 * num_heads * head_dim, device="cuda", dtype=dtype)
    positions = torch.randint(0, 128, (num_tokens,), device="cuda", dtype=torch.long)
    inv_freq = 1.0 / (
        10000.0
        ** (torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim)
    )
    freqs = torch.outer(torch.arange(128, device="cuda", dtype=torch.float32), inv_freq)
    cos_sin = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype)

    q_ref, k_ref, v_ref = qkv.view(num_tokens, 3, num_heads, head_dim).unbind(1)
    q_weight = k_weight = None
    if qk_norm:
        qn = nn.RMSNorm(head_dim, eps=eps).to(device="cuda", dtype=dtype)
        kn = nn.RMSNorm(head_dim, eps=eps).to(device="cuda", dtype=dtype)
        qn.weight.data.normal_()
        kn.weight.data.normal_()
        q_weight, k_weight = qn.weight, kn.weight
        q_ref = qn(q_ref)
        k_ref = kn(k_ref)
    else:
        q_ref, k_ref = q_ref.contiguous(), k_ref.contiguous()
    ops.rotary_embedding(positions, q_ref, k_ref, head_dim, cos_sin, True)

    q_got, k_got, v_got = fused_qkv_qk_norm_rope(
        qkv, positions, cos_sin, num_heads, head_dim, q_weight, k_weight, eps
    )

    torch.testing.assert_close(q_got, q_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_got, k_ref, atol=2e-2, rtol=2e-2)
    assert torch.equal(v_got, v_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("kernel_size", [9, 31])
def test_fused_conformer_conv_packed_and_grid_parity(kernel_size: int) -> None:
    """Verify fused GLU + mask/pad + depthwise Conv1d + BN + SiLU matches
    the unfused PyTorch reference in both grid and packed layouts and that
    packed valid frames match grid valid frames identically."""
    torch.manual_seed(2)
    batch, max_time, d_model = 4, 131, 1280
    left_pad = (kernel_size - 1) // 2
    dtype = torch.bfloat16

    lengths_cpu = torch.tensor([131, 47, 1, 96], dtype=torch.long)
    lengths_gpu = lengths_cpu.cuda()
    pw1 = torch.randn(batch * max_time, 2 * d_model, device="cuda", dtype=dtype)

    conv_mod = (
        ConformerConvolution(d_model=d_model, kernel_size=kernel_size, use_bias=True)
        .to(device="cuda", dtype=dtype)
        .eval()
    )
    bn = conv_mod.batch_norm
    bn.running_mean.normal_()
    bn.running_var.uniform_(0.5, 2.0)
    bn.weight.data.normal_()
    bn.bias.data.normal_()

    # Unfused reference on grid layout
    steps = torch.arange(max_time, device="cuda")
    pad_mask = (steps >= lengths_gpu.unsqueeze(1)).unsqueeze(-1)
    ref = F.glu(pw1, dim=-1).view(batch, max_time, d_model).masked_fill(pad_mask, 0.0)
    ref = F.pad(ref, (0, 0, left_pad, left_pad))
    ref = F.conv2d(
        ref.transpose(1, 2).unsqueeze(2),
        conv_mod.depthwise_conv.weight.unsqueeze(2),
        conv_mod.depthwise_conv.bias,
        groups=d_model,
    )
    ref = ref.squeeze(2).transpose(1, 2).reshape(batch * max_time, d_model)
    ref = F.silu(bn(ref))

    dw_w, bn_scale, bn_bias = conv_mod._get_fused_conv_params()
    grid_out = fused_conformer_conv_glu_dwconv_bn_silu(
        pw1,
        dw_w,
        conv_mod.depthwise_conv.bias,
        bn_scale,
        bn_bias,
        batch=batch,
        max_time=max_time,
        left_pad=left_pad,
        is_packed=False,
        lengths=lengths_gpu,
    )
    torch.testing.assert_close(grid_out, ref, atol=8e-2, rtol=2e-2)

    # Packed layout must match grid valid frames identically
    frames = PackedFrames(lengths_cpu, max_time, pw1.device)
    pw1_packed = frames.pack(pw1.view(batch, max_time, 2 * d_model))
    packed_out = fused_conformer_conv_glu_dwconv_bn_silu(
        pw1_packed,
        dw_w,
        conv_mod.depthwise_conv.bias,
        bn_scale,
        bn_bias,
        batch=batch,
        max_time=max_time,
        left_pad=left_pad,
        is_packed=True,
        cu_seqlens=frames.cu_seqlens,
    )
    grid_valid = frames.pack(grid_out.view(batch, max_time, d_model))
    assert torch.equal(packed_out, grid_valid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_masked_conv_device_lengths_nhwc_parity_and_no_sync() -> None:
    """Verify CUDA-graph-safe channels-last subsampling matches host-length
    subsampling on variable-length batches with zero host-device syncs."""
    torch.manual_seed(3)
    dtype = torch.bfloat16
    seq = (
        MaskedConvSequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1, groups=32),
            nn.Conv2d(32, 32, kernel_size=1),
            nn.SiLU(),
        )
        .to(device="cuda", dtype=dtype)
        .eval()
    )

    x = torch.randn(4, 128, 64, device="cuda", dtype=dtype)
    lengths_cpu = torch.tensor([128, 73, 19, 100], dtype=torch.long)
    lengths_gpu = lengths_cpu.cuda()

    with torch.inference_mode():
        ref_out, ref_lens = seq(x, lengths_gpu, lengths_cpu=lengths_cpu)
        # Warm up Triton kernel before enabling sync check and CUDA graph capture
        got_out, got_lens = seq(x, lengths_gpu, lengths_cpu=None)

    torch.testing.assert_close(got_out, ref_out, atol=2e-2, rtol=2e-2)
    assert torch.equal(got_lens, ref_lens)

    # Confirm zero_padding_nhwc and device-length path are sync-free & graph-safe
    torch.accelerator.synchronize()
    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with torch.inference_mode():
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_out, graph_lens = seq(x, lengths_gpu, lengths_cpu=None)
            graph.replay()
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    torch.accelerator.synchronize()
    torch.testing.assert_close(graph_out, ref_out, atol=2e-2, rtol=2e-2)
    assert torch.equal(graph_lens, ref_lens)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_zero_padding_nhwc_exact() -> None:
    """Verify zero_padding_nhwc leaves valid frames untouched and zeroes tail."""
    torch.manual_seed(4)
    x = torch.randn(3, 64, 50, 16, device="cuda", dtype=torch.bfloat16).contiguous(
        memory_format=torch.channels_last
    )
    lengths = torch.tensor([50, 17, 0], device="cuda", dtype=torch.long)
    expected = x.clone()
    expected[1, :, 17:].zero_()
    expected[2, :, :].zero_()

    zero_padding_nhwc(x, lengths)
    assert torch.equal(x, expected)


@pytest.fixture
def tp1_group(tmp_path):
    """Initialize a temporary single-rank tensor-parallel group."""
    with set_current_vllm_config(VllmConfig()):
        try:
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{tmp_path / 'distributed'}",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(tensor_model_parallel_size=1)
            yield
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_macaron_conformer_layer_forward_fused_parity(tp1_group) -> None:
    """Verify MacaronConformerLayer.forward_fused matches unfused forward
    (including chaining into a final RMSNorm) with zero host-device syncs."""
    torch.manual_seed(5)
    dtype = torch.bfloat16
    encoder_cfg = {
        "hidden_size": 1280,
        "intermediate_size": 2560,
        "mlp_bias": False,
        "rms_norm_eps": 2.44140625e-10,
        "feed_forward_residual_scale": 0.5,
        "num_attention_heads": 8,
        "rope_parameters": {"rope_theta": 10000.0},
        "attention_bias": False,
        "attention_output_bias": False,
        "qk_norm": True,
        "conv_kernel_size": 9,
        "convolution_bias": True,
    }
    layer = (
        MacaronConformerLayer(encoder_cfg, conv_context_size=[4, 4])
        .to(device="cuda", dtype=dtype)
        .eval()
    )
    final_norm = nn.RMSNorm(1280, eps=encoder_cfg["rms_norm_eps"]).to(
        device="cuda", dtype=dtype
    )
    final_norm.weight.data.normal_(mean=1.0, std=0.1)

    lengths_cpu = torch.tensor([64, 37, 15], dtype=torch.long)
    frames = PackedFrames(lengths_cpu, max_length=64, device=torch.device("cuda"))
    x = torch.randn(int(lengths_cpu.sum()), 1280, device="cuda", dtype=dtype) * 0.5

    with torch.inference_mode():
        ref_residual = layer(x, frames)
        ref_final = final_norm(ref_residual)

        # Warm up kernels before sync-debug check
        residual = x.clone()
        normed = torch.empty_like(residual)
        ops.rms_norm(normed, residual, layer.norm_feed_forward1.weight, layer.norm_eps)
        got_final = layer.forward_fused(
            normed, residual, frames, final_norm.weight, final_norm.eps
        )

    torch.testing.assert_close(residual, ref_residual, atol=5e-2, rtol=2e-2)
    torch.testing.assert_close(got_final, ref_final, atol=5e-2, rtol=2e-2)

    # Confirm zero host-device syncs during fused layer execution
    torch.accelerator.synchronize()
    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with torch.inference_mode():
            residual2 = x.clone()
            normed2 = torch.empty_like(residual2)
            ops.rms_norm(
                normed2, residual2, layer.norm_feed_forward1.weight, layer.norm_eps
            )
            got_final2 = layer.forward_fused(
                normed2, residual2, frames, final_norm.weight, final_norm.eps
            )
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    torch.accelerator.synchronize()
    assert torch.equal(got_final2, got_final)
