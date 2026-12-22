"""Unit tests for custom MPS Metal kernels, FP16 preparation, and fast conv paths."""
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from corridorkey import blocks, mps_attention, mps_kernels
from corridorkey.rope import RoPE2D, apply_rotary
from corridorkey.runtime import _prepare_mps_inference
from corridorkey.stage2 import _project_patches

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Apple GPU required"
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim", [64, 80, 96, 512, 1280])
def test_metal_rms_norm_matches_pytorch(dtype, dim):
    torch.manual_seed(1)
    x = torch.randn(2, 4, 17, dim, device="mps", dtype=dtype)
    w = torch.randn(dim, device="mps", dtype=torch.float32)
    with torch.inference_mode():
        actual = mps_kernels.rms_norm(x, w, 1e-6)
        assert actual is not None
        expected = F.rms_norm(x, (dim,), w.to(dtype), 1e-6)
    tol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_metal_apply_rotary_exact(monkeypatch, dtype):
    torch.manual_seed(2)
    x = torch.randn(2, 4, 19, 64, device="mps", dtype=dtype)
    cos = torch.randn(19, 32, device="mps", dtype=dtype)
    sin = torch.randn(19, 32, device="mps", dtype=dtype)
    with torch.inference_mode():
        actual = apply_rotary(x, cos, sin)
        monkeypatch.setenv("CORRIDORKEY_MPS_METAL_KERNELS", "0")
        expected = apply_rotary(x, cos, sin)
    assert torch.equal(actual.cpu(), expected.cpu())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_metal_silu_mul_split(dtype):
    torch.manual_seed(3)
    gu = torch.randn(2, 13, 256, device="mps", dtype=dtype)
    with torch.inference_mode():
        actual = mps_kernels.silu_mul_split(gu)
        assert actual is not None
        g, u = gu.chunk(2, dim=-1)
        expected = F.silu(g) * u
    tol = 3e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hw", [(7, 9), (2, 3)])
def test_metal_dw_swiglu_and_qkv_dw(dtype, hw):
    torch.manual_seed(4)
    h, w = hw
    dw = blocks.DepthwiseSwiGLU2D(32, kernel_size=7).eval().to("mps", dtype=dtype)
    nn.init.normal_(dw.gamma, std=0.2)
    nn.init.normal_(dw.value.weight, std=0.1)
    nn.init.normal_(dw.gate.weight, std=0.1)
    nn.init.normal_(dw.value.bias, std=0.1)
    nn.init.normal_(dw.gate.bias, std=0.1)
    x = torch.randn(2, h, w, 32, device="mps", dtype=dtype)
    with torch.inference_mode():
        expected = dw(x)
        dw.register_buffer("_wv", dw.value.weight.detach().reshape(32, 49).t().contiguous(), persistent=False)
        dw.register_buffer("_wg", dw.gate.weight.detach().reshape(32, 49).t().contiguous(), persistent=False)
        actual = dw(x)
    tol = 3e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)

    qdw = blocks.QKVDepthwiseSpatial(16, kernel_size=7).eval().to("mps", dtype=dtype)
    nn.init.normal_(qdw.dw.weight, std=0.1)
    nn.init.normal_(qdw.dw.bias, std=0.1)
    xq = torch.randn(2, h, w, 48, device="mps", dtype=dtype)
    with torch.inference_mode():
        expected_q = qdw(xq)
        qdw.register_buffer("_w_packed", qdw.dw.weight.detach().reshape(48, 49).t().contiguous(), persistent=False)
        actual_q = qdw(xq)
    torch.testing.assert_close(actual_q.float(), expected_q.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch_windows", [1, 2])
def test_metal_batched_region_sdpa_matches_pytorch(monkeypatch, dtype, batch_windows):
    torch.manual_seed(5)
    rg = blocks._shifted_region_groups_2d_cached(10, 12, 12, 12, 4, 2, 2)
    num_windows = rg[0]
    q, k, v = torch.randn(3, batch_windows * num_windows, 4, 16, 32, device="mps", dtype=dtype)
    monkeypatch.setenv("CORRIDORKEY_MPS_NATIVE_ATTENTION", "0")
    with torch.inference_mode():
        actual = blocks._sdpa_with_region_groups(q, k, v, *rg)
        monkeypatch.setenv("CORRIDORKEY_MPS_METAL_KERNELS", "0")
        expected = blocks._sdpa_with_region_groups(q, k, v, *rg)
    assert torch.equal(actual.cpu(), expected.cpu())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fast_patchify_and_downsample_match_conv2d(dtype):
    torch.manual_seed(6)
    pc = blocks.PatchifyConv(3, 32, 16, overlap_mult=2).eval().to("mps", dtype=dtype)
    x = torch.randn(1, 3, 64, 64, device="mps", dtype=dtype)
    with torch.inference_mode():
        actual = pc(x)
        expected = F.conv2d(x, pc.conv.weight, pc.conv.bias, stride=16, padding=8)
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(actual.float(), expected.float(), atol=tol, rtol=tol)

    ds = blocks.Downsample4(16, 32, norm=False).eval().to("mps", dtype=dtype)
    xd = torch.randn(1, 16, 16, 16, device="mps", dtype=dtype)
    with torch.inference_mode():
        actual_d = ds(xd)
        expected_d = F.conv2d(xd, ds.conv.weight, ds.conv.bias, stride=4, padding=2)
    torch.testing.assert_close(actual_d.float(), expected_d.float(), atol=tol, rtol=tol)


def test_project_patches_fp16_matches_conv_transpose():
    torch.manual_seed(7)
    conv = nn.ConvTranspose2d(8, 4, 32, stride=16, padding=8)
    with torch.inference_mode():
        conv.weight.copy_(torch.randint(-5, 6, conv.weight.shape) / 32)
        conv.bias.copy_(torch.tensor([0.03125, 0.125, -0.5, 0.75]))
        x = (torch.randint(-6, 7, (1, 3, 4, 8)).float() / 4).half()
        expected = F.conv_transpose2d(
            x.permute(0, 3, 1, 2).float(), conv.weight, stride=16, padding=8
        ).half() + conv.bias.half()[None, :, None, None]
        actual = _project_patches(x.to("mps"), conv.half().to("mps"))
    assert actual.dtype == torch.float16
    assert torch.equal(actual.cpu(), expected)


def test_prepare_mps_fp16_preserves_state_dict_and_rope_periods():
    model = nn.Module()
    model.foundations = nn.Module()
    model.foundations.moge = nn.Module()
    model.foundations.moge.encoder = nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8))
    model.stage1 = nn.Module()
    model.stage1.mlp = blocks.SwiGLU(512, mult=2.0)
    model.stage1.dw = blocks.DepthwiseSwiGLU2D(16, kernel_size=7)
    model.stage1.rope = RoPE2D(80)
    expected_periods_h = model.stage1.rope.periods_h.clone()
    expected_periods_w = model.stage1.rope.periods_w.clone()
    model.stage2 = nn.Sequential(blocks.QKVDepthwiseSpatial(16, kernel_size=7))
    before_keys = set(model.state_dict().keys())

    _prepare_mps_inference(model, bf16=False, fp16=True)

    assert set(model.state_dict().keys()) == before_keys
    assert model._mps_stage_dtype == torch.float16
    assert model.foundations.moge.encoder[0].weight.dtype == torch.bfloat16
    assert model.foundations.moge.encoder[1].weight.dtype == torch.float32
    assert model.stage1.mlp.w_gate.weight.dtype == torch.float16
    assert hasattr(model.stage1.mlp, "_w_gu") and model.stage1.mlp._w_gu.dtype == torch.float16
    assert hasattr(model.stage1.dw, "_wv") and hasattr(model.stage2[0], "_w_packed")
    assert model.stage1.rope.periods_h.dtype == torch.float32
    assert torch.equal(model.stage1.rope.periods_h, expected_periods_h)
    assert torch.equal(model.stage1.rope.periods_w, expected_periods_w)


def test_async_mps_attention_matches_reference():
    if not mps_attention.available():
        pytest.skip("Optional native attention has not been built")
    torch.manual_seed(8)
    q, k, v = torch.randn(3, 15, 8, 256, 64, device="mps", dtype=torch.float16)
    with torch.inference_mode():
        actual = mps_attention.call(q, k, v)
        expected = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
        torch.mps.synchronize()
    assert actual is not None
    assert mps_attention.is_async()
    torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_metal_qkv_window_and_gate_kernels_match_reference(dtype):
    torch.manual_seed(15)
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    # split_qkv
    qkv_in = torch.randn(3, 17, 3 * 4 * 32, device="mps", dtype=dtype)
    with torch.inference_mode():
        q, k, v = mps_kernels.split_qkv(qkv_in, 4, 32)
        qr, kr, vr = qkv_in.reshape(3, 17, 3, 4, 32).permute(2, 0, 3, 1, 4).contiguous().unbind(0)
    assert q.storage_offset() == k.storage_offset() == v.storage_offset() == 0
    assert torch.equal(q.cpu(), qr.cpu()) and torch.equal(k.cpu(), kr.cpu()) and torch.equal(v.cpu(), vr.cpu())

    # pad_roll_window_partition_2d + window_unpartition_roll_crop_2d
    x = torch.randn(2, 18, 22, 32, device="mps", dtype=dtype)
    with torch.inference_mode():
        win, (hp, wp) = mps_kernels.pad_roll_window_partition_2d(x, 8, 4, 4)
        inv = mps_kernels.window_unpartition_roll_crop_2d(win, 8, 18, 22, hp, wp, 2, 4, 4)
    assert torch.equal(inv.cpu(), x.cpu())

    # window_partition_split_qkv_2d
    y = torch.randn(1, 18, 22, 3 * 4 * 16, device="mps", dtype=dtype)
    with torch.inference_mode():
        wq, wk, wv = mps_kernels.window_partition_split_qkv_2d(y, 8, 4, 16)
        yp = F.pad(y, (0, 0, 0, (-22) % 8, 0, (-18) % 8))
        wref, _ = blocks.window_partition_2d(yp, 8)
        wqr, wkr, wvr = wref.reshape(-1, 64, 3, 4, 16).permute(2, 0, 3, 1, 4).contiguous().unbind(0)
    assert torch.equal(wq.cpu(), wqr.cpu()) and torch.equal(wk.cpu(), wkr.cpu()) and torch.equal(wv.cpu(), wvr.cpu())

    # apply_gate_transpose
    attn = torch.randn(3, 4, 17, 32, device="mps", dtype=dtype)
    logits = torch.randn(3, 17, 4, device="mps", dtype=dtype)
    with torch.inference_mode():
        gated = mps_kernels.apply_gate_transpose(attn, logits)
        gate_ref = torch.sigmoid(logits).transpose(-1, -2).unsqueeze(-1).to(dtype)
        expected = (attn * gate_ref).transpose(1, 2).reshape(3, 17, 4 * 32)
    torch.testing.assert_close(gated.float(), expected.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("qkv_dw_kernel", [0, 7])
@pytest.mark.parametrize("shift", [(0, 0), (4, 4)])
def test_swin_block_2d_padded_fast_path_matches_cpu(dtype, qkv_dw_kernel, shift):
    torch.manual_seed(16)
    blk = blocks.SwinBlock2D(32, 4, window_size=8, shift=shift, qkv_dw_kernel=qkv_dw_kernel).eval()
    nn.init.normal_(blk.attn.proj.weight, std=0.1)
    nn.init.normal_(blk.mlp.w_down.weight, std=0.1)
    x_cpu = torch.randn(1, 18, 22, 32)
    with torch.inference_mode():
        expected = blk(x_cpu)
        blk_mps = blk.to("mps", dtype=dtype)
        actual = blk_mps(x_cpu.to("mps", dtype=dtype)).float().cpu()
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def test_patchify_conv_banded_matches_conv2d():
    torch.manual_seed(17)
    pc = blocks.PatchifyConv(3, 16, 16, overlap_mult=2).eval().half().to("mps")
    # 3840x2176 exceeds the 2**26 single-pass unfold element threshold.
    x = torch.randn(1, 3, 2176, 3840, device="mps", dtype=torch.float16)
    with torch.inference_mode():
        actual = pc(x)
        expected = F.conv2d(x, pc.conv.weight, pc.conv.bias, stride=16, padding=8)
    torch.testing.assert_close(actual.float(), expected.float(), atol=1e-2, rtol=1e-2)


def test_cradio_fast_fp16_pos_cache_and_contiguous_output():
    from corridorkey.foundations import _FastRADIOModel

    torch.manual_seed(18)
    m = _FastRADIOModel(
        embed_dim=64, depth=2, num_heads=4, hidden_dim=128,
        patch_size=16, max_size=256, num_cls_tokens=1, num_registers=1, num_summary=1,
    ).eval()
    nn.init.normal_(m.model.patch_generator.pos_embed, std=0.05)
    nn.init.normal_(m.model.patch_generator.cls_token.token, std=0.05)
    m.input_conditioner.norm_mean.fill_(0.5)
    m.input_conditioner.norm_std.fill_(0.25)
    m.summary_idxs.zero_()
    x = torch.rand(1, 3, 96, 160)
    with torch.inference_mode():
        ref = m(x, feature_fmt="NCHW").features

    m_mps = m.half().to("mps")
    m_mps.input_conditioner.dtype = torch.float16
    m_mps._mps_fp16 = True
    with torch.inference_mode():
        out1 = m_mps(x.to("mps", dtype=torch.float16), feature_fmt="NCHW").features
        pg = m_mps.model.patch_generator
        assert len(pg._pos_cache) == 1
        out2 = m_mps(x.to("mps", dtype=torch.float16), feature_fmt="NCHW").features
        assert out1.is_contiguous() and torch.equal(out1.cpu(), out2.cpu())
        torch.testing.assert_close(out1.float().cpu(), ref, atol=2e-2, rtol=2e-2)
        m_mps.to("cpu")
        assert len(pg._pos_cache) == 0


def test_full_spatial_keeps_query_chunk_without_native_attention(monkeypatch):
    monkeypatch.setenv("CORRIDORKEY_MPS_NATIVE_ATTENTION", "0")
    attn = blocks.FullSpatialAttention2D(32, 4).eval().to("mps", dtype=torch.float16)
    attn.inference_query_chunk_tokens = 8
    attn.inference_max_attn_elems = 10_000_000
    seen_q_lens = []
    orig_sdpa = F.scaled_dot_product_attention

    def record(q, k, v, *args, **kwargs):
        seen_q_lens.append(q.shape[2])
        return orig_sdpa(q, k, v, *args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", record)
    x = torch.randn(1, 1, 4, 4, 32, device="mps", dtype=torch.float16)
    with torch.inference_mode():
        attn(x)
    assert seen_q_lens == [8, 8]


def test_cached_model_frames_does_not_retain_full_overlapping_chunk(tmp_path):
    from corridorkey.runtime import hann_stage1_stream

    class DummyStage1(nn.Module):
        d_16 = 4
        cradio_dim = 4

        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward(self, rgb, hint, moge, **kwargs):
            b, t, _, h, w = rgb.shape
            return {"baton": torch.zeros(b, t, 4, h // 16, w // 16, device=rgb.device), "aux": None, "bottleneck": None}

    class DummyReader:
        def __init__(self, *args, **kwargs):
            pass

        def window(self, t0, t1):
            tc = t1 - t0
            mc = torch.arange(tc * 3 * 16 * 16, dtype=torch.bfloat16).reshape(tc, 3, 16, 16) + t0
            return mc, mc, mc

        def close(self):
            pass

    model = nn.Module()
    model.stage1 = DummyStage1()
    model.foundations = nn.Module()
    model.foundations.rvm = None
    moge_path = tmp_path / "moge.f32"
    cradio_path = tmp_path / "cradio.f32"
    import numpy as np
    for p in (moge_path, cradio_path):
        mm = np.memmap(p, dtype=np.float32, mode="w+", shape=(6, 4, 1, 1))
        mm.flush()
        del mm
    meta = {"num_frames": 6, "shape_hw": (16, 16)}
    cache = [None] * 6
    hann_stage1_stream(
        model, "unused", meta, reader_cls=DummyReader, reader_kind="frame_dir",
        chunk=4, stride=2, baton_path=tmp_path / "baton.f16",
        initial_hint=None, initial_hint_quality=0.95,
        full_hint_video_path=None, full_hint_quality=0.95,
        rvm_path=None, foundation_paths={
            "moge": str(moge_path), "moge_shape": (6, 4, 1, 1),
            "cradio": str(cradio_path), "cradio_shape": (6, 4, 1, 1),
        },
        carry_hint_from_aux=False, carry_hint_quality=0.95,
        on_baton_frames=None, cached_model_frames=cache,
    )
    frame_bytes = 3 * 16 * 16 * 2
    assert all(f is not None and f.untyped_storage().nbytes() == frame_bytes for f in cache)
