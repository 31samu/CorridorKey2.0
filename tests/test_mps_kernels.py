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
    assert model.foundations.moge.encoder[0].weight.dtype == torch.float16
    assert model.foundations.moge.encoder[1].weight.dtype == torch.float16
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


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim", [64, 80, 96])
def test_metal_rms_norm_rope_matches_separate(dtype, dim):
    torch.manual_seed(21)
    x = torch.randn(2, 4, 25, dim, device="mps", dtype=dtype)
    w = torch.randn(dim, device="mps", dtype=dtype)
    cos = torch.randn(25, dim // 2, device="mps", dtype=dtype)
    sin = torch.randn(25, dim // 2, device="mps", dtype=dtype)
    with torch.inference_mode():
        fused = mps_kernels.rms_norm_rope(x, w, 1e-6, cos, sin)
        separate = apply_rotary(mps_kernels.rms_norm(x, w, 1e-6), cos, sin)
    assert fused is not None
    assert torch.equal(fused.cpu(), separate.cpu())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("qkv_dw_kernel", [0, 7])
def test_cswin_2d_and_3d_t1_fused_match_cpu(dtype, qkv_dw_kernel):
    torch.manual_seed(22)
    tol = 5e-2 if dtype == torch.bfloat16 else 1e-2
    blk2 = blocks.CSwinBlock2D(32, 4, qkv_dw_kernel=qkv_dw_kernel).eval()
    nn.init.normal_(blk2.attn.proj.weight, std=0.1)
    nn.init.normal_(blk2.mlp.w_down.weight, std=0.1)
    x2 = torch.randn(2, 12, 16, 32)
    with torch.inference_mode():
        ref2 = blk2(x2)
        got2 = blk2.to("mps", dtype=dtype)(x2.to("mps", dtype=dtype)).float().cpu()
    torch.testing.assert_close(got2, ref2, atol=tol, rtol=tol)

    blk3 = blocks.CSwinBlock3D(32, 4, qkv_dw_kernel=qkv_dw_kernel).eval()
    nn.init.normal_(blk3.attn.proj.weight, std=0.1)
    nn.init.normal_(blk3.mlp.w_down.weight, std=0.1)
    x3 = torch.randn(2, 1, 12, 16, 32)
    with torch.inference_mode():
        ref3 = blk3(x3)
        got3 = blk3.to("mps", dtype=dtype)(x3.to("mps", dtype=dtype)).float().cpu()
    torch.testing.assert_close(got3, ref3, atol=tol, rtol=tol)


@pytest.mark.parametrize("qkv_dw_kernel", [0, 7])
@pytest.mark.parametrize("shift", [(0, 0), (4, 4), (4, 0), (0, 4)])
def test_swin_block_3d_t1_fast_path_matches_cpu(qkv_dw_kernel, shift):
    torch.manual_seed(23)
    blk = blocks.SwinBlock3D(32, 4, window_H=8, window_W=8, shift=shift,
                             qkv_dw_kernel=qkv_dw_kernel).eval()
    nn.init.normal_(blk.attn.proj.weight, std=0.1)
    nn.init.normal_(blk.mlp.w_down.weight, std=0.1)
    x_cpu = torch.randn(2, 1, 18, 22, 32)
    with torch.inference_mode():
        expected = blk(x_cpu)
        actual = blk.to("mps", dtype=torch.float16)(x_cpu.to("mps", dtype=torch.float16)).float().cpu()
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def test_downsample4_pretransposed_fp16_matches_conv2d():
    from corridorkey.fast_load import move_packed, pack_module_weights
    from corridorkey.runtime import _prepare_mps_stage_buffers

    torch.manual_seed(24)
    ds = blocks.Downsample4(16, 32, norm=False).eval().half()
    before_keys = set(ds.state_dict().keys())
    x = torch.randn(2, 16, 16, 20, dtype=torch.float16)
    with torch.inference_mode():
        expected = F.conv2d(x.float(), ds.conv.weight.float(), ds.conv.bias.float(), stride=4, padding=2)
    _prepare_mps_stage_buffers(ds, fuse_swiglu=True)
    assert hasattr(ds, "_w_t")
    assert ds.conv.weight.untyped_storage().data_ptr() == ds._w_t.untyped_storage().data_ptr()
    assert set(ds.state_dict().keys()) == before_keys
    pack_module_weights(ds)
    move_packed(ds, "mps")
    with torch.inference_mode():
        actual = ds(x.to("mps")).float().cpu()
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def test_project_patches_fp16_banded_matches_full():
    torch.manual_seed(25)
    conv = nn.ConvTranspose2d(16, 4, 32, stride=16, padding=8).half().to("mps")
    x = torch.randn(2, 10, 12, 16, device="mps", dtype=torch.float16) * 0.25
    with torch.inference_mode():
        full = _project_patches(x, conv, max_tokens=4096)
        banded = _project_patches(x, conv, max_tokens=24)  # 2 rows per band
    assert torch.equal(full.cpu(), banded.cpu())


def test_rvm_fused_qkv_matches_unfused():
    from corridorkey.fast_load import move_packed, pack_module_weights
    from corridorkey.runtime import _prepare_mps_rvm_buffers
    from corridorkey.rvm import _MHA

    torch.manual_seed(26)
    mha = _MHA(64, 4, 16).eval().half()
    before_keys = set(mha.state_dict().keys())
    x = torch.randn(2, 17, 64, dtype=torch.float16)
    with torch.inference_mode():
        ref = mha.to("mps")(x.to("mps")).float().cpu()
    mha.cpu()
    _prepare_mps_rvm_buffers(mha)
    assert set(mha.state_dict().keys()) == before_keys
    assert mha.query.weight.untyped_storage().data_ptr() == mha._w_qkv.untyped_storage().data_ptr()
    pack_module_weights(mha)
    move_packed(mha, "mps")
    with torch.inference_mode():
        got = mha(x.to("mps")).float().cpu()
    torch.testing.assert_close(got, ref, atol=5e-3, rtol=5e-3)


def test_metal_shader_library_compiles_on_mps():
    if hasattr(torch.mps, "compile_shader"):
        assert mps_kernels._library() is not None


def test_pack_module_weights_releases_without_gc():
    from corridorkey.fast_load import move_packed, pack_module_weights

    class RootWithBuffers(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("small_stat", torch.ones(4, dtype=torch.float32))
            self.lin = nn.Linear(1024, 1024, bias=True).half()

    torch.mps.empty_cache()
    base_alloc = torch.mps.current_allocated_memory()
    mod = RootWithBuffers()
    pack_module_weights(mod, min_bytes=0)
    move_packed(mod, "mps")
    torch.mps.synchronize()
    assert torch.mps.current_allocated_memory() > base_alloc + 1_000_000
    # Deleting the root module must release its packed GPU buffers immediately
    # by reference counting (no root -> _packed_weights -> root cycle).
    del mod
    torch.mps.empty_cache()
    assert torch.mps.current_allocated_memory() <= base_alloc + 65_536


def test_hann_stage1_single_frame_batch_hint_parity(tmp_path):
    from corridorkey.runtime import hann_stage1_stream
    import numpy as np

    class RecordingStage1(nn.Module):
        d_16 = 4
        cradio_dim = 4

        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
            self.seen_batches = []

        def forward(self, rgb, hint, moge, *, hint_quality=None, **kwargs):
            self.seen_batches.append(rgb.shape[0])
            b, t, _, h, w = rgb.shape
            # Combine rgb mean, hint mean, and hint_quality so any mismatch shows up.
            out = torch.empty(b, t, 4, h // 16, w // 16, device=rgb.device, dtype=torch.float32)
            for i in range(b):
                out[i, :, 0] = rgb[i].float().mean()
                out[i, :, 1] = hint[i].float().mean()
                out[i, :, 2] = hint_quality[i].float().mean()
                out[i, :, 3] = moge[i].float().mean()
            return {"baton": out, "aux": None, "bottleneck": None}

    def run_mode(mps_opt: bool):
        model = nn.Module()
        model.stage1 = RecordingStage1().to("mps")
        model.foundations = nn.Module()
        model.foundations.rvm = None
        model._mps_optimized = mps_opt
        model._mps_stage_dtype = torch.float16
        meta = {"num_frames": 3, "shape_hw": (16, 16)}
        cached_frames = [
            torch.full((3, 16, 16), float(i + 1) * 0.25, dtype=torch.bfloat16)
            for i in range(3)
        ]
        moge_t = torch.arange(3 * 4, dtype=torch.float16).reshape(3, 4, 1, 1) * 0.1
        cradio_t = torch.zeros(3, 4, 1, 1, dtype=torch.float16)
        hint0 = torch.full((1, 16, 16), 0.75, dtype=torch.float32)
        batons = [None] * 3
        hann_stage1_stream(
            model, "unused", meta, reader_cls=None, reader_kind="frame_dir",
            chunk=1, stride=1, baton_path=tmp_path / f"baton_{mps_opt}.f16",
            initial_hint=hint0, initial_hint_quality=0.95,
            full_hint_video_path=None, full_hint_quality=0.95,
            rvm_path=None,
            foundation_paths={
                "moge_tensor": moge_t, "moge_shape": tuple(moge_t.shape),
                "cradio_tensor": cradio_t, "cradio_shape": tuple(cradio_t.shape),
            },
            carry_hint_from_aux=False, carry_hint_quality=0.95,
            on_baton_frames=None, cached_model_frames=cached_frames,
            cached_batons=batons,
        )
        return np.stack(batons, axis=0), model.stage1.seen_batches

    ref, ref_batches = run_mode(False)
    batched, opt_batches = run_mode(True)
    assert ref_batches == [1, 1, 1]
    assert opt_batches == [2, 1]
    np.testing.assert_allclose(batched, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("qkv_dw_kernel", [0, 7])
@pytest.mark.parametrize("shift", [(0, 0), (8, 8), (8, 0), (0, 8)])
def test_sparse_swin_2d_matches_dense_on_active_tokens(qkv_dw_kernel, shift):
    import numpy as np
    from corridorkey.stage2 import _build_alive_window_plan

    torch.manual_seed(30)
    H, W, C = 40, 56, 64
    Hp = ((H + 15) // 16) * 16
    Wp = ((W + 15) // 16) * 16
    dev = torch.device("mps")
    attn = blocks.SwinAttention2D(C, 4, 16, qkv_dw_kernel=qkv_dw_kernel).eval().to(dev).half()
    with torch.no_grad():
        nn.init.normal_(attn.proj.weight, std=0.05)
        nn.init.normal_(attn.proj.bias, std=0.05)
        if attn.qkv_dw is not None:
            nn.init.normal_(attn.qkv_dw.dw.weight, std=0.1)
            nn.init.normal_(attn.qkv_dw.dw.bias, std=0.05)
            attn.qkv_dw._w_packed = (
                attn.qkv_dw.dw.weight[:, 0].permute(1, 2, 0).reshape(49, 3 * C).contiguous()
            )
    x = torch.randn(1, H, W, C, device=dev, dtype=torch.float16)
    act_np = np.zeros((H, W), dtype=np.bool_)
    act_np[6:32, 10:42] = True
    act_np[0:3, 0:3] = True
    act_np[H - 2:H, W - 2:W] = True
    idx_np = np.flatnonzero(act_np.reshape(-1)).astype(np.int64)
    idx_i32 = torch.from_numpy(idx_np.astype(np.int32)).to(dev)
    idx_l = idx_i32.long()
    rg = (blocks._shifted_region_groups_2d_cached(H, W, Hp, Wp, 16, shift[0], shift[1])
          if (shift[0] or shift[1])
          else blocks._padded_region_groups_2d_cached(H, W, Hp, Wp, 16))
    plan = _build_alive_window_plan(
        act_np, H, W, 16, shift[0], shift[1], idx_np, idx_i32, dev,
        build_dw7=(qkv_dw_kernel == 7),
    )
    with torch.inference_mode():
        y_dense = attn(x, shift=shift, region_groups=rg)
        y_sparse = attn(x, shift=shift, alive_plan=plan)
    torch.testing.assert_close(
        y_sparse.reshape(-1, C)[idx_l].float(),
        y_dense.reshape(-1, C)[idx_l].float(),
        atol=1e-2, rtol=1e-2,
    )


def test_sparse_cswin_2d_matches_dense_on_active_tokens():
    import numpy as np

    torch.manual_seed(31)
    H, W, C = 32, 48, 64
    dev = torch.device("mps")
    cs = blocks.CSwinAttention2D(C, 4).eval().to(dev).half()
    with torch.no_grad():
        nn.init.normal_(cs.proj.weight, std=0.05)
        nn.init.normal_(cs.proj.bias, std=0.05)
    x = torch.randn(1, H, W, C, device=dev, dtype=torch.float16)
    mask = np.zeros((H, W), dtype=np.bool_)
    mask[6:24, 10:36] = True
    idx_np = np.flatnonzero(mask.reshape(-1)).astype(np.int32)
    col_any, row_any = mask.any(axis=0), mask.any(axis=1)
    ac = np.flatnonzero(col_any).astype(np.int32)
    ar = np.flatnonzero(row_any).astype(np.int32)
    col_slot = np.full(W, -1, dtype=np.int32)
    col_slot[ac] = np.arange(ac.size, dtype=np.int32)
    row_slot = np.full(H, -1, dtype=np.int32)
    row_slot[ar] = np.arange(ar.size, dtype=np.int32)
    kv_idx = np.flatnonzero((col_any[None, :] | row_any[:, None]).reshape(-1)).astype(np.int32)
    kv_map = np.full(H * W, -1, dtype=np.int32)
    kv_map[kv_idx] = np.arange(kv_idx.size, dtype=np.int32)
    plan = {
        "idx_i32": torch.from_numpy(idx_np).to(dev),
        "alive_cols": torch.from_numpy(ac).to(dev),
        "alive_rows": torch.from_numpy(ar).to(dev),
        "col_slot": torch.from_numpy(col_slot).to(dev),
        "row_slot": torch.from_numpy(row_slot).to(dev),
        "kv_idx": torch.from_numpy(kv_idx).to(dev),
        "kv_map": torch.from_numpy(kv_map).to(dev),
        "n_ac": int(ac.size),
        "n_ar": int(ar.size),
    }
    with torch.inference_mode():
        y_dense = cs(x)
        y_sparse = cs(x, cswin_plan=plan)
    idx_l = plan["idx_i32"].long()
    torch.testing.assert_close(
        y_sparse.reshape(-1, C)[idx_l].float(),
        y_dense.reshape(-1, C)[idx_l].float(),
        atol=1e-2, rtol=1e-2,
    )


def test_aux_alpha_minmax16_and_sparse_depatch_and_exr_render():
    import numpy as np
    from corridorkey.runtime import _render_cutout_exr_mps_fast, _render_predictions_exr_torch
    from corridorkey.stage2 import _project_patches_sparse

    torch.manual_seed(32)
    dev = torch.device("mps")
    rows, cols = 6, 8
    # 1. aux_alpha_minmax16_fp16 vs ConvTranspose2d(k=16, s=8, p=4)
    baton = torch.randn(1, 32, rows, cols, device=dev, dtype=torch.float16) * 0.25
    deconv = nn.ConvTranspose2d(32, 1, 16, stride=8, padding=4).to(dev).half()
    with torch.inference_mode():
        ref_aux = F.conv_transpose2d(baton.float(), deconv.weight.float(), stride=8, padding=4)
        ref_aux = ref_aux.half().float() + deconv.bias.half().float().view(1, 1, 1, 1)
        ref_max = F.max_pool2d(ref_aux, 8, 8)[0, 0]
        ref_min = -F.max_pool2d(-ref_aux, 8, 8)[0, 0]
        w0 = deconv.weight[:, 0].flatten(1).contiguous()
        patches = baton[0].permute(1, 2, 0).contiguous().reshape(rows * cols, 32) @ w0
        got_max, got_min = mps_kernels.aux_alpha_minmax16_fp16(
            patches, float(deconv.bias[0].item()), rows, cols)
    torch.testing.assert_close(got_max.cpu(), ref_max.cpu(), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(got_min.cpu(), ref_min.cpu(), atol=5e-3, rtol=5e-3)

    # 2. _project_patches_sparse matches _project_patches on fully active grid
    conv = nn.ConvTranspose2d(16, 4, 32, stride=16, padding=8).half().to(dev)
    toks = torch.randn(1, rows, cols, 16, device=dev, dtype=torch.float16) * 0.25
    all_idx = torch.arange(rows * cols, device=dev, dtype=torch.int32)
    with torch.inference_mode():
        full = _project_patches(toks, conv)
        sparse = _project_patches_sparse(toks, conv, all_idx, all_idx)
    assert sparse is not None and torch.equal(full.cpu(), sparse.cpu())

    # 3. apply_sparse_replacements_fp16 matches PyTorch torch.where
    out = torch.randn(1, 4, rows * 16, cols * 16, device=dev, dtype=torch.float16)
    rgb = torch.randn(1, 3, rows * 16, cols * 16, device=dev, dtype=torch.float16)
    flags_np = np.random.default_rng(0).integers(0, 3, size=(rows, cols), dtype=np.int32)
    flags = torch.from_numpy(flags_np.reshape(-1)).to(dev)
    ref_out = out.clone()
    bg_m = F.interpolate(torch.from_numpy((flags_np == 1).astype(np.float32))[None, None].to(dev), size=(rows * 16, cols * 16), mode="nearest").bool()
    fg_m = F.interpolate(torch.from_numpy((flags_np == 2).astype(np.float32))[None, None].to(dev), size=(rows * 16, cols * 16), mode="nearest").bool()
    ref_out[:, 0:1] = torch.where(bg_m, torch.zeros_like(ref_out[:, 0:1]), ref_out[:, 0:1])
    ref_out[:, 1:4] = torch.where(bg_m, rgb, ref_out[:, 1:4])
    ref_out[:, 0:1] = torch.where(fg_m, torch.ones_like(ref_out[:, 0:1]), ref_out[:, 0:1])
    ref_out[:, 1:4] = torch.where(fg_m, rgb, ref_out[:, 1:4])
    with torch.inference_mode():
        assert mps_kernels.apply_sparse_replacements_fp16(out, rgb, flags)
    assert torch.equal(out.cpu(), ref_out.cpu())

    # 4. render_cutout_exr_bgra_f32 matches _render_predictions_exr_torch
    logits = (torch.randn(1, 4, 128, 128, device=dev, dtype=torch.float16) * 0.4).clamp(-1.2, 1.2)
    meta = {
        "shape_hw": (128, 128), "model_native_hw": (100, 120), "native_hw": (100, 120),
        "output_hw": (100, 120), "pad": (4, 4, 14, 14), "despill_strength": 0.6,
        "linear_brightness": 1.2, "linear_contrast": 1.1, "linear_contrast_pivot": 0.18,
    }
    checker = torch.zeros(3, 100, 120)
    with torch.inference_mode():
        ref_exr = _render_predictions_exr_torch(meta, {"cutout", "alpha"}, checker, logits)["cutout"]
        fast_exr = _render_cutout_exr_mps_fast(meta, logits).cpu().numpy()
    np.testing.assert_allclose(fast_exr, ref_exr, atol=1e-4, rtol=5e-4)


def test_fusion_swiglu_and_u8_lut_and_non_negative_srgb():
    import numpy as np
    from corridorkey import color_utils as cu
    from corridorkey.runtime import _prepare_mps_stage_buffers
    from corridorkey.video_io import preprocess_video_frame_views

    torch.manual_seed(33)
    dev = torch.device("mps")
    # 1. FusionLinSwiglu fused _w_gu matches unfused (w_gate.numel >= 500_000)
    fuse = blocks.FusionLinSwiglu(512, 256, 512).eval().half()
    with torch.no_grad():
        nn.init.normal_(fuse.w_down.weight, std=0.05)
        nn.init.normal_(fuse.w_down.bias, std=0.05)
    x = torch.randn(2, 12, 512 + 256, device=dev, dtype=torch.float16)
    with torch.inference_mode():
        ref_f = fuse.to(dev)(x)
    fuse.cpu()
    _prepare_mps_stage_buffers(fuse, fuse_swiglu=True)
    assert hasattr(fuse, "_w_gu")
    with torch.inference_mode():
        got_f = fuse.to(dev)(x)
    torch.testing.assert_close(got_f.float(), ref_f.float(), atol=5e-3, rtol=5e-3)

    # 2. uint8 LUT in preprocess_video_frame_views matches float32 path bit-for-bit
    bgr = np.random.default_rng(1).integers(0, 256, size=(64, 80, 3), dtype=np.uint8)
    meta = {
        "shape_hw": (64, 80), "model_native_hw": (64, 80), "native_hw": (64, 80),
        "pad": (0, 0, 0, 0),
        "linear_brightness": 1.15, "linear_contrast": 1.08, "linear_contrast_pivot": 0.18,
    }
    m_u8, d_u8, r_u8 = preprocess_video_frame_views(bgr, meta, need_model=True)
    m_f32, d_f32, r_f32 = preprocess_video_frame_views(bgr.astype(np.float32), meta, need_model=True)
    assert torch.equal(m_u8, m_f32) and torch.equal(d_u8, d_f32) and torch.equal(r_u8, r_f32)

    # 3. non_negative=True fast path in color_utils matches standard path on >= 0 inputs
    t = torch.linspace(0.0, 4.0, 256)
    with torch.inference_mode():
        assert torch.equal(cu.linear_to_srgb(t, non_negative=True), cu.linear_to_srgb(t))
        assert torch.equal(cu.srgb_to_linear(t, non_negative=True), cu.srgb_to_linear(t))


def test_full_spatial_kv_pool_respects_query_chunk_without_native_attention(monkeypatch):
    monkeypatch.setenv("CORRIDORKEY_MPS_NATIVE_ATTENTION", "0")
    torch.manual_seed(34)
    attn = blocks.FullSpatialAttention2D(32, 4).eval().to("mps", dtype=torch.float16)
    with torch.no_grad():
        nn.init.normal_(attn.proj.weight, std=0.05)
        nn.init.normal_(attn.proj.bias, std=0.05)
    attn.mps_kv_pool = 2
    attn.inference_max_attn_elems = 10_000_000
    x = torch.randn(1, 1, 32, 32, 32, device="mps", dtype=torch.float16)

    seen_dense = []
    seen_sparse = []
    orig_sdpa = F.scaled_dot_product_attention

    def record(bucket):
        def _wrapped(q, k, v, *args, **kwargs):
            bucket.append(int(q.shape[2]))
            return orig_sdpa(q, k, v, *args, **kwargs)
        return _wrapped

    with torch.inference_mode():
        attn.inference_query_chunk_tokens = 0
        ref_dense = attn(x)
        idx = torch.arange(0, 300, device="mps", dtype=torch.int32)
        sctx = {"idx": idx, "idx_l": idx.long(), "attn_sparse": True}
        ref_sparse = attn(x, sparse_ctx=sctx)

        attn.inference_query_chunk_tokens = 128
        monkeypatch.setattr(F, "scaled_dot_product_attention", record(seen_dense))
        got_dense = attn(x)
        monkeypatch.setattr(F, "scaled_dot_product_attention", record(seen_sparse))
        got_sparse = attn(x, sparse_ctx=sctx)

    assert seen_dense == [128] * 8
    assert seen_sparse == [128, 128, 44]
    torch.testing.assert_close(got_dense.float(), ref_dense.float(), atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(got_sparse.float(), ref_sparse.float(), atol=5e-3, rtol=5e-3)


def test_pipelined_mps_producer_exits_on_frame0_failure(monkeypatch):
    import threading
    from corridorkey import mps_pipeline

    class DummyWorker:
        def begin_clip(self):
            return 1
        def set_rvm_state(self, state):
            pass
        def submit(self, *args, **kwargs):
            pass

    class FailingFoundations(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))
        def forward(self, **kwargs):
            raise RuntimeError("simulated frame0 OOM")

    class DummyStage(nn.Module):
        cradio_dim = 0
        rvm_dim = 0
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

    model = nn.Module()
    model.foundations = FailingFoundations().to("mps")
    model.stage1 = DummyStage().to("mps")
    model.stage2 = DummyStage().to("mps")

    def fake_reader(source, meta, chunk_size=2, need_model=True):
        h, w = meta["shape_hw"]
        for t0 in range(0, meta["num_frames"], chunk_size):
            tc = min(chunk_size, meta["num_frames"] - t0)
            mod = torch.zeros(tc, 3, h, w, dtype=torch.bfloat16)
            disp = torch.zeros(tc, 3, h, w, dtype=torch.bfloat16)
            yield t0, mod, disp

    monkeypatch.setattr(mps_pipeline, "get_or_start_worker", lambda m: DummyWorker())
    monkeypatch.setattr("corridorkey.video_io.iter_video_frame_chunks", fake_reader)
    monkeypatch.setattr("corridorkey.runtime.ensure_stages_ready", lambda m: None)
    monkeypatch.setattr("corridorkey.fast_load.move_packed", lambda m, d: None)

    before_threads = {t.ident for t in threading.enumerate()}
    meta = {"num_frames": 6, "shape_hw": (64, 64)}
    with pytest.raises(RuntimeError, match="simulated frame0 OOM"):
        mps_pipeline.run_pipelined_mps_clip(
            model, "unused.mp4", meta,
            reader_kind="video", chunk=1, stride=1,
            initial_hint=None, initial_hint_quality=0.95,
            full_hint_video_path=None, full_hint_quality=0.95,
            carry_hint_from_aux=False, carry_hint_quality=0.95,
            on_baton_frames=lambda items: None,
        )
    after_threads = {t.ident for t in threading.enumerate() if t.is_alive()}
    assert after_threads.issubset(before_threads)


def test_preprocess_video_frame_lanczos_negative_edge_matches_signed_srgb():
    import numpy as np
    from corridorkey import color_utils as cu
    from corridorkey.video_io import center_pad_to_shape, preprocess_video_frame_views, resize_hwc_lanczos

    # Sharp black-to-white step edge causes negative Lanczos4 undershoot when resized.
    bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    bgr[:, 32:, :] = 255
    meta = {
        "shape_hw": (64, 64), "model_native_hw": (48, 48), "native_hw": (64, 64),
        "pad": (8, 8, 8, 8),
        "linear_brightness": 1.0, "linear_contrast": 1.0, "linear_contrast_pivot": 0.18,
    }
    resized = resize_hwc_lanczos(bgr[..., ::-1].astype(np.float32) / 255.0, (48, 48))
    assert float(resized.min()) < -0.04, "Expected negative Lanczos undershoot below -0.04"
    padded, _ = center_pad_to_shape(resized, 64, 64)
    expected_model = torch.from_numpy(
        cu.linear_to_asinh(cu.srgb_to_linear(padded)).transpose(2, 0, 1)
    ).to(dtype=torch.bfloat16)

    got_model, _, _ = preprocess_video_frame_views(bgr, meta, need_model=True)
    assert torch.equal(got_model, expected_model)


def test_prepare_mps_fp16_fast_approx_is_opt_in():
    def _make_dummy_model():
        m = nn.Module()
        m.foundations = nn.Module()
        m.foundations.moge = None
        m.foundations.cradio = None
        m.foundations.rvm = None
        m.stage1 = nn.Module()
        m.stage1.attn = blocks.FullSpatialAttention2D(32, 4)
        m.stage1.aux_depatchify = nn.Module()
        m.stage1.aux_depatchify.fourier = None
        m.stage1.aux_depatchify.deconv = nn.ConvTranspose2d(16, 4, 16, stride=8, padding=4)
        m.stage2 = nn.Module()
        m.stage2.attn = blocks.FullSpatialAttention2D(32, 4)
        m.stage2.mps_sparse_enabled = False
        return m

    exact = _make_dummy_model()
    _prepare_mps_inference(exact, bf16=False, fp16=True)
    assert exact._mps_fast_approx is False
    assert getattr(exact.stage1.attn, "mps_kv_pool", 1) == 1
    assert getattr(exact.stage2.attn, "mps_kv_pool", 1) == 1
    assert exact.stage2.mps_sparse_enabled is False
    assert not hasattr(exact.stage2, "_aux_alpha_w0")

    approx = _make_dummy_model()
    _prepare_mps_inference(approx, bf16=False, fp16=True, fast_approx=True)
    assert approx._mps_fast_approx is True
    assert getattr(approx.stage1.attn, "mps_kv_pool", 1) == 2
    assert getattr(approx.stage2.attn, "mps_kv_pool", 1) == 2
    assert approx.stage2.mps_sparse_enabled is True
    assert hasattr(approx.stage2, "_aux_alpha_w0")
    assert hasattr(approx.stage2, "_aux_alpha_b0")



