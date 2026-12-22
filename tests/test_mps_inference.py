import pytest
import torch
from torch import nn

from corridorkey import video_io
from corridorkey.runtime import _prepare_mps_inference


@pytest.mark.parametrize("bf16", [False, True])
def test_mps_preparation_keeps_encoder_and_normalization(bf16):
    model = nn.Module()
    model.foundations = nn.Module()
    moge = model.foundations.moge = nn.Module()
    moge.encoder = nn.Sequential(nn.Conv2d(3, 4, 1), nn.LayerNorm(4))
    moge.neck = nn.Linear(4, 4)
    model.stage1 = nn.Linear(4, 2)
    model.stage2 = nn.Linear(2, 1)
    _prepare_mps_inference(model, bf16=bf16)
    assert moge.neck is None
    assert moge.encoder[1].weight.dtype == torch.float32
    expected = torch.bfloat16 if bf16 else torch.float32
    assert moge.encoder[0].weight.dtype == model.stage1.bias.dtype == expected
    assert all(not p.requires_grad for p in model.parameters())


def test_frame_reader_reuses_overlapping_windows(monkeypatch):
    calls = []
    meta = dict(frame_paths=list(range(5)), shape_hw=(3, 4))

    def decode(index, meta, *, need_model):
        calls.append(index)
        frame = torch.full((3, *meta["shape_hw"]), index + 0.125, dtype=torch.bfloat16)
        return frame, -frame, -frame

    monkeypatch.setattr(video_io, "preprocess_frame_dir_path", decode)
    reader = video_io.SequentialFrameDirWindowReader("", meta)
    try:
        for start in (0, 1):
            model, display, review = reader.window(start, start + 4)
            assert model.dtype == torch.bfloat16
            assert model[:, 0, 0, 0].tolist() == [i + 0.125 for i in range(start, start + 4)]
            assert torch.equal(display, -model) and torch.equal(review, display)
        assert sorted(calls) == list(range(5))
    finally:
        reader.close()


def test_mps_projections_reuse_checkpoint_parameters():
    from corridorkey.runtime import _MPSLinear, _prepare_mps_projections

    stage = nn.Sequential(nn.Linear(32, 32), nn.Sequential(nn.Linear(512, 1024))).eval().bfloat16()
    original = dict(stage.named_parameters())
    _prepare_mps_projections(stage)
    assert type(stage[0]) is nn.Linear
    assert isinstance(stage[1][0], _MPSLinear)
    assert not stage[1][0].training
    assert dict(stage.named_parameters()).keys() == original.keys()
    for name, param in stage.named_parameters():
        assert param is original[name]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")
@pytest.mark.parametrize("bias", [True, False])
def test_mps_projection_preserves_bf16_boundaries(monkeypatch, bias):
    from corridorkey.runtime import _prepare_mps_projections

    torch.manual_seed(12)
    stage = nn.Sequential(nn.Linear(512, 1024, bias=bias)).eval().bfloat16().to("mps")
    x = torch.randn(2, 256, 512, device="mps")
    linear = nn.functional.linear
    calls = []

    def record(inputs, weight, bias=None):
        calls.append((inputs.dtype, weight.dtype))
        return linear(inputs, weight, bias)

    _prepare_mps_projections(stage)
    monkeypatch.setattr(nn.functional, "linear", record)
    with torch.inference_mode(), torch.autocast("mps", dtype=torch.bfloat16):
        actual = stage(x)
        stage(x[:1])  # Below the 512-token threshold.
    assert calls == [(torch.float32, torch.float32), (torch.float32, torch.bfloat16)]
    weight = stage[0].weight
    expected = linear(x.bfloat16().float(), weight.float(), stage[0].bias.float() if bias else None)
    assert actual.dtype == weight.dtype == torch.bfloat16
    assert torch.equal(actual.cpu(), expected.bfloat16().cpu())


def test_meta_init_keeps_nonpersistent_buffers():
    from corridorkey.blocks import _build_depatch_fourier_basis
    from corridorkey.rope import _compute_periods

    def buffers():
        return _build_depatch_fourier_basis(4, 6), _compute_periods(16, 100.)

    with torch.device("meta"):
        actual = buffers()
    for value, expected in zip(actual, buffers()):
        assert torch.equal(value, expected)


def test_checkpoint_init_assigns_stage_weights_and_rejects_missing(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from corridorkey import model, runtime

    class Foundations(nn.Module):
        cradio_dim = moge_dim = rvm_dim = 0
        moge = None

        def __init__(self, device, encoder_only, **kwargs):
            super().__init__()
            assert device == "cpu" and encoder_only

    def stage(**kwargs):
        from corridorkey.fast_load import is_skip_init_active
        assert is_skip_init_active()
        layer = nn.Linear(3, 2)
        return layer

    paths = SimpleNamespace(validate=lambda: None, package_root=tmp_path, weights="test",
                            cradio_dir="", moge_checkpoint="", rvm_ckpt="", foundation_stats="")
    weights = {f"{name}.{key}": tensor for name in ("stage1", "stage2")
               for key, tensor in nn.Linear(3, 2).state_dict().items()}
    monkeypatch.setattr(model, "FrozenFoundations", Foundations)
    monkeypatch.setattr(model, "Stage1", stage)
    monkeypatch.setattr(model, "Stage2", stage)
    monkeypatch.setattr(runtime, "prepare_runtime_environment", lambda paths: None)
    monkeypatch.setattr(runtime, "load_runtime_checkpoint", lambda path: dict(
        format="corridorkey_v2_runtime_checkpoint", model_config={}, state_dict=weights))
    loaded = runtime.load_model(paths, "mps", mps_bf16=True)
    assert loaded._runtime_device == torch.device("mps")
    for name, value in loaded.named_parameters():
        assert torch.equal(value, weights[name].bfloat16())
    del weights["stage1.weight"]
    with pytest.raises(RuntimeError, match="stage1.weight"):
        runtime.load_model(paths, "mps", mps_bf16=True)


def test_moge_encoder_assignment_and_dtype_fallback(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    from corridorkey.foundations import build_moge_vitb

    class Encoder(nn.Linear):
        def enable_pytorch_native_sdpa(self):
            self.sdpa = True

    full = Mock(return_value=nn.Linear(2, 1))
    monkeypatch.setitem(sys.modules, "moge.model.modules", SimpleNamespace(DINOv2Encoder=Encoder))
    monkeypatch.setitem(sys.modules, "moge.model.v2", SimpleNamespace(
        MoGeModel=SimpleNamespace(from_pretrained=full)))
    path = tmp_path / "model.pt"
    config = dict(encoder=dict(in_features=2, out_features=1))
    weights = {"encoder.weight": torch.ones(1, 2), "encoder.bias": torch.zeros(1),
               "neck.weight": torch.ones(2, 2)}
    torch.save(dict(model_config=config, model=weights), path)
    model = build_moge_vitb("cpu", path, encoder_only=True)
    full.assert_not_called()
    assert model.encoder.sdpa and not hasattr(model, "neck")
    assert torch.equal(model.encoder.weight, weights["encoder.weight"])
    weights["encoder.weight"] = weights["encoder.weight"].half()
    torch.save(dict(model_config=config, model=weights), path)
    assert build_moge_vitb("cpu", path, encoder_only=True) is full.return_value
    full.assert_called_once_with(path)


def test_streaming_safetensors_and_casting(tmp_path):
    from safetensors.torch import save_file
    from corridorkey.fast_load import load_safetensors_streaming

    torch.manual_seed(7)
    src = {
        "a_f32": torch.randn(32, 64, dtype=torch.float32),
        "b_periods_h": torch.randn(16, dtype=torch.float32),
        "c_big": torch.randn(1024, 512, dtype=torch.float32),  # 2 MB > 1 MB chunk
        "d_bf16": torch.randn(8, 8, dtype=torch.bfloat16),
        "e_i64": torch.tensor([0, 1], dtype=torch.int64),
        "f_empty": torch.empty(0, dtype=torch.float32),
    }
    meta_in = {"format": "test", "version": "1"}
    path = tmp_path / "weights.safetensors"
    save_file(src, str(path), metadata=meta_in)

    def cast_fn(key, dtype):
        if dtype == torch.float32 and not key.endswith("periods_h"):
            return torch.float16
        return dtype

    meta_out, loaded = load_safetensors_streaming(
        path, target_dtype_fn=cast_fn, skip_keys={"d_bf16"}, use_nocache=True, chunk_mb=1)
    assert meta_out == meta_in
    assert set(loaded.keys()) == set(src.keys()) - {"d_bf16"}
    assert loaded["a_f32"].dtype == torch.float16 and torch.equal(loaded["a_f32"], src["a_f32"].half())
    assert loaded["b_periods_h"].dtype == torch.float32 and torch.equal(loaded["b_periods_h"], src["b_periods_h"])
    assert loaded["c_big"].dtype == torch.float16 and torch.equal(loaded["c_big"], src["c_big"].half())
    assert loaded["e_i64"].dtype == torch.int64 and torch.equal(loaded["e_i64"], src["e_i64"])
    assert loaded["f_empty"].numel() == 0 and loaded["f_empty"].dtype == torch.float16

    prepacked = {}
    _, grouped = load_safetensors_streaming(
        path, target_dtype_fn=cast_fn, skip_keys={"d_bf16"},
        group_fn=lambda k, dt, nb: "g" if dt == torch.float16 and nb > 0 else None,
        prepacked_out=prepacked, use_nocache=True, chunk_mb=1)
    assert len(prepacked["g"]) == 1
    assert grouped["a_f32"].untyped_storage().data_ptr() == prepacked["g"][0].untyped_storage().data_ptr()
    assert grouped["c_big"].untyped_storage().data_ptr() == prepacked["g"][0].untyped_storage().data_ptr()
    assert torch.equal(grouped["a_f32"], src["a_f32"].half())
    assert torch.equal(grouped["c_big"], src["c_big"].half())


def test_pack_module_weights_and_swiglu_view_sharing():
    from corridorkey import blocks
    from corridorkey.fast_load import move_packed, pack_module_weights
    from corridorkey.runtime import _prepare_mps_stage_buffers

    torch.manual_seed(3)
    mod = nn.Module()
    mod.mlp = blocks.SwiGLU(512, mult=2.0).half().eval().requires_grad_(False)
    mod.proj = nn.Linear(512, 512, bias=True).half().eval().requires_grad_(False)
    before_keys = set(mod.state_dict().keys())
    expected_wg = mod.mlp.w_gate.weight.clone()
    expected_wu = mod.mlp.w_up.weight.clone()
    expected_proj = mod.proj.weight.clone()

    _prepare_mps_stage_buffers(mod, fuse_swiglu=True)
    # w_gate and w_up must share storage with _w_gu (no duplicate allocation).
    assert mod.mlp.w_gate.weight.untyped_storage().data_ptr() == mod.mlp._w_gu.untyped_storage().data_ptr()
    assert mod.mlp.w_up.weight.untyped_storage().data_ptr() == mod.mlp._w_gu.untyped_storage().data_ptr()

    packed = pack_module_weights(mod, min_bytes=65536)
    assert packed is not None and len(packed.groups) == 1
    buf = packed.groups[0].buffer
    # Unique storage excludes duplicate w_gate/w_up.
    expected_elems = mod.mlp._w_gu.numel() + mod.mlp.w_down.weight.numel() + mod.proj.weight.numel()
    assert buf.numel() < expected_elems + 512
    assert set(mod.state_dict().keys()) == before_keys
    assert torch.equal(mod.mlp.w_gate.weight, expected_wg)
    assert torch.equal(mod.mlp.w_up.weight, expected_wu)
    assert torch.equal(mod.proj.weight, expected_proj)
    assert mod.mlp.w_gate.weight.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()

    if torch.backends.mps.is_available():
        move_packed(mod, "mps")
        assert mod.mlp._w_gu.device.type == "mps"
        assert mod.mlp.w_gate.weight.device.type == "mps"
        assert mod.mlp.w_gate.weight.untyped_storage().data_ptr() == packed.groups[0].buffer.untyped_storage().data_ptr()
        move_packed(mod, "cpu")
        assert mod.mlp._w_gu.device.type == "cpu"
        assert torch.equal(mod.mlp.w_gate.weight, expected_wg)
        assert torch.equal(mod.mlp.w_up.weight, expected_wu)


def test_skip_param_init_skips_constant_and_custom_inits(monkeypatch):
    from corridorkey import blocks
    from corridorkey.fast_load import skip_param_init

    sentinel = torch.full((4, 4), 7.5)
    t_zero, t_one, t_eye, t_const = (sentinel.clone() for _ in range(4))
    conv = nn.Conv2d(1, 4, 1)
    lin = nn.Linear(4, 4)
    conv.weight.data.fill_(3.25)
    lin.weight.data.fill_(2.5)
    zero_calls = []
    orig_zero = torch.Tensor.zero_

    def spy_zero(self):
        zero_calls.append(tuple(self.shape))
        return orig_zero(self)

    with skip_param_init():
        nn.init.zeros_(t_zero)
        nn.init.ones_(t_one)
        nn.init.eye_(t_eye)
        nn.init.constant_(t_const, 1.0)
        blocks.icnr_init_(conv, upscale_factor=2)
        blocks.icnr_init_linear_(lin, upscale_factor=2, out_channels_per_slot=1)
        monkeypatch.setattr(torch.Tensor, "zero_", spy_zero)
        blocks.FusionLinSwiglu(vfm_dim=8, aux_dim=4, out_dim=6, mult=1.0, bias=True)
        monkeypatch.undo()

    assert torch.equal(t_zero, sentinel)
    assert torch.equal(t_one, sentinel)
    assert torch.equal(t_eye, sentinel)
    assert torch.equal(t_const, sentinel)
    assert torch.all(conv.weight == 3.25)
    assert torch.all(lin.weight == 2.5)
    assert (6, 12) not in zero_calls

    # Restored after exiting the context manager.
    nn.init.zeros_(t_zero)
    assert torch.all(t_zero == 0)


def test_phase2_setup_release_stages_and_cache_clear(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from corridorkey import device, runtime

    moved = []

    class Mod:
        def __init__(self, name):
            self.name = name
            self.p = nn.Parameter(torch.zeros(1))
        def parameters(self):
            return iter([self.p])
        def to(self, target):
            moved.append((self.name, torch.device(target).type))
            return self
        def cpu(self):
            return self.to("cpu")

    cleared = []
    monkeypatch.setattr(runtime, "_clear_mps_index_caches", lambda: cleared.append(True))
    monkeypatch.setattr(runtime, "empty_cache", Mock())
    monkeypatch.setattr(runtime, "synchronize", Mock())

    model = SimpleNamespace(_runtime_device=torch.device("mps"),
                            foundations=Mod("f"), stage1=Mod("s1"), stage2=Mod("s2"))
    runtime._phase2_setup(model, release_stages=True)
    assert model.foundations is None and model.stage1 is None
    assert moved == [("s2", "mps")]
    assert cleared == [True]
    del model._runtime_device
    assert device.model_device(model).type == "cpu"
