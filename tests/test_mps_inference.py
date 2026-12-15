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
        assert calls == list(range(5))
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
        layer = nn.Linear(3, 2)
        assert layer.weight.is_meta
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
