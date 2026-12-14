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
