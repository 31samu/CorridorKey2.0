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
