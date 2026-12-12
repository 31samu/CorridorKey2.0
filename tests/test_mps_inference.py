from types import SimpleNamespace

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


def test_cache_reuses_exact_views_in_overlapping_windows(tmp_path, monkeypatch):
    calls = []
    meta = dict(frame_paths=list(range(5)), shape_hw=(3, 4))

    def decode(index, meta, *, need_model):
        calls.append(index)
        frame = torch.full((3, *meta["shape_hw"]), index + 0.125, dtype=torch.bfloat16)
        return frame, -frame, -frame

    monkeypatch.setattr(video_io, "preprocess_frame_dir_path", decode)
    cache = video_io.FrameViewCache.build(tmp_path, meta, 1)
    meta["frame_cache"] = cache
    try:
        chunks = list(video_io.iter_frame_dir_chunks("", meta, chunk_size=2, need_model=False))
        assert [start for start, _, _ in chunks] == [0, 2, 4]
        reader = video_io.SequentialFrameDirWindowReader("", meta)
        for start in (0, 1):
            model, display, review = reader.window(start, start + 4)
            assert model.dtype == torch.bfloat16
            assert model[:, 0, 0, 0].tolist() == [i + 0.125 for i in range(start, start + 4)]
            assert torch.equal(display, -model) and torch.equal(review, display)
        assert sorted(calls) == list(range(5))
    finally:
        cache.close()
    assert cache.file.closed and not list(tmp_path.iterdir())


def test_cache_skips_oversize_or_low_space(tmp_path, monkeypatch):
    meta = dict(frame_paths=["absent"], shape_hw=(720, 1280))
    assert video_io.FrameViewCache.build(tmp_path, meta, 1) is None
    monkeypatch.setattr(video_io.shutil, "disk_usage", lambda _: SimpleNamespace(free=100))
    assert video_io.FrameViewCache.build(tmp_path, meta, 100) is None


def test_decode_error_closes_cache(tmp_path, monkeypatch):
    handle = video_io.tempfile.TemporaryFile(dir=tmp_path)
    monkeypatch.setattr(video_io.tempfile, "TemporaryFile", lambda dir: handle)

    def fail(*args, **kwargs):
        raise ValueError("decode failed")

    monkeypatch.setattr(video_io, "preprocess_frame_dir_path", fail)
    with pytest.raises(ValueError, match="decode failed"):
        video_io.FrameViewCache.build(tmp_path, dict(frame_paths=["bad"], shape_hw=(2, 2)), 1)
    assert handle.closed
