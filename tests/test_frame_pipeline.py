import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from corridorkey import video_io
from corridorkey.runtime import _prepass_batches


@pytest.mark.parametrize("rvm,vfm", [(3, 4), (5, 2), (4, 4), (0, 3), (2, 0)])
def test_shared_pass_preserves_order_and_independent_batches(monkeypatch, rvm, vfm):
    calls = []
    count = 11

    def decode(index, meta, *, need_model):
        assert not need_model
        calls.append(index)
        display = torch.tensor([index])
        return None, display, display

    monkeypatch.setattr(video_io, "preprocess_frame_dir_path", decode)
    chunks = video_io.iter_frame_dir_chunks(
        "", {"frame_paths": range(count)}, chunk_size=min(filter(bool, (rvm, vfm))),
        need_model=False)
    actual = {"rvm": [], "vfm": []}
    for name, start, frames in _prepass_batches(chunks, count, rvm, vfm):
        actual[name].append((start, frames.flatten().tolist()))
    assert sorted(calls) == list(range(count))
    for name, size in (("rvm", rvm), ("vfm", vfm)):
        expected = [(i, list(range(i, min(i + size, count))))
                    for i in range(0, count, size)] if size else []
        assert actual[name] == expected


@pytest.mark.parametrize("linear", [True, False])
def test_selective_views_match_full_preprocessing(monkeypatch, linear):
    raw = np.linspace(-0.2, 1.5, 12 * 8 * 3, dtype=np.float32).reshape(8, 12, 3)
    monkeypatch.setattr(video_io, "read_image_rgb", lambda path: raw)
    meta = dict(shape_hw=(8, 8), model_native_hw=(4, 6), exr_linear=linear)
    model, display, _ = video_io.preprocess_frame_dir_path("", meta, need_model=True)
    _, foundation, _ = video_io.preprocess_frame_dir_path("", meta, need_model=False)
    assert torch.equal(foundation, display)
    if linear:
        monkeypatch.setattr(video_io.cu, "linear_to_srgb", lambda x: pytest.fail("unused view"))
    only, unused, review = video_io.preprocess_frame_dir_path(
        "", meta, need_model=True, need_display=False)
    assert torch.equal(model, only)
    assert unused is review is None


def test_prefetch_restores_order_and_propagates_errors(monkeypatch):
    second = threading.Event()

    def decode(index, meta, *, need_model, need_display):
        assert need_model and not need_display
        if index == 0:
            assert second.wait(timeout=5)
        elif index == 1:
            second.set()
        else:
            raise OSError("broken EXR")
        return torch.tensor(index), None, None

    monkeypatch.setattr(video_io, "preprocess_frame_dir_path", decode)
    reader = video_io.SequentialFrameDirWindowReader("", {"frame_paths": range(3)}, model_only=True)
    try:
        assert reader.window(0, 2)[0].tolist() == [0, 1]
        with pytest.raises(OSError, match="broken EXR"):
            reader.window(1, 3)
    finally:
        reader.close()


def test_exr_workers_keep_frame_numbers(monkeypatch, tmp_path):
    pair = threading.Barrier(2)
    written = {}

    def write(path, frame, params):
        if frame.item() < 2:
            pair.wait(timeout=5)
        written[Path(path).name] = frame.item()
        return True

    monkeypatch.setattr(video_io, "imwrite_unicode", write)
    writer = video_io.ImageSequenceWriter(tmp_path, 25, (1, 1), channels=1)
    try:
        writer.write_many(np.arange(8, dtype=np.float32).reshape(8, 1, 1, 1))
    finally:
        writer.release()
    assert written == {f"frame_{i:06d}.exr": i for i in range(8)}


def test_wait_for_input_ready(monkeypatch, tmp_path):
    import infer

    monkeypatch.delenv("CORRIDORKEY_WAIT_INPUT_READY", raising=False)
    monkeypatch.delenv("CORRIDORKEY_WAIT_INPUT_ABORT", raising=False)
    infer._wait_for_input_ready()

    ready = tmp_path / "bake.ready"
    abort = tmp_path / "bake.abort"
    monkeypatch.setenv("CORRIDORKEY_WAIT_INPUT_READY", str(ready))
    monkeypatch.setenv("CORRIDORKEY_WAIT_INPUT_ABORT", str(abort))

    timer = threading.Timer(0.03, ready.touch)
    timer.start()
    try:
        infer._wait_for_input_ready()
    finally:
        timer.cancel()
    assert ready.is_file()

    ready.unlink()
    abort.touch()
    with pytest.raises(SystemExit) as exc:
        infer._wait_for_input_ready()
    assert exc.value.code == 1
