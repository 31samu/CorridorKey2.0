import numpy as np
import pytest

from corridorkey import runtime


@pytest.mark.parametrize("index,expected", [
    (0, [[0, 1, 2, 3, 4]]),
    (1, [[1, 0], [1, 2, 3, 4]]),
    (4, [[4, 3, 2, 1, 0]]),
])
def test_hint_passes(index, expected):
    meta = dict(num_frames=5, frame_paths=list(range(5)))
    passes = runtime._hint_passes(meta, index, "hint.png", None)
    assert [meta["frame_paths"][part] for part in passes] == expected


@pytest.mark.parametrize("index,hint,video", [
    (-1, "mask", None), (5, "mask", None), (1, None, None), (2, "mask", "sequence"),
])
def test_invalid_hint(index, hint, video):
    with pytest.raises(ValueError, match="hint_frame_index"):
        runtime._hint_passes(dict(num_frames=5, frame_paths=range(5)), index, hint, video)


def test_video_only_supports_default_index():
    meta = dict(num_frames=5)
    assert runtime._hint_passes(meta, 0, None, "sequence") == [slice(None)]
    with pytest.raises(ValueError, match="frame directory"):
        runtime._hint_passes(meta, 1, "mask", None)


@pytest.mark.parametrize("memory", [False, True])
def test_directional_reconstruction(monkeypatch, tmp_path, memory):
    meta = dict(num_frames=5, frame_paths=list(range(5)))
    inputs = []
    for timeline in runtime._hint_passes(meta, 1, "mask", None):
        paths = meta["frame_paths"][timeline]
        part = dict(num_frames=len(paths), frame_paths=paths)
        inputs.append(runtime._TemporalPass(timeline, part, paths, tmp_path, None))

    def stage1(model, source, part, *, cached_batons, initial_hint, **kwargs):
        paths = part["frame_paths"]
        assert paths[0] == initial_hint
        assert kwargs["total_windows"] == 4
        assert kwargs["window_offset"] == (1 if paths[1] > paths[0] else 0)
        # Distinguish the two predictions for the shared frame.
        sign = -1 if paths[1] < paths[0] else 1
        for i, frame in enumerate(paths):
            cached_batons[i] = sign * (frame + 1)

    monkeypatch.setattr(runtime, "hann_stage1_stream", stage1)
    batons = [None] * 5 if memory else None
    frames = [None] * 5
    path = tmp_path / "batons"
    runtime._run_temporal_passes(inputs, batons, frames, path, (5,), None, "",
                                 initial_hint=1, chunk=2, stride=1)
    if not memory:
        batons = np.fromfile(path, dtype=np.float16).tolist()
    assert batons == [-1, 2, 3, 4, 5]
    assert frames == list(range(5))
