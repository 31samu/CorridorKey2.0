import numpy as np
import pytest

from corridorkey import video_io
from corridorkey.video_io import ImageSequenceWriter, cv2


@pytest.mark.parametrize("dtype", ["half", "float"])
@pytest.mark.parametrize("compression", ["zip", "piz", "none"])
def test_exr_cache(tmp_path, dtype, compression):
    frame = np.full((32, 48, 4), [-0.125, 0.12345, 2.5, 0.375], dtype=np.float32)
    writer = ImageSequenceWriter(tmp_path, 25, (48, 32), channels=4, dtype=dtype,
                                 compression=compression)
    writer.write(frame)
    writer.release()
    path = tmp_path / "frame_000000.exr"
    actual = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    expected = frame.astype(np.float16).astype(np.float32) if dtype == "half" else frame
    np.testing.assert_array_equal(actual, expected)
    # EXR header compression attribute. NONE = 0, ZIP = 3, PIZ = 4.
    header = path.read_bytes().split(b"compression\0compression\0", 1)[1]
    assert header[4] == {"none": 0, "zip": 3, "piz": 4}[compression]


def test_png_cache(tmp_path):
    frames = np.full((2, 4, 8, 4), [-0.5, 0.5, 2.0, 0.25], dtype=np.float32)
    writer = ImageSequenceWriter(tmp_path, 25, (8, 4), channels=4, file_format="png")
    writer.write_many(frames)
    writer.release()
    for i in range(2):
        data = cv2.imread(str(tmp_path / f"frame_{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        assert data.dtype == np.uint16
        np.testing.assert_array_equal(data[0, 0], [0, 32768, 65535, 16384])


def test_writer_reports_disk_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    writer = ImageSequenceWriter(tmp_path, 25, (8, 4), channels=4, maxsize=1)
    writer.write(np.zeros((4, 8, 4), dtype=np.float32))
    with pytest.raises(RuntimeError, match="imwrite failed"):
        writer.release()


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_compact_png_precision(tmp_path, channels):
    ramp = np.linspace(-0.1, 1.1, 8192, dtype=np.float32).reshape(8, 1024, 1)
    frame = np.repeat(ramp, channels, axis=2)
    writer = ImageSequenceWriter(tmp_path, 25, (1024, 8), channels=channels,
                                 file_format="png", png_rgb_bits=10)
    writer.write(frame)
    writer.release()
    data = cv2.imread(str(tmp_path / "frame_000000.png"), cv2.IMREAD_UNCHANGED)
    assert data.dtype == np.uint16
    data = data.reshape(frame.shape)
    clipped = np.clip(ramp[..., 0], 0, 1)
    if channels >= 3:
        expected = np.rint(np.rint(clipped * 1023) / 1023 * 65535)
        assert np.unique(data[..., 0]).size == 1024
        for channel in range(3):
            np.testing.assert_array_equal(data[..., channel], expected)
    if channels in (1, 4):
        np.testing.assert_array_equal(data[..., -1], np.rint(clipped * 65535))
    np.testing.assert_array_equal(frame, np.repeat(ramp, channels, axis=2))


def test_windows_unicode_image_io(tmp_path, monkeypatch):
    folder = tmp_path / "shot_äöü"
    folder.mkdir()
    monkeypatch.setattr(video_io.sys, "platform", "win32")
    monkeypatch.setattr(cv2, "imread", lambda *args: (_ for _ in ()).throw(AssertionError("cv2.imread")))
    monkeypatch.setattr(cv2, "imwrite", lambda *args: (_ for _ in ()).throw(AssertionError("cv2.imwrite")))
    frame = np.full((8, 12, 4), [-0.25, 0.5, 2.0, 0.75], dtype=np.float32)
    writer = ImageSequenceWriter(folder, 24, (12, 8), channels=4, dtype="half", compression="zip")
    writer.write(frame)
    writer.release()
    out_exr = folder / "frame_000000.exr"
    loaded = video_io.imread_unicode(out_exr, cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(loaded, frame.astype(np.float16).astype(np.float32))
    out_png = folder / "hint_äöü.png"
    hint = np.full((8, 12, 3), 32768, dtype=np.uint16)
    assert video_io.imwrite_unicode(out_png, hint, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    np.testing.assert_array_equal(video_io.imread_unicode(out_png, cv2.IMREAD_UNCHANGED), hint)
    assert video_io.imread_unicode(folder / "missing_äöü.png") is None


def test_safe_remove_tolerates_permission_error(tmp_path, monkeypatch):
    target = tmp_path / "locked.f16"
    target.write_bytes(b"data")
    monkeypatch.setattr(video_io.os, "remove", lambda *args: (_ for _ in ()).throw(PermissionError("in use")))
    video_io.safe_remove(target)


def test_scaled_cutout_restores_native_size():
    import torch
    from corridorkey.runtime import _render_predictions_exr_torch, _resize_output_torch

    meta = dict(model_native_hw=(3, 5), output_hw=(7, 11), pad=(1, 2, 2, 3),
                despill_strength=0.0)
    logits = torch.zeros(2, 4, 8, 8)
    logits[:, 0, 2:5, 1:6] = torch.arange(5) / 4
    logits[1, 1, 2:5, 1:6] = 0.5
    output = _render_predictions_exr_torch(meta, {"cutout", "alpha"}, None, logits)
    assert output["cutout"].shape == (2, 7, 11, 4)
    expected = video_io.resize_chw_lanczos(logits[0, :1, 2:5, 1:6].numpy(), (7, 11))
    np.testing.assert_allclose(output["cutout"][0, :, :, 3], expected[0].clip(0, 1))
    np.testing.assert_array_equal(output["alpha"], output["cutout"][..., 3:])
    assert output["cutout"][1, :, :, 2].min() > output["cutout"][0, :, :, 2].max()
    assert _resize_output_torch(logits, dict(model_native_hw=(8, 8), output_hw=(8, 8))) is logits
