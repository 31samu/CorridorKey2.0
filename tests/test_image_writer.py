import numpy as np
import pytest

from corridorkey.video_io import ImageSequenceWriter, cv2


@pytest.mark.parametrize("dtype", ["half", "float"])
@pytest.mark.parametrize("compression", ["zip", "none"])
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
    # EXR header compression attribute. ZIP = 3, no compression = 0.
    header = path.read_bytes().split(b"compression\0compression\0", 1)[1]
    assert header[4] == (3 if compression == "zip" else 0)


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
