"""Regression for corrupted valid pixels during Stage 1 window padding."""
import pytest
import torch
import torch.nn.functional as F

from corridorkey.blocks import _pad_swin3d


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple GPU required")
@pytest.mark.parametrize("shape", [
    (1, 1, 136, 240, 512),   # UHD gate tokens
    (1, 1, 136, 240, 1536),  # UHD queries, keys and values
    (1, 1, 72, 120, 512),
    (1, 2, 17, 32, 64),
    (1, 1, 120, 200, 512),
    (1, 2, 17, 28, 64),
    (1, 2, 16, 19, 64),
])
def test_mps_swin3d_padding_matches_cpu(shape):
    _, _, h, w, _ = shape
    x = torch.randn(shape, dtype=torch.float16)
    pad_h, pad_w = (-h) % 16, (-w) % 16
    actual = _pad_swin3d(x.to("mps"), pad_h, pad_w).cpu()
    expected = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    assert torch.equal(actual, expected)
