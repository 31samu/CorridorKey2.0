"""Check the overlapping 32x32 Stage 2 output head, including band boundaries."""
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from corridorkey.stage2 import _project_patches, _supports_patch_projection


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("rows,cols,budget", [(1, 1, 1), (5, 3, 6), (3, 7, 4), (4, 2, 4096)])
def test_projection_matches_transposed_convolution(device, rows, cols, budget):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Apple GPU required")
    # Binary fractions keep accumulation exact so this also detects a single
    # shifted channel, omitted corner, missing overlap or incorrect bias order.
    torch.manual_seed(7)
    conv = torch.nn.ConvTranspose2d(8, 4, 32, stride=16, padding=8)
    with torch.inference_mode():
        conv.weight.copy_(torch.randint(-5, 6, conv.weight.shape) / 32)
        conv.bias.copy_(torch.tensor([0.03125, 0.125, -0.5, 0.75]))
        x = torch.randint(-6, 7, (2, rows, cols, 8)).float() / 4
        expected = F.conv_transpose2d(
            x.permute(0, 3, 1, 2), conv.weight, stride=16, padding=8
        ).bfloat16() + conv.bias.bfloat16()[None, :, None, None]
        out = _project_patches(x.to(device), conv.bfloat16().to(device), max_tokens=budget)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.cpu(), expected)


def test_projection_rejects_other_heads():
    head = SimpleNamespace(deconv=None, fourier=None)
    assert not _supports_patch_projection(head)
    head.deconv = torch.nn.ConvTranspose2d(8, 4, 32, stride=16, padding=8)
    assert _supports_patch_projection(head)
    head.fourier = torch.nn.Identity()
    assert not _supports_patch_projection(head)
    head.fourier = None
    head.deconv = torch.nn.ConvTranspose2d(8, 4, 48, stride=16, padding=16)
    assert not _supports_patch_projection(head)
