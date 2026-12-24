from types import SimpleNamespace
from unittest.mock import Mock
import os

import pytest
import torch

from corridorkey import device
from corridorkey.runtime import _phase1_setup, _phase2_setup


def test_cuda_remains_preferred(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    assert device.select_device().type == 'cuda'


def test_apple_gpu_selection(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    assert device.select_device().type == 'mps'


def test_missing_gpu_has_actionable_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA GPU or an Apple Metal GPU'):
        device.select_device()


def test_low_memory_phases_keep_execution_device(monkeypatch):
    from corridorkey import runtime
    monkeypatch.setattr(runtime, 'empty_cache', Mock())
    monkeypatch.setattr(runtime, 'synchronize', Mock())
    class Module:
        def __init__(self):
            self.device = torch.device('cpu')
        def parameters(self):
            return iter([SimpleNamespace(device=self.device)])
        def to(self, target):
            self.device = torch.device(target)
        def cpu(self):
            self.to('cpu')
    model = SimpleNamespace(_runtime_device=torch.device('mps'),
                            foundations=Module(), stage1=Module(), stage2=Module())
    _phase1_setup(model, stage1_on_gpu=False)
    assert model.foundations.device.type == 'mps'
    assert model.stage1.device.type == model.stage2.device.type == 'cpu'
    _phase2_setup(model)
    assert model.foundations.device.type == model.stage1.device.type == 'cpu'
    assert model.stage2.device.type == 'mps'
    _phase1_setup(model)
    assert model.foundations.device.type == model.stage1.device.type == 'mps'
    assert model.stage2.device.type == 'cpu'


def test_cuda_budget_preserves_upstream_semantics(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda dev: (12 * 2**30, 16 * 2**30))
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda dev: 2 * 2**30)
    assert device.memory_budget_gb('cuda') == 14


def test_mps_budget_never_negative(monkeypatch):
    monkeypatch.setattr(torch.mps, 'recommended_max_memory', lambda: 40 * 2**30)
    monkeypatch.setattr(torch.mps, 'driver_allocated_memory', lambda: 30 * 2**30)
    monkeypatch.setattr(torch.mps, 'current_allocated_memory', lambda: 2 * 2**30)
    assert device.memory_budget_gb('mps') == 0


def test_auto_mps_profile_bounds_4k_batches(monkeypatch):
    from corridorkey.runtime import InferenceConfig, apply_auto_vram
    monkeypatch.setattr(torch.mps, 'recommended_max_memory', lambda: 32 * 2**30)
    monkeypatch.setattr(torch.mps, 'driver_allocated_memory', lambda: 3 * 2**30)
    monkeypatch.setattr(torch.mps, 'current_allocated_memory', lambda: 2 * 2**30)
    cfg = InferenceConfig(auto_vram=True)
    apply_auto_vram(cfg, (2176, 3840), 302, 'mps')
    assert (cfg.hann_chunk, cfg.hann_stride, cfg.low_vram) == (8, 4, True)
    assert cfg.low_vram_full_attn_query_chunk_tokens == 512
    assert cfg.low_vram_swin_window_batch == 4
    assert cfg.low_vram_mlp_chunk_tokens == 16384


def test_auto_cuda_profile_keeps_original_batches(monkeypatch):
    from corridorkey.runtime import InferenceConfig, apply_auto_vram
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda dev: (12 * 2**30, 16 * 2**30))
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda dev: 2 * 2**30)
    cfg = InferenceConfig(auto_vram=True)
    apply_auto_vram(cfg, (2176, 3840), 302, 'cuda')
    assert (cfg.hann_chunk, cfg.hann_stride, cfg.low_vram) == (12, 6, True)
    assert cfg.low_vram_full_attn_query_chunk_tokens == 2048
    assert cfg.low_vram_swin_window_batch == 16
    assert cfg.low_vram_mlp_chunk_tokens == 65536


@pytest.mark.parametrize('native_attention', [False, True])
def test_small_mps_auto_profile_bounds_foundations_and_spatial_attention(monkeypatch, native_attention):
    from corridorkey.runtime import InferenceConfig, apply_auto_vram
    monkeypatch.setattr('corridorkey.runtime.native_attention_available', lambda: native_attention)
    monkeypatch.setattr(torch.mps, 'recommended_max_memory', lambda: 11 * 2**30)
    monkeypatch.setattr(torch.mps, 'driver_allocated_memory', lambda: 3 * 2**30)
    monkeypatch.setattr(torch.mps, 'current_allocated_memory', lambda: 2 * 2**30)
    cfg = InferenceConfig(auto_vram=True)
    apply_auto_vram(cfg, (2176, 3840), 302, 'mps')
    assert (cfg.hann_chunk, cfg.hann_stride, cfg.low_vram) == (1, 1, True)
    assert cfg.low_vram_foundation_chunk == 1
    assert cfg.low_vram_full_attn_query_chunk_tokens == (512 if native_attention else 128)
    assert cfg.low_vram_swin_window_batch == (4 if native_attention else 1)
    assert cfg.low_vram_mlp_chunk_tokens == (16384 if native_attention else 4096)


def test_auto_memory_defaults_preserve_explicit_environment(monkeypatch):
    high = 'PYTORCH_MPS_HIGH_WATERMARK_RATIO'
    low = 'PYTORCH_MPS_LOW_WATERMARK_RATIO'
    monkeypatch.delenv(high, raising=False)
    monkeypatch.delenv(low, raising=False)
    device.configure_auto_memory('cuda')
    assert high not in os.environ and low not in os.environ
    device.configure_auto_memory('mps')
    assert (os.environ[high], os.environ[low]) == ('0.5', '0.4')
    monkeypatch.setenv(high, '0.3')
    monkeypatch.delenv(low)
    device.configure_auto_memory('mps')
    assert os.environ[high] == '0.3' and low not in os.environ


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='Apple GPU required')
def test_nondivisible_area_resize_matches_cpu():
    x = torch.arange(2*3*128*128, dtype=torch.float32).reshape(2,3,128,128).remainder(251).to(torch.bfloat16)
    expected = torch.nn.functional.interpolate(x, size=(28,28), mode='area')
    actual = device.area_resize(x.to('mps'), (28,28)).cpu()
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)


def test_mps_budget_accounts_for_driver_overhead(monkeypatch):
    monkeypatch.setattr(torch.mps, 'recommended_max_memory', lambda: 12 * 2**30)
    monkeypatch.setattr(torch.mps, 'driver_allocated_memory', lambda: 2 * 2**30)
    monkeypatch.setattr(torch.mps, 'current_allocated_memory', lambda: 1 * 2**30)
    assert device.memory_budget_gb('mps') == pytest.approx(3.8)


@pytest.mark.parametrize('backend,auto,count,failure,expected', [
    ('mps', True, 9, RuntimeError('MPS backend out of memory (test)'), [80, 4, 2, 1]),
    ('mps', True, 21, torch.OutOfMemoryError('test'), [80, 16, 12, 8, 6, 4, 2, 1]),
    ('mps', True, 9, RuntimeError('writer failed'), [80]),
    ('mps', False, 9, RuntimeError('MPS backend out of memory'), [4]),
    ('cuda', True, 21, torch.OutOfMemoryError('test'), [80]),
])
def test_auto_retry_limits(monkeypatch, tmp_path, backend, auto, count, failure, expected):
    from corridorkey import runtime
    model = SimpleNamespace(_runtime_device=backend)
    meta = dict(num_frames=count, shape_hw=(256, 512), frame_paths=[f'{i}.png' for i in range(count)])
    monkeypatch.setattr(runtime, 'probe_frame_dir_meta', lambda *a, **kw: meta)
    monkeypatch.setattr(runtime, 'memory_budget_gb', lambda _: 10)
    monkeypatch.setattr(runtime, 'move_packed', Mock())
    monkeypatch.setattr(runtime, 'empty_cache', Mock())
    monkeypatch.setattr(runtime, '_clear_mps_index_caches', Mock())
    attempts = []

    def attempt(model, source, output, cfg, *args, **kwargs):
        if attempts:
            assert cfg.low_vram and cfg.hann_stride == max(1, cfg.hann_chunk // 2)
            assert cfg.low_vram_foundation_chunk == cfg.stage2_batch == 1
        attempts.append(cfg.hann_chunk)
        raise failure

    monkeypatch.setattr(runtime, '_run_clip', attempt)
    cfg = runtime.InferenceConfig(auto_vram=auto, hann_chunk=4, temp_dir=tmp_path)
    with pytest.raises(RuntimeError, match=str(failure).split(' (')[0]):
        runtime.run_inference(model, tmp_path, tmp_path, cfg, None, initial_hint_path='hint.png',
                              hint_frame_index=4, hint_video_path=None, release_stages=True)
    assert attempts == expected
    assert runtime.empty_cache.call_count == len(expected) - 1


@pytest.mark.parametrize('chunk,previous', [(6, 4), (12, 8), (16, 12), (32, 24), (64, 48)])
def test_auto_intermediate_windows(chunk, previous):
    from corridorkey import runtime
    shape = (768, 1280)
    peak = runtime.estimate_peak_vram_gb(0.98304, chunk, True)
    threshold = peak * runtime._VRAM_MARGIN_SCALE + runtime._VRAM_MARGIN_GB
    assert runtime.select_vram_profile(shape, 100, threshold)[:3] == (chunk, chunk // 2, True)
    assert runtime.select_vram_profile(shape, 100, threshold - 0.001)[0] == previous
