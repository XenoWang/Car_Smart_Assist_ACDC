"""Controlled, weight-free probes for the two independent frozen candidates."""

import math

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from car_smart_assist.perception.frozen_contrast import enhance_lightness, sppf_frame_correction


class SPPF(nn.Module):
    """Only the contracted output normalization is needed for the analytic case."""

    def __init__(self):
        super().__init__()
        self.cv2 = nn.Module()
        self.cv2.bn = nn.BatchNorm2d(2, eps=1.0)


def fixture():
    model = nn.Module()
    model.model = nn.ModuleList([nn.Identity() for _ in range(9)] + [SPPF()])
    bn = model.model[9].cv2.bn
    model.requires_grad_(False).eval()
    bn.running_mean.copy_(torch.tensor([1.0, -5.0]))
    bn.running_var.copy_(torch.tensor([3.0, 8.0]))
    bn.weight.copy_(torch.tensor([2.0, -4.0]))
    bn.bias.copy_(torch.tensor([-1.0, 0.5]))
    x = torch.full((1, 2, 36, 36), 1000.0)
    x[:, :, 28:] = -2000.0
    x[:, 0, 8:28, :18] = 2.0
    x[:, 0, 8:28, 18:] = 10.0
    x[:, 1, 8:28] = -3.0
    return model, bn, x


@torch.no_grad()
def test_channelwise_population_moments_affine_and_padding():
    model, bn, x = fixture()
    source = x.clone()
    state = {name: value.clone() for name, value in model.state_dict().items()}
    ordinary = bn(x)
    # Centers at y=240, 272, 880, 912 bracket the content interval [252,900).
    # Channel 0 has 360 twos and 360 tens, mean 6 and population variance 16.
    # Source std=2, mixed mean=1.5. Channel 1 is constant, with mixed std=2.8.
    expected = ordinary.clone()
    expected[:, 0, 8:28, :18] = 1 / (1.8 + math.sqrt(17) / 10) - 1
    expected[:, 0, 8:28, 18:] = 17 / (1.8 + math.sqrt(17) / 10) - 1
    expected[:, 1, 8:28] = 0.5 - 4 * 1.8 / 2.8
    with sppf_frame_correction(model):
        observed = bn(x)
        torch.testing.assert_close(observed, expected, atol=2e-6, rtol=1e-6)
        assert torch.equal(observed[:, :, :8], ordinary[:, :, :8])
        assert torch.equal(observed[:, :, 28:], ordinary[:, :, 28:])
        assert not torch.equal(observed, ordinary)
        # A preceding unrelated frame must not supply a rolling estimate.
        bn(torch.zeros_like(x))
        assert torch.equal(bn(x), observed)
    assert torch.equal(x, source) and torch.equal(bn(x), ordinary)
    assert not bn._forward_hooks
    assert all(torch.equal(model.state_dict()[name], old) for name, old in state.items())


def test_refuse_training_gradients_and_hook_collisions_and_cleanup_on_error():
    model, bn, x = fixture()
    model.train()
    with pytest.raises(ValueError, match="frozen"), sppf_frame_correction(model):
        pytest.fail("Must reject training before the first normalization")
    model.eval()
    with torch.enable_grad(), pytest.raises(ValueError, match="gradients"), sppf_frame_correction(model):
        bn(x)
    assert not bn._forward_hooks
    with torch.no_grad():
        original = bn(x)
        with pytest.raises(RuntimeError, match="interrupted"), sppf_frame_correction(model):
            with pytest.raises(ValueError, match="hook"), sppf_frame_correction(model):
                pytest.fail("Nested correction would apply statistics twice")
            assert not torch.equal(bn(x), original)
            raise RuntimeError("interrupted")
        assert torch.equal(bn(x), original)
    assert not bn._forward_hooks and not model.training and not bn.training


@pytest.mark.parametrize("shape", [(2, 2, 36, 36), (1, 2, 35, 36), (1, 2, 36, 37)])
def test_other_batch_or_stride_cannot_reuse_fixed_padding(shape):
    model, bn, _ = fixture()
    with torch.no_grad(), pytest.raises(ValueError, match="1152"), sppf_frame_correction(model):
        bn(torch.zeros(shape))
    assert not bn._forward_hooks


def test_reject_non_fp32_and_incompatible_normalization():
    model, bn, x = fixture()
    bn.double()
    with torch.no_grad(), pytest.raises(ValueError, match="FP32"), sppf_frame_correction(model):
        bn(x.double())
    for layer in (nn.Identity(), nn.BatchNorm2d(2, affine=False),
                  nn.BatchNorm2d(2, track_running_stats=False)):
        model.model[9].cv2.bn = layer.eval()
        with pytest.raises(ValueError), sppf_frame_correction(model):
            pytest.fail("Missing frozen statistics or affine parameters")


def test_only_native_lightness_reaches_clahe_and_chroma_is_preserved(monkeypatch):
    # The independent BGR conversion also catches accidental red/blue swaps.
    colors = np.array([[10, 45, 220], [180, 100, 20], [70, 120, 85]], np.uint8)
    rgb = np.tile(colors, (9, 5, 1))[:, ::-1]
    source = rgb.copy()
    lab = cv2.cvtColor(source[:, :, ::-1].copy(), cv2.COLOR_BGR2LAB)
    calls = []

    class Substitute:
        def apply(self, plane):
            np.testing.assert_array_equal(plane, lab[:, :, 0])
            calls.append(plane.shape)
            return np.full_like(plane, 128)

    def factory(clipLimit, tileGridSize):
        assert clipLimit == 2 and tileGridSize == (8, 8)
        return Substitute()

    monkeypatch.setattr(cv2, "createCLAHE", factory)
    actual = enhance_lightness(rgb)
    lab[:, :, 0] = 128
    expected = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[:, :, ::-1]
    assert calls == [(9, 15)]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(rgb, source)
    assert not np.shares_memory(rgb, actual)


def test_real_clahe_uniform_black_tiles_have_known_clipped_histogram():
    # Each 16x16 tile contains 256 zeroes. Clip to 2, redistribute 254
    # samples over bins 0..253. CDF(0)=3/256 maps black to L*=3 in uint8.
    rgb = np.zeros((128, 128, 3), np.uint8)
    output = enhance_lightness(rgb)
    expected = cv2.cvtColor(np.array([[[3, 128, 128]]], np.uint8), cv2.COLOR_LAB2BGR)
    np.testing.assert_array_equal(output, np.broadcast_to(expected[:, :, ::-1], rgb.shape))
    assert output.dtype == np.uint8 and not rgb.any()


@pytest.mark.parametrize("bad", [
    None, np.zeros((8, 8), np.uint8), np.zeros((8, 8, 4), np.uint8),
    np.zeros((0, 8, 3), np.uint8), np.zeros((8, 8, 3), np.float32),
])
def test_invalid_input_fails_before_conversion(bad):
    with pytest.raises(ValueError, match="RGB"):
        enhance_lightness(bad)
