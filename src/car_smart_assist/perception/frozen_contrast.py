"""Opt-in single-image probes for a private frozen YOLO11 model.

These transforms have no CLI defaults or production route. The caller owns the
model exclusively, and runs each candidate independently of the other.
"""

from contextlib import contextmanager

import numpy as np
import torch
from torch import nn


def enhance_lightness(rgb: np.ndarray) -> np.ndarray:
    """Apply CLAHE to native L* only, before resizing and adding any padding."""
    import cv2

    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3:
        raise ValueError("Expected a native uint8 RGB image")
    if rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError("Expected a nonempty RGB image")
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _frame_statistics(layer: nn.BatchNorm2d, inputs, output):
    """Mix standard deviations, not variances. Keep the original padded output."""
    x, = inputs
    if layer.training or torch.is_grad_enabled() or x.dtype != torch.float32:
        raise ValueError("Expected evaluation mode with no gradients and FP32 input")
    if x.shape != (1, layer.num_features, 36, 36):
        raise ValueError("Expected one 1152-square input with stride 32")
    # The centers of rows 8..27 fall within native content [252, 900).
    content = x[:, :, 8:28, :]
    variance, mean = torch.var_mean(content, dim=(0, 2, 3), correction=0)
    source_std = (layer.running_var + layer.eps).sqrt()
    mixed_std = torch.lerp(source_std, (variance + layer.eps).sqrt(), 0.1)
    mixed_mean = torch.lerp(layer.running_mean, mean, 0.1)
    scale = layer.weight / mixed_std
    result = output.clone()
    result[:, :, 8:28, :] = (content - mixed_mean[:, None, None]) * scale[:, None, None] + layer.bias[:, None, None]
    return result


@contextmanager
def sppf_frame_correction(model: nn.Module):
    """Install a temporary SPPF output BN override on one unfused evaluation model."""
    block = model.get_submodule("model.9")
    layer = block.get_submodule("cv2.bn")
    if type(block).__name__ != "SPPF" or not isinstance(layer, nn.BatchNorm2d):
        raise ValueError("Expected the original unfused SPPF block")
    if model.training or layer.training or not layer.affine or not layer.track_running_stats:
        raise ValueError("Expected frozen batch normalization with running statistics")
    if layer._forward_hooks:
        raise ValueError("SPPF normalization already has a forward hook")
    with layer.register_forward_hook(_frame_statistics):
        yield
