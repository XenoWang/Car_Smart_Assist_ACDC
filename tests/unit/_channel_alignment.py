"""Temporary, frame-local alignment for a frozen, unfused stride-16 head."""

import math
from contextlib import contextmanager

import torch
from torch import nn


MASKS = {
    "baseline": (),
    "six": (21, 53, 5, 59, 27, 18),
    "motor": (21, 53, 5),
    "rider": (59, 27, 18),
    "control": (22, 54, 6, 60, 28, 19),
    "all": tuple(range(64)),
}


@contextmanager
def aligned(model, arm):
    """Apply one fixed mask to each independent frame. The caller owns the model."""
    if not isinstance(arm, str) or arm not in MASKS:
        raise ValueError("Unknown alignment arm")
    mask = MASKS[arm]
    if not mask:
        yield
        return

    bn = model.get_submodule("model.23.cv3.1.1.1.bn")
    if (not isinstance(bn, nn.BatchNorm2d) or bn.num_features != 64
            or model.training or bn.training or not bn.affine or not bn.track_running_stats):
        raise ValueError("Expected frozen 64-channel affine BN with running statistics")
    state = (bn.running_mean, bn.running_var, bn.weight, bn.bias)
    if (any(t is None or t.shape != (64,) or t.dtype != torch.float32 for t in state)
            or not math.isfinite(bn.eps) or bn.eps <= 0
            or not torch.isfinite(torch.stack(state)).all() or (bn.running_var < 0).any()):
        raise ValueError("Invalid FP32 normalization state")
    if bn._forward_hooks:
        raise ValueError("Install the alignment hook before any observers")

    def correct(layer, inputs, output):
        x, = inputs
        if model.training or layer.training or torch.is_grad_enabled():
            raise ValueError("Expected evaluation mode with no gradients")
        if any(t.dtype != torch.float32 or t.shape != (1, 64, 72, 72) for t in (x, output)):
            raise ValueError("Expected one FP32 stride-16 map of shape 1x64x72x72")

        # Row centers 264..888 are inside [252, 900). Use the pre-BN values
        # both to estimate population statistics and to reapply the affine map.
        # Keep the same reduction geometry for every arm. Only the write mask
        # varies, so a change in CUDA reduction order cannot mimic a treatment.
        content = x[:, :, 16:56, :]
        variance, mean = torch.var_mean(content, dim=(0, 2, 3), correction=0)
        source_std = (layer.running_var + layer.eps).sqrt()
        mixed_std = torch.lerp(source_std, (variance + layer.eps).sqrt(), 0.1)
        mixed_mean = torch.lerp(layer.running_mean, mean, 0.1)
        scale = layer.weight / mixed_std
        corrected = (content - mixed_mean[:, None, None]) * scale[:, None, None] + layer.bias[:, None, None]
        result = output.clone()
        result[:, mask, 16:56, :] = corrected[:, mask]
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite alignment output")
        return result

    # Later hooks can observe the replaced output. Remove only our own hook.
    with bn.register_forward_hook(correct):
        yield
