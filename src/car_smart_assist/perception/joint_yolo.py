"""BCE按来源与ROI限制背景监督；启用前景互斥时，已分配正样本位置同时监督其他类别为负。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MaskedClassificationLoss(nn.Module):
    def __init__(self, foreground_exclusive=True):
        super().__init__()
        self.valid = None
        self.blocked = None
        self.weights = None
        self.foreground_exclusive = foreground_exclusive

    def forward(self, predictions, targets):
        if self.valid is None:
            raise ValueError("Joint detection requires explicit supervision coverage")
        # 正样本分配可能落在稀疏像素 ROI 之外，这种情况要保留它的目标。
        positives = targets > 0
        if getattr(self, "foreground_exclusive", False):
            # 在已标注的目标上，这九类互斥：
            # 常规交通类别与已标注的杂类货物。
            # 未标注背景位置仍由来源／ROI限制监督；正样本位置可监督其他类别为负。
            positives = positives.any(dim=-1, keepdim=True)
        allowed = self.valid | positives
        # Extra traffic images have no obstacle annotation, including at foreground locations.
        blocked = getattr(self, "blocked", None)
        if blocked is not None:
            allowed = allowed & ~blocked
        return (
            F.binary_cross_entropy_with_logits(predictions, targets, reduction="none")
            * allowed
            * self.weights
        )


class JointDetectionLoss:
    def __init__(self, model, obstacle_class, foreground_exclusive=True, *, require_mix=False,
                 obstacle_normalization=None):
        from ultralytics.utils.loss import v8DetectionLoss

        if obstacle_normalization is not None:
            from car_smart_assist.perception.obstacle_normalization import MODES

            if not require_mix or obstacle_class != 8 or obstacle_normalization not in MODES:
                raise ValueError("Obstacle normalization requires a supported night mix")
        self.obstacle_normalization = obstacle_normalization
        self.base = v8DetectionLoss(model)
        self.base.bce = MaskedClassificationLoss(foreground_exclusive)
        self.obstacle_class = obstacle_class
        self.require_mix = require_mix

    def __call__(self, predictions, batch):
        features = predictions[1] if isinstance(predictions, tuple) else predictions
        device = features[0].device
        coverage = batch["class_supervision"].to(device=device, dtype=torch.bool)
        roi = batch["obstacle_roi"].to(device=device, dtype=torch.bool)
        sampled = []
        for feature in features:
            height, width = feature.shape[-2:]
            y = ((torch.arange(height, device=device) + 0.5) * roi.shape[-2] / height).long()
            x = ((torch.arange(width, device=device) + 0.5) * roi.shape[-1] / width).long()
            sampled.append(roi[:, y[:, None], x[None, :]].flatten(1))
        anchors = torch.cat(sampled, dim=1)
        valid = coverage[:, None, :].expand(-1, anchors.shape[1], -1).clone()
        valid[..., self.obstacle_class] &= anchors
        extra = batch.get("night_mix_extra")
        if extra is None and getattr(self, "require_mix", False) and torch.is_grad_enabled():
            raise ValueError("Training with a night mix requires per-sample markers")
        blocked = None
        if extra is not None:
            if extra.dtype != torch.bool or extra.shape != (coverage.shape[0],):
                raise ValueError("Invalid night mix marker tensor")
            blocked = torch.zeros_like(coverage)
            blocked[:, self.obstacle_class] = extra.to(device)
            blocked = blocked[:, None, :]
        try:
            self.base.bce.valid = valid
            self.base.bce.blocked = blocked
            self.base.bce.weights = batch["source_loss_weight"].to(device)[:, None, None]
            mode = getattr(self, "obstacle_normalization", None)
            if mode is not None and extra is not None:
                from car_smart_assist.perception.obstacle_normalization import normalized_joint_loss

                return normalized_joint_loss(
                    self.base, predictions, batch, extra.to(device),
                    coverage[:, self.obstacle_class], self.obstacle_class, mode,
                )
            return self.base(predictions, batch)
        finally:
            self.base.bce.valid = self.base.bce.weights = self.base.bce.blocked = None


def preserve_classification_outputs(source, target, known_classes, expected_names):
    """源模型恰含known_classes类且通道兼容时复制其分类输出行；其他初始化来源返回0。"""
    if source is None or source.model[-1].nc != known_classes:
        return 0
    names = getattr(source, "names", None)
    if isinstance(names, dict):
        names = [names.get(index) for index in range(known_classes)]
    if (
        not isinstance(names, (list, tuple))
        or len(expected_names) != known_classes
        or list(names) != list(expected_names)
    ):
        raise ValueError("Source classifier class names/order differ from the joint manifest")
    copied = 0
    with torch.no_grad():
        for old, new in zip(source.model[-1].cv3, target.model[-1].cv3, strict=True):
            old_layer, new_layer = old[-1], new[-1]
            if old_layer.weight.shape[1:] != new_layer.weight.shape[1:]:
                raise ValueError(
                    "Classifier channel shape changed; cannot preserve original classes"
                )
            new_layer.weight[:known_classes].copy_(old_layer.weight)
            new_layer.bias[:known_classes].copy_(old_layer.bias)
            copied += 1
    return copied
