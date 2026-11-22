"""BCE按来源与ROI限制背景监督；启用前景互斥时，已分配正样本位置同时监督其他类别为负。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


from car_smart_assist.config.detection import normalize_classification_loss


def _loss_recipe(value):
    if value is not None and (not isinstance(value, dict) or "mode" not in value):
        raise ValueError("Low-level classification_loss requires an explicit mode or None")
    return normalize_classification_loss(value)


class MaskedClassificationLoss(nn.Module):
    def __init__(self, foreground_exclusive=True, *, classification_loss=None, obstacle_class=None):
        super().__init__()
        self.valid = None
        self.weights = None
        self.foreground_exclusive = foreground_exclusive
        self.classification_loss = _loss_recipe(classification_loss)
        if self.classification_loss["mode"] != "bce" and (type(obstacle_class) is not int or obstacle_class != 8):
            raise ValueError("Obstacle VFL requires obstacle_class=8")
        self.obstacle_class = obstacle_class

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
        loss = F.binary_cross_entropy_with_logits(predictions, targets, reduction="none")
        recipe = getattr(self, "classification_loss", None)
        if recipe is not None and recipe["mode"] != "bce":
            if predictions.shape[-1] != 9 or self.obstacle_class != 8:
                raise ValueError("Obstacle VFL requires nine logits with obstacle index 8")
            # Keep the other eight BCE elements exactly as computed above.
            # q remains the existing TAL soft target, not a pure-IoU reassignment.
            with torch.autocast(device_type=predictions.device.type, enabled=False):
                logits = predictions[..., 8:9]
                if logits.dtype in (torch.float16, torch.bfloat16):
                    logits = logits.float()
                quality = targets[..., 8:9].to(dtype=logits.dtype)
                weight = torch.where(quality > 0, quality,
                                     recipe["alpha"] * logits.sigmoid().pow(recipe["gamma"]))
                obstacle_loss = F.binary_cross_entropy_with_logits(logits, quality, reduction="none") * weight
                loss = torch.cat((loss[..., :8], obstacle_loss), dim=-1)
        return loss * allowed * self.weights


class JointDetectionLoss:
    def __init__(self, model, obstacle_class, foreground_exclusive=True, *, classification_loss=None):
        recipe = _loss_recipe(classification_loss)
        if recipe["mode"] != "bce" and (type(obstacle_class) is not int or obstacle_class != 8):
            raise ValueError("Obstacle VFL requires obstacle_class=8")
        from ultralytics.utils.loss import v8DetectionLoss

        self.base = v8DetectionLoss(model)
        self.base.bce = MaskedClassificationLoss(
            foreground_exclusive, classification_loss=recipe, obstacle_class=obstacle_class
        )
        self.obstacle_class = obstacle_class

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
        self.base.bce.valid = valid
        self.base.bce.weights = batch["source_loss_weight"].to(device)[:, None, None]
        try:
            return self.base(predictions, batch)
        finally:
            self.base.bce.valid = self.base.bce.weights = None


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
