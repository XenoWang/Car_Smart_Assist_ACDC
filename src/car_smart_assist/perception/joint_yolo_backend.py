"""Ultralytics 数据集和 trainer 的接入，用于部分标注的联合检测。"""

from __future__ import annotations

from copy import deepcopy
from inspect import signature
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from car_smart_assist.data.joint_paths import resolve_joint_manifest
from car_smart_assist.perception.detection_yolo import configure_yolo_environment
from car_smart_assist.perception.joint_yolo import (
    JointDetectionLoss,
    preserve_classification_outputs,
)
from car_smart_assist.perception.yolo_training import detection_trainer_for_resume
from car_smart_assist.config.detection import YOLO_AP_MODE, validate_joint_dataset_options
from car_smart_assist.perception.yolo_postprocess import postprocess_detection

# 导入 Ultralytics 时会初始化 settings，这份初始化要留在项目里。
if not os.environ.get("YOLO_CONFIG_DIR"):
    configure_yolo_environment(Path(__file__).resolve().parents[3])
from ultralytics.data.base import BaseDataset  # noqa: E402
from ultralytics.data.dataset import YOLODataset  # noqa: E402
from ultralytics.models.yolo.detect.val import DetectionValidator  # noqa: E402
from ultralytics.utils.metrics import DetMetrics  # noqa: E402


def load_joint_index(data):
    path = Path(data["joint_manifest"])
    manifest = resolve_joint_manifest(
        json.loads(path.read_text(encoding="utf-8")), data.get("joint_lost_and_found_root")
    )
    index = {str((path.parent / row["image"]).resolve()): row for row in manifest["images"]}
    return manifest, index


def native_roi(row, manifest):
    with Image.open(row["roi_mask"]) as image:
        mask = np.isin(np.asarray(image), manifest["valid_roi_ids"])
    height, width = mask.shape
    # 稀疏语义标注可能在正样本框内部留下空洞。
    for _, xc, yc, w, h in row["boxes"]:
        x1, x2 = int((xc - w / 2) * width), int(np.ceil((xc + w / 2) * width))
        y1, y2 = int((yc - h / 2) * height), int(np.ceil((yc + h / 2) * height))
        mask[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)] = True
    return mask


class JointDataset(YOLODataset):
    def __init__(self, *args, night_grid_alignment=False, **kwargs):
        options = signature(BaseDataset.__init__).bind_partial(
            self, *args, **{key: value for key, value in kwargs.items() if key not in ("data", "task")}
        ).arguments
        hyp = options.get("hyp")
        if hyp is not None:
            validate_joint_dataset_options(vars(hyp))
        validate_joint_dataset_options(options)
        self.manifest, self.index = load_joint_index(kwargs["data"])
        if type(night_grid_alignment) is not bool:
            raise ValueError("night_grid_alignment must be boolean")
        self.night_grid_alignment = night_grid_alignment
        if night_grid_alignment:
            names = [item["name"] for item in self.manifest["classes"]]
            if len(names) != 9 or names[0] != "car" or names[5] != "person" or names[8] != "road_obstacle":
                raise ValueError("Night grid alignment requires the joint car/person class order")
        super().__init__(*args, **kwargs)

    def __getitem__(self, item):
        labels = self.get_image_and_label(item)
        row = self.index[str(Path(labels["im_file"]).resolve())]
        roi = None
        if row["roi_mask"]:
            raw = native_roi(row, self.manifest).astype(np.uint8)
            # BaseDataset.load_image已按长边/ceil缩放，保留这一实际中间尺寸。
            resized_height, resized_width = labels["img"].shape[:2]
            resized = cv2.resize(
                raw, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST
            )
            # 8.3.162的验证LetterBox禁止scaleup；rect_shape包含stride/pad扩边。
            # 训练仅允许颜色/模糊增强，LetterBox使用scaleup=True，空间变换为恒等。
            target_height, target_width = labels.get("rect_shape", (self.imgsz, self.imgsz))
            ratio = min(target_height / resized_height, target_width / resized_width)
            if not self.augment:
                ratio = min(ratio, 1.0)
            unpad_width, unpad_height = (
                round(resized_width * ratio), round(resized_height * ratio)
            )
            if (unpad_width, unpad_height) != (resized_width, resized_height):
                resized = cv2.resize(
                    resized, (unpad_width, unpad_height), interpolation=cv2.INTER_NEAREST
                )
            top, left = (
                round((target_height - unpad_height) / 2 - 0.1),
                round((target_width - unpad_width) / 2 - 0.1),
            )
            roi = np.zeros((target_height, target_width), dtype=np.uint8)
            roi[top : top + unpad_height, left : left + unpad_width] = resized
        content_hw = labels["img"].shape[:2] if self.night_grid_alignment and self.augment else None
        sample = self.transforms(labels)
        if content_hw is not None:
            from car_smart_assist.perception.night_grid import align_night_sample

            align_night_sample(sample, row, content_hw)
        height, width = sample["img"].shape[-2:]
        if roi is None:
            roi = np.ones((height, width), dtype=np.uint8)
        elif roi.shape != (height, width):
            raise ValueError("Joint ROI/image transforms differ; spatial augmentation is unsupported")
        coverage = torch.zeros(len(self.manifest["classes"]), dtype=torch.bool)
        coverage[row["supervised_classes"]] = True
        sample.update(
            class_supervision=coverage,
            obstacle_roi=torch.from_numpy(roi),
            source_loss_weight=torch.tensor(
                self.manifest["classification_loss_weights"][row["dataset"]]
            ),
        )
        return sample

    @staticmethod
    def collate_fn(batch):
        extra = [
            (row.pop("class_supervision"), row.pop("obstacle_roi"), row.pop("source_loss_weight"))
            for row in batch
        ]
        result = YOLODataset.collate_fn(batch)
        result.update(
            class_supervision=torch.stack([row[0] for row in extra]),
            obstacle_roi=torch.stack([row[1] for row in extra]),
            source_loss_weight=torch.stack([row[2] for row in extra]),
        )
        return result


class NightMixDataset(JointDataset):
    """Train-only tail of verified samples. Never infer replay membership from a filename."""

    def __init__(self, *args, night_mix, **kwargs):
        if not kwargs.get("augment") or kwargs.get("rect") or kwargs.get("night_grid_alignment"):
            raise ValueError("Night mix is restricted to fixed-shape training without grid shifts")
        from car_smart_assist.data.night_mix import _sha

        if _sha(Path(kwargs["data"]["joint_manifest"])) != night_mix.manifest_sha256:
            raise ValueError("Training dataset no longer matches the night plan")
        self.night_mix = night_mix
        super().__init__(*args, **kwargs)

    def get_labels(self):
        # The vendor reads and caches the original split first. Extras never enter its label cache.
        labels = super().get_labels()
        originals = {str(Path(p).resolve()): i for i, p in enumerate(self.im_files)}
        expected = {p for p, row in self.index.items() if row["split"] == "train"}
        if (len(labels) != self.night_mix.base_size or len(originals) != len(labels)
                or set(originals) != expected):
            raise ValueError("Night mix requires the complete, unmodified training split")
        for frame in self.night_mix.frames:
            path = str(frame.path)
            if frame.boxes is None:
                if self.night_mix.arm != "replay" or path not in originals:
                    raise ValueError("Invalid replay slot")
                i = originals[path]
                label = deepcopy(labels[i])
                label_path = self.label_files[i]
            else:
                if self.night_mix.arm != "external" or path in originals:
                    raise ValueError("Invalid external slot")
                array = np.asarray(frame.boxes, dtype=np.float32).reshape(-1, 5)
                label = dict(im_file=path, shape=(720, 1280), cls=array[:, :1].copy(),
                             bboxes=array[:, 1:].copy(), segments=[], keypoints=None,
                             normalized=True, bbox_format="xywh")
                label_path = str(self.night_mix.index_path)
            self.im_files.append(path)
            self.label_files.append(label_path)
            labels.append(label)
        return labels

    def load_image(self, i, rect_mode=True):
        if i >= self.night_mix.base_size:
            from car_smart_assist.data.night_mix import _sha

            frame = self.night_mix.frames[i - self.night_mix.base_size]
            if self.npy_files[i].exists() or _sha(frame.path) != frame.sha256:
                raise ValueError("Unverified night image or adjacent image cache")
        return super().load_image(i, rect_mode)

    def __getitem__(self, item):
        if item < 0:
            item += len(self)
        if not 0 <= item < len(self):
            raise IndexError(item)
        extra = item >= self.night_mix.base_size
        if extra:
            labels = self.get_image_and_label(item)
            size = (1080, 1920) if self.night_mix.arm == "replay" else (720, 1280)
            if tuple(labels["ori_shape"]) != size:
                raise ValueError("Unexpected original night image dimensions")
            sample = self.transforms(labels)
            sample.update(
                class_supervision=torch.arange(9) < 8,
                obstacle_roi=torch.ones(sample["img"].shape[-2:], dtype=torch.uint8),
                source_loss_weight=torch.tensor(self.manifest["classification_loss_weights"]["acdc"]),
            )
        else:
            sample = super().__getitem__(item)
        sample["night_mix_extra"] = bool(extra)
        return sample

    @staticmethod
    def collate_fn(batch):
        # The vendor increments batch_idx in place. Keep source samples reusable for paired checks.
        flags, rows = [], []
        for sample in batch:
            row = dict(sample)
            flag = row.pop("night_mix_extra", None)
            if type(flag) is not bool:
                raise ValueError("Night mix slot marker missing or invalid")
            if flag and (not torch.equal(row["class_supervision"], torch.arange(9) < 8)
                         or not torch.isin(row["cls"], torch.arange(8)).all()):
                raise ValueError("Night extras can contain only supervised traffic labels")
            row["batch_idx"] = row["batch_idx"].clone()
            rows.append(row)
            flags.append(flag)
        result = JointDataset.collate_fn(rows)
        result["night_mix_extra"] = torch.tensor(flags, dtype=torch.bool)
        return result


def source_results(box, known_count):
    result = {}
    for source, predicate in (
        ("acdc", lambda x: x < known_count),
        ("lost_and_found", lambda x: x == known_count),
    ):
        rows = [index for index, cls in enumerate(box.ap_class_index) if predicate(int(cls))]
        aps = box.all_ap[rows] if rows else np.zeros((1, 10))
        result[source] = {"mAP50": float(aps[:, 0].mean()), "mAP50_95": float(aps.mean())}
    return result


class JointMetrics(DetMetrics):
    @property
    def results_dict(self):
        result = super().results_dict
        sources = source_results(self.box, self.known_count)
        result["fitness"] = sum(
            self.source_weights[source] * (0.1 * score["mAP50"] + 0.9 * score["mAP50_95"])
            for source, score in sources.items()
        )
        for source, scores in sources.items():
            result.update({f"{source}/{key}": value for key, value in scores.items()})
        return result


class DeploymentValidator(DetectionValidator):
    postprocess_mode = YOLO_AP_MODE
    locked_confidence = None
    class_thresholds = None

    def postprocess(self, predictions):
        outputs = postprocess_detection(
            predictions,
            nc=len(self.names),
            names=self.names,
            mode=self.postprocess_mode,
            confidence=(
                self.locked_confidence if self.locked_confidence is not None else self.args.conf
            ),
            class_thresholds=self.class_thresholds,
            iou=self.args.iou,
            agnostic=self.args.single_cls or self.args.agnostic_nms,
            max_det=self.args.max_det,
            end2end=self.end2end,
            task=self.args.task,
        )
        return [
            {"bboxes": value[:, :4], "conf": value[:, 4], "cls": value[:, 5], "extra": value[:, 6:]}
            for value in outputs
        ]

    def get_stats(self):
        # Base get_stats会清空原始统计，必须在此之前保留ROI/source过滤后的精确计数。
        stats = self.metrics.stats
        targets = np.concatenate(stats["target_cls"]) if stats["target_cls"] else np.zeros(0)
        labels = np.concatenate(stats["pred_cls"]) if stats["pred_cls"] else np.zeros(0)
        correct = (
            np.concatenate(stats["tp"], axis=0)[:, 0]
            if stats["tp"] else np.zeros(0, dtype=bool)
        )
        per_class = {}
        for label, name in self.names.items():
            tp = int(np.count_nonzero(correct & (labels == label)))
            predicted = int(np.count_nonzero(labels == label))
            support = int(np.count_nonzero(targets == label))
            fp, fn = predicted - tp, support - tp
            precision = tp / predicted if predicted else 0.0
            recall = tp / support if support else 0.0
            per_class[name] = {
                "class_id": int(label),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "support": support,
                "precision": precision,
                "recall": recall,
                "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                "has_ground_truth": bool(support),
            }
        supported = [row for row in per_class.values() if row["has_ground_truth"]]
        self.metrics.operating_iou50 = {
            "mode": self.postprocess_mode,
            "per_class": per_class,
            "macro_scope": "classes_with_ground_truth_only",
            "missing_ground_truth": "Listed with exact counts and zero recall; excluded from macro",
            "macro": {
                key: float(np.mean([row[key] for row in supported])) if supported else 0.0
                for key in ("precision", "recall", "f1")
            },
        }
        return super().get_stats()


class JointValidator(DeploymentValidator):
    def init_metrics(self, model):
        self.manifest, self.index = load_joint_index(self.data)
        self.metrics = JointMetrics()
        self.metrics.known_count = self.manifest["known_class_count"]
        self.metrics.source_weights = self.manifest["source_weights"]
        super().init_metrics(model)

    def build_dataset(self, img_path, mode="val", batch=None):
        return JointDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch or self.args.batch,
            augment=False,
            hyp=self.args,
            rect=True,
            stride=self.stride,
            pad=0.5,
            data=self.data,
            task="detect",
        )

    def _prepare_batch(self, si, batch):
        result = super()._prepare_batch(si, batch)
        result["joint_row"] = self.index[str(Path(batch["im_file"][si]).resolve())]
        return result

    def _prepare_pred(self, prediction, batch):
        result = super()._prepare_pred(prediction, batch)
        row = batch["joint_row"]
        supported = torch.tensor(row["supervised_classes"], device=result["cls"].device)
        keep = torch.isin(result["cls"].long(), supported)
        if row["roi_mask"] and len(result["cls"]):
            roi = native_roi(row, self.manifest)
            boxes = result["bboxes"].detach().cpu().numpy()
            centers = ((boxes[:, :2] + boxes[:, 2:]) / 2).astype(int)
            inside = (
                (centers[:, 0] >= 0)
                & (centers[:, 0] < roi.shape[1])
                & (centers[:, 1] >= 0)
                & (centers[:, 1] < roi.shape[0])
            )
            valid = np.zeros(len(boxes), dtype=bool)
            valid[inside] = roi[centers[inside, 1], centers[inside, 0]]
            keep &= torch.as_tensor(valid, device=keep.device)
        return {key: value[keep] for key, value in result.items()}


def joint_trainer(resume_state, foreground_exclusive=True, *, selection_contract, validated_data=None,
                  night_mix=None):
    expected_mix = ((selection_contract or {}).get("joint_selection") or {}).get("night_mix_v2")
    if expected_mix != (None if night_mix is None else night_mix.identity):
        raise ValueError("Night mix contract and training inputs disagree")
    base = detection_trainer_for_resume(resume_state, selection_contract, validated_data=validated_data)

    class Trainer(base):
        def build_dataset(self, img_path, mode="train", batch=None):
            # 选模参数会覆盖single_cls；先检查恢复后的原始有效参数。
            validate_joint_dataset_options(vars(self.args))
            if mode == "train":
                # ROI 必须和图像做同样的几何变换。
                # 这一版只允许颜色和模糊增强，不做空间混合。
                for name in (
                    "mosaic",
                    "mixup",
                    "copy_paste",
                    "cutmix",
                    "degrees",
                    "translate",
                    "scale",
                    "shear",
                    "perspective",
                    "fliplr",
                    "flipud",
                    "multi_scale",
                ):
                    if getattr(self.args, name, 0):
                        raise ValueError(f"Joint ROI supervision requires {name}=0")
            args = self.validation_args() if mode == "val" else self.args
            mix = night_mix if mode == "train" else None
            dataset_cls = NightMixDataset if mix is not None else JointDataset
            return dataset_cls(
                **({"night_mix": mix} if mix is not None else {}),
                img_path=img_path,
                imgsz=args.imgsz,
                batch_size=batch or args.batch,
                augment=mode == "train",
                night_grid_alignment=(
                    mode == "train"
                    and (selection_contract.get("joint_selection") or {}).get("night_grid_alignment") == "v1"
                ),
                hyp=args,
                rect=mode != "train",
                stride=32,
                pad=0.0 if mode == "train" else 0.5,
                data=self.data,
                task="detect",
            )

        def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
            pairing = getattr(night_mix, "pairing", None)
            if mode != "train" or pairing is None:
                return super().get_dataloader(dataset_path, batch_size, rank, mode)
            from ultralytics.data.build import InfiniteDataLoader, PIN_MEMORY, RANK, seed_worker

            from car_smart_assist.data.night_batching import PairedNightSampler

            # Match the pinned 8.3.162 single-process loader. Sharded permutations cannot
            # preserve the global one-to-one matching or the composition of each batch.
            if rank != -1 or RANK != -1:
                raise ValueError("Paired night batching requires single-process training")
            if batch_size != pairing.batch_size:
                raise ValueError("Night pairing batch size changed")
            dataset = self.build_dataset(dataset_path, mode, batch_size)
            if batch_size > len(dataset):
                raise ValueError("Night pairing batch size exceeds the dataset")
            workers = min((os.cpu_count() or 1) // max(torch.cuda.device_count(), 1), self.args.workers)
            generator = torch.Generator().manual_seed(6148914691236517205 + RANK)
            sampler = PairedNightSampler(dataset, pairing, generator)
            return InfiniteDataLoader(
                dataset=dataset, batch_size=batch_size, sampler=sampler,
                num_workers=workers, pin_memory=PIN_MEMORY, collate_fn=dataset.collate_fn,
                worker_init_fn=seed_worker, generator=generator, drop_last=False,
            )

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg, weights, verbose)
            manifest, _ = load_joint_index(self.data)
            known_classes = manifest["known_class_count"]
            preserve_classification_outputs(
                weights, model, known_classes,
                [item["name"] for item in manifest["classes"][:known_classes]],
            )
            model.joint_detection = True
            model.joint_obstacle_class = manifest["known_class_count"]
            model.joint_foreground_exclusive = foreground_exclusive
            return model

        def set_model_attributes(self):
            super().set_model_attributes()
            self.model.criterion = JointDetectionLoss(
                self.model, self.model.joint_obstacle_class, self.model.joint_foreground_exclusive,
                require_mix=night_mix is not None,
                obstacle_normalization=(expected_mix or {}).get("obstacle_normalization"),
            )

        def get_validator(self):
            self.loss_names = "box_loss", "cls_loss", "dfl_loss"
            return JointValidator(
                self.test_loader,
                save_dir=self.save_dir,
                args=self.validation_args(),
                _callbacks=self.callbacks,
            )

    return Trainer
