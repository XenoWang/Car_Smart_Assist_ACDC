"""分开报告低阈值AP、proposal校准和正式预算下的锁定操作点。"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from car_smart_assist.config.detection import (  # noqa: E402
    YOLO_AGNOSTIC_NMS,
    YOLO_AP_MODE,
    YOLO_LOCKED_MODE,
    YOLO_PROPOSAL_MODE,
    YOLO_SWEEP_CONFIDENCE,
    load_yolo_config,
    tiny_obstacle_settings,
    validate_classification_checkpoint,
    resolve_yolo_device,
)
from car_smart_assist.data.joint_paths import detection_data_scope  # noqa: E402
from car_smart_assist.perception.detection_yolo import load_yolo_model  # noqa: E402
from car_smart_assist.perception.yolo_postprocess import (  # noqa: E402
    calibration_identity,
    calibration_path,
    load_calibration,
    ordered_class_names,
    validate_calibration,
)


def atomic_json(path, payload):
    """同目录临时文件写完后才替换，失败不发布半份校准。"""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=path.name + ".", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def select_thresholds(metrics, names, fallback, per_class):
    curve = metrics.box.f1_curve.mean(axis=0)
    if not np.isfinite(curve).all() or float(curve.max()) <= 0:
        raise ValueError("No valid positive detections to calibrate confidence")
    positive = metrics.box.px > 0
    index = int(np.argmax(np.where(positive, curve, -np.inf)))
    confidence = float(metrics.box.px[index])
    # 缺GT或无正确检出类不能从其他类曲线借阈值。
    thresholds = {name: float(fallback) for name in names}
    sources = {name: "config_fallback_no_supported_positive" for name in names}
    for row, label in enumerate(metrics.box.ap_class_index):
        name = names[int(label)]
        class_curve = metrics.box.f1_curve[row]
        if np.isfinite(class_curve).all() and float(class_curve.max()) > 0:
            best = int(np.argmax(np.where(positive, class_curve, -np.inf)))
            thresholds[name] = float(metrics.box.px[best]) if per_class else confidence
            sources[name] = (
                "calibration_class_f1_proposal"
                if per_class else "calibration_global_f1_proposal"
            )
    return confidence, thresholds, sources


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate prepared YOLO detection splits")
    parser.add_argument("--config", default="configs/model/yolo_detection.yaml")
    parser.add_argument("--joint-data-config", default=None, help="Explicit current joint data roots for read-only relocation")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split", choices=("val", "calibration", "test"), default="val")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None, help="Explicit device override for this evaluation only")
    parser.add_argument("--diagnostics", action="store_true", help="Write independent locked-point size/error diagnostics")
    parser.add_argument("--use-deployment-calibration", action="store_true",
                        help="For val/test, read matching configured calibration without rewriting it")
    parser.add_argument(
        "--imgsz", type=int, default=None, help="Validation-only input size comparison"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        cfg = load_yolo_config(root / args.config)
        tiny = tiny_obstacle_settings(cfg)
        if args.device is not None:
            cfg["device"] = args.device
        if args.use_deployment_calibration and args.split == "calibration":
            raise ValueError("--use-deployment-calibration requires val or test")
        if args.imgsz is not None and (args.split != "val" or args.imgsz <= 0):
            raise ValueError("--imgsz is positive and only available for val comparisons")
        size_comparison = args.imgsz is not None and args.imgsz != cfg["inference"]["imgsz"]
        requested_output = None
        if size_comparison or args.diagnostics or args.use_deployment_calibration:
            if args.output_dir is None:
                if size_comparison:
                    raise ValueError("A non-default --imgsz requires a new independent --output-dir")
                raise ValueError("Baseline diagnostics require a new independent --output-dir")
            requested_output = (root / args.output_dir).resolve()
            if size_comparison:
                formal_reports = calibration_path(root, cfg).parent.resolve()
                if requested_output.is_relative_to(formal_reports) or formal_reports.is_relative_to(requested_output):
                    raise ValueError("A non-default --imgsz requires an output directory separate from formal reports")
            if requested_output.exists():
                raise FileExistsError(f"Baseline output already exists: {requested_output}")
            if args.split == "calibration":
                raise ValueError("Diagnostics must not select calibration thresholds")
        if args.imgsz is not None:
            cfg["inference"]["imgsz"] = args.imgsz
        checkpoint = root / (args.checkpoint or cfg["checkpoint"])
        calibration_file = calibration_path(root, cfg, args.output_dir)
        if args.split in ("val", "calibration") and checkpoint.resolve() != (root / cfg["checkpoint"]).resolve():
            if args.output_dir is None or calibration_file.parent.resolve() == calibration_path(root, cfg).parent.resolve():
                raise ValueError(f"A non-default checkpoint requires an independent --output-dir for {args.split}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Trained weights missing: {checkpoint}")
        if args.split == "test" and not args.use_deployment_calibration and not calibration_file.is_file():
            raise FileNotFoundError(
                f"Current detection calibration missing; recalibrate first: {calibration_file}"
            )
        if requested_output is not None:
            requested_output.mkdir(parents=True, exist_ok=False)
        output = calibration_file.parent
        output.mkdir(parents=True, exist_ok=True)
        selected_data = root / cfg["data"]
        if args.split == "calibration":
            selected_data = selected_data.parent / "calibration.yaml"
        with detection_data_scope(
            root, selected_data,
            joint_data_config=args.joint_data_config or cfg.get("joint_data_config"), directory=output,
        ) as (data, manifest, _counts):
            model = load_yolo_model(root, checkpoint)
            validate_classification_checkpoint(getattr(model, "model", None), cfg)
            names = ordered_class_names(model.names)
            identity = calibration_identity(root, cfg, model.names, checkpoint, manifest)
            confidence = float(cfg["inference"]["confidence"])
            thresholds = {name: confidence for name in names}
            threshold_sources = {name: "config" for name in names}
            selection_scope = "config"
            source_file = None
            if args.split == "test" or args.use_deployment_calibration:
                source_file = calibration_path(root, cfg) if args.use_deployment_calibration else calibration_file
                selection_scope = (
                    "existing matching deployment calibration" if args.use_deployment_calibration
                    else "existing matching calibration"
                )
                calibration = load_calibration(
                    root, cfg, model.names,
                    output_dir=None if args.use_deployment_calibration else args.output_dir,
                    checkpoint=checkpoint, manifest=manifest,
                )
                confidence = float(calibration["confidence_threshold"])
                thresholds = calibration["class_confidence_thresholds"]
                threshold_sources = calibration["class_threshold_sources"]
            # 必须先准备项目本地Ultralytics设置，再导入验证器。
            from car_smart_assist.perception.joint_yolo_backend import (
                DeploymentValidator,
                JointValidator,
            )

            base = JointValidator if manifest.get("joint_supervision") else DeploymentValidator
            if tiny:
                from car_smart_assist.perception.tiny_obstacle import tiny_validator
                base = tiny_validator(base, tiny)
            diagnostics = None
            if args.diagnostics:
                from car_smart_assist.perception.detection_diagnostics import DetectionDiagnostics
                diagnostics = DetectionDiagnostics(names)
            output.mkdir(parents=True, exist_ok=True)

            def validate(mode, locked_confidence=None, class_thresholds=None):
                selected_base = base
                if diagnostics is not None and mode == YOLO_LOCKED_MODE:
                    from car_smart_assist.perception.detection_diagnostics import diagnostic_validator
                    selected_base = diagnostic_validator(base, diagnostics)

                class Validator(selected_base):
                    pass

                Validator.postprocess_mode = mode
                Validator.locked_confidence = locked_confidence
                Validator.class_thresholds = class_thresholds
                return model.val(
                    data=str(data),
                    split="val" if args.split == "calibration" else args.split,
                    validator=Validator,
                    device=resolve_yolo_device(cfg["device"]),
                    imgsz=cfg["inference"]["imgsz"],
                    conf=YOLO_SWEEP_CONFIDENCE,
                    iou=cfg["inference"]["iou"],
                    max_det=cfg["inference"]["max_det"],
                    agnostic_nms=YOLO_AGNOSTIC_NMS,
                    single_cls=False,
                    batch=cfg["train"]["batch"],
                    workers=cfg["train"]["workers"],
                    project=str(output),
                    name=f"{args.split}_{mode}_plots",
                    exist_ok=True,
                    plots=True,
                )

            sweep_mode = YOLO_PROPOSAL_MODE if args.split == "calibration" else YOLO_AP_MODE
            sweep = validate(sweep_mode)
            if args.split == "calibration":
                selection_scope = "F1 proposal curves; not a global optimum under formal budgets"
                confidence, thresholds, threshold_sources = select_thresholds(
                    sweep, names, cfg["inference"]["confidence"],
                    bool(manifest.get("joint_supervision")),
                )
                if tiny:
                    from car_smart_assist.perception.tiny_obstacle import calibration_threshold
                    selection_scope = "obstacle ROI FP budget; other classes use F1 proposal curves"
                    thresholds["road_obstacle"] = calibration_threshold(sweep.tiny_obstacle)
                    threshold_sources["road_obstacle"] = "tiny_obstacle_fp_budget_v1"
            locked = validate(YOLO_LOCKED_MODE, confidence, thresholds)
            if tiny and args.split == "calibration":
                measured = locked.tiny_obstacle
                if measured["false_positives"] > measured["fp_limit"]:
                    raise ValueError("Locked obstacle calibration exceeds the requested FP budget")
            operating = locked.operating_iou50
            per_class = operating["per_class"]
            for name in names:
                per_class[name]["confidence_threshold"] = thresholds[name]
            report = {
                **identity,
                "split": args.split,
                "checkpoint": str(checkpoint),
                "confidence_threshold": confidence,
                "class_confidence_thresholds": thresholds,
                "class_threshold_sources": threshold_sources,
                "threshold_source": (
                    "calibration" if args.split in ("calibration", "test") or args.use_deployment_calibration else "config"
                ),
                "passes": [sweep_mode, YOLO_LOCKED_MODE],
                "sweep": {
                    "mode": sweep_mode,
                    "confidence_floor": YOLO_SWEEP_CONFIDENCE,
                    "quantity_budget": (
                        "unlimited" if args.split == "calibration" else "formal_max_nms_and_max_det"
                    ),
                    "mAP50": float(sweep.box.map50),
                    "mAP50_95": float(sweep.box.map),
                    "per_class_mAP50_95": {
                        names[int(label)]: float(sweep.box.all_ap[row].mean())
                        for row, label in enumerate(sweep.box.ap_class_index)
                    },
                },
                "operating_iou50": operating,
                "operating_precision_iou50": operating["macro"]["precision"],
                "operating_recall_iou50": operating["macro"]["recall"],
                "operating_macro_f1_iou50": operating["macro"]["f1"],
                "per_class_operating_iou50": per_class,
                "image_count": sum(row["split"] == args.split for row in manifest["images"]),
                "threshold_selection_scope": selection_scope,
                "evaluation_scope": (
                    "Per-source annotated classes; Lost & Found annotated ROI only"
                    if manifest.get("joint_supervision") else "Exported annotated classes"
                ),
            }
            if tiny:
                report["tiny_obstacle_metrics"] = {"sweep": sweep.tiny_obstacle, "locked": locked.tiny_obstacle,
                                                   "threshold_source": report["threshold_source"]}
            if args.split != "calibration":
                # 顶层AP仅来自正式预算的ap_sweep，不能把锁定阈值后的AP当常规mAP。
                report.update(
                    mAP50=float(sweep.box.map50), mAP50_95=float(sweep.box.map),
                    mAP_mode=YOLO_AP_MODE,
                )
                report["per_class_mAP50_95"] = report["sweep"]["per_class_mAP50_95"]
            if manifest.get("joint_supervision"):
                from car_smart_assist.perception.joint_yolo_backend import source_results

                report["sweep"]["source_metrics"] = source_results(
                    sweep.box, manifest["known_class_count"]
                )
                if args.split != "calibration":
                    report["source_metrics"] = report["sweep"]["source_metrics"]
            report_file = output / (
                "calibration_report.json" if args.split == "calibration" else args.split + ".json"
            )
            if diagnostics is not None:
                diagnostic_file = output / f"{args.split}_diagnostics.json"
                if len(diagnostics.frames) != report["image_count"]:
                    raise ValueError("Diagnostic frame coverage differs from the evaluated split")
                diagnostic_report = diagnostics.report()
                diagnostic_report.update(identity=identity, split=args.split,
                                         class_confidence_thresholds=thresholds,
                                         threshold_source=report["threshold_source"])
                atomic_json(diagnostic_file, diagnostic_report)
                report["diagnostics_file"] = str(diagnostic_file)
            if source_file is not None:
                report["calibration_source_file"] = str(source_file)
            if args.split == "calibration":
                validate_calibration(report, identity, model.names)
            atomic_json(report_file, report)
            if args.split == "calibration":
                # locked遍历、精确操作点报告和身份校验全部成功后再发布。
                atomic_json(calibration_file, report)
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
    except (ImportError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"YOLO evaluation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
