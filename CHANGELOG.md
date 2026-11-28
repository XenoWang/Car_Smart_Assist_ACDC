# 变更记录

| 时期 | 内容 |
|---|---|
| 2026 年 11 月 | 检测质量与阶段测速基线、输入输出等价优化、逐帧画布与五地点对照。见[本月条目](#2026-年-11-月)。 |
| 2026 年 10 月 | [能见度、天气、联合检测与训练控制](docs/history/october-2026.md) |
| 2026 年 9 月 | [独立天气模型、规则和运行环境](docs/history/september-2026.md) |
| 早期 Alpha | [开发记录与当时的里程碑](docs/history/early-alpha.md) |

## 2026 年 11 月

- 11 月 28 日，完成五地点的画布质量、同校准误报预算和同帧完整管线测速。条件、样本分母与结果见[模型报告](model_report.md)。
- 11 月 27 日，增加逐目标入口归因和逐帧双画布对照，修正检测评估的阈值来源并保护输出目录。[归因入口](scripts/diagnose_yolo_entries.py) · [画布对照](scripts/compare_yolo_frame_canvases.py)
- 11 月 5 日，记录九类检测验证基线与完整管线分阶段耗时，完成两项检测输入输出优化并做逐帧等价比较。[基线口径](docs/yolo_baseline_profile.md) · [优化结果](docs/yolo_io_optimization.md)
