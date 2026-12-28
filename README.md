# Car Smart Assist

> 面向恶劣天气与复杂路况的单目视觉驾驶辅助系统

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](#环境要求)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%20%7C%20CUDA%2012.9-EE4C2C?logo=pytorch&logoColor=white)](#环境要求)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue)](LICENSE)
[![Star this repo](https://img.shields.io/badge/Star%20this%20repo-yellow?logo=github&logoColor=white)](https://github.com/XenoWang/Car_Smart_Assist_ACDC)

Car Smart Assist 从单帧道路图像出发，先判断画面是否足以支撑感知，再识别雾、雨、雪、夜间等环境属性，检测交通目标与道路杂物，最后输出风险等级、司机提示和接管请求。

> If you like this project, please support me with a star ⭐

---

[快速开始](#快速开始) · [评测结果](#评测结果) · [训练与评估](docs/training_and_evaluation.md) · [接口文档](#文档)

## 项目简介

车载单目相机在雨雾、夜间、强遮挡等条件下，画面质量会先于目标识别失效。如果直接运行检测器，系统容易在“什么都看不清”时给出并不可信的结果。本项目围绕这一问题构建了一条可解释、可降级的两阶段链路：

1. **感知（Stage 1）**：能见度门控 → 多属性天气识别 → 目标检测；
2. **决策与提示（Stage 2）**：风险分级 → 接管判断 → 模板化司机提示。

系统对每一帧显式记录可用性、触发原因、证据链和被跳过的阶段。当输入无法可靠判断时，优先请求接管，而不是静默输出猜测。

> 本项目是研究与工程原型，不是量产 ADAS，不能替代驾驶员判断或车辆控制。

## 核心能力

| 模块 | 说明 |
| --- | --- |
| **能见度门控** | 轻量自编码器 + 图像信息量评分，输出 `VISIBLE / DEGRADED / BLIND` 三档；`BLIND` 直接阻断感知并请求接管 |
| **多属性天气识别** | 雾、雨、雪、夜间四个独立属性；MobileNetV3 多层特征 + 属性注意力 + ASL 损失；逐属性校准阈值，支持属性共存 |
| **目标检测** | YOLO11n 检测 car、truck、bus、motorcycle、bicycle、person、rider、train 八类交通目标，并输出道路杂物候选 |
| **风险与接管** | 规则引擎综合目标、天气风险倍率、置信度与可用的距离 / 方向信息；证据缺失时保守请求接管 |
| **可解释输出** | JSON 中包含风险证据、天气概率、检测可用性、跳过阶段与分阶段耗时；提示文案带越权措辞检查 |
| **工程能力** | 固定随机种子、CPU/CUDA 自动选择、批量推理、训练检查点恢复、坏帧逐帧隔离、自动化单元与集成测试 |

## 系统架构

```mermaid
flowchart LR
    A[单帧图像] --> B[能见度门控<br/>AE 重建 + 信息量评分]
    B -->|BLIND| H[接管提示<br/>跳过感知]
    B -->|VISIBLE / DEGRADED| C[多属性天气识别<br/>fog / rain / snow / night]
    B -->|VISIBLE / DEGRADED| D[YOLO 目标检测<br/>交通目标 + 道路杂物]
    C --> E[风险与接管规则]
    D --> E
    B -->|能见度与置信度| E
    C --> G[独立天气提醒]
    E --> F[PipelineResult<br/>JSON / 司机提示]
    H --> F
    G --> F
```

- **门控优先**：能见度不足时不浪费算力运行天气与检测，直接进入失效安全路径。
- **分支独立可降级**：天气、检测任一分支不可用时，结果中会标记 `skipped` 并保留其他分支输出。
- **输入隔离**：损坏或无法解码的帧逐帧记录原因并请求接管，不影响同批其他图片。
- **规则可追溯**：风险等级、接管决定和提示文本都附带可独立验证的证据。

## 评测结果

| 问题 | 已测结果与范围 |
|---|---|
| 天气属性 | A85 在 2,158 张开发测试图上的四属性 macro F1 为 92.55%。雨属性分数在两个来源上差异明显。 |
| 交通与道路杂物 | 1,394 图开发测试中，默认联合模型的 ACDC mAP@50 为 26.91%，Lost & Found 标注 ROI 的 mAP@50 为 71.48%。 |
| 能见度 | 重训 AE 的合成最大退化下，强模糊阻断召回为 86.5%，清晰对照 200 张中无 BLIND。真实道路三档可用性仍缺真值。 |
| 完整管线速度 | 五地点 1,203 图、RTX 5070、FP32、单帧。当前画布在实验锁定阈值下预解码 28.04 FPS，含读取 13.58 FPS，P95 分别为 39.46 和 77.79 ms。 |

模型、分母、候选权重、旧小样本测速与五地点复验的口径见[模型报告](model_report.md)。项目在开发中多次查看测试划分，以上均为离线结果。

## 快速开始

### 环境要求

- Python 3.12
- PyTorch 2.8（仓库默认 CUDA 12.9 构建；CPU 环境可安装对应 CPU 版）
- 主要在 Windows 11 + PowerShell 下验证；Linux / macOS 需将命令中的 `.venv\Scripts\python.exe` 替换为 `.venv/bin/python`

### 安装

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements/requirements-torch.txt
.venv\Scripts\python.exe -m pip install -r requirements/requirements.txt
.venv\Scripts\python.exe -m pip install -r requirements/requirements-detection.txt
.venv\Scripts\python.exe -m pip install -e . --no-deps
```

确认 PyTorch 与 CUDA 可用：

```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 数据与权重

仓库不包含数据集与训练权重（见 `.gitignore`）。数据获取与目录结构见 [数据说明](docs/dataset.md)；权重由训练脚本生成，或放置到以下默认路径：

| 模型 | 默认权重路径 | 配置 |
| --- | --- | --- |
| 能见度自编码器 | `artifacts/checkpoints/visibility/best.pt` | `configs/model/visibility.yaml` |
| 天气注意力模型 | `artifacts/checkpoints/weather_attention_ablation/reduced_tuning/best.pt` | `configs/model/weather_default.yaml` |
| YOLO 检测器 | `artifacts/runs/detection/yolo11n_acdc_laf_v2/weights/best.pt` | `configs/model/yolo_detection.yaml` |

YOLO 推理还需要与权重匹配的校准文件，默认位于 `artifacts/reports/detection/yolo11n_acdc_laf_v2/best_class_threshold_v1/calibration.json`。校准缺失或不匹配时，检测分支会被标记为不可用，系统按保守策略请求接管。

### 运行推理

按上文安装项目后，也可在项目根目录使用 `car-smart-assist --help` 查看推理参数。控制台入口与下方脚本使用同一套推理逻辑。配置、权重和校准文件仍需按项目目录准备。

```powershell
# 单张图片，输出结构化 JSON
.venv\Scripts\python.exe scripts\run_pipeline.py --image "图片路径.png" --json

# 多张图片
.venv\Scripts\python.exe scripts\run_pipeline.py --image "a.png" --image "b.png" --json
```

主要输出字段：

| 字段 | 含义 |
| --- | --- |
| `visibility` | 能见度档位、信息量、重建 z 分数、是否允许感知 |
| `weather` | 四属性判定、各属性概率、提醒文本 |
| `weather_warning` | 独立的天气提醒，不直接触发接管 |
| `perception` | 检测目标、检测分支可用性、天气属性 |
| `advisory` | 风险等级、是否请求接管、提示文本、证据链 |
| `skipped` | 本次运行中被跳过或不可用的阶段及原因 |
| `timings_ms` | 各阶段耗时（诊断用途） |
| `blocked` | 是否因能见度 `BLIND` 阻断感知 |

图像入口支持 RGB/BGR、灰度、归一化浮点、显式范围的已处理高位深图像，以及声明颜色信息的常见 YUV 格式。所有入口统一转换到模型训练所用的 RGB 表示；`float` 裸数组约定 0–1，其他量纲通过 `ImageFrame` 明确声明。接入示例和原始缓冲要求见[摄像头输入](docs/camera_inputs.md)。

### 运行测试

```powershell
.venv\Scripts\python.exe -m pytest tests -q

# 跳过需要 GPU 的用例
.venv\Scripts\python.exe -m pytest tests -q -m "not gpu"
```

## 训练与评估

数据清洗、三模型训练、串行运行、评估和端到端测速的命令集中在[训练与评估](docs/training_and_evaluation.md)。暂停任务时，使用启动时的配置或运行目录发送 `--stop` 并等待检查点保存和进程退出。[训练控制](docs/training_stop.md)

## 项目结构

```text
.
├── configs/                 # 数据、模型与训练配置
│   ├── data/                # 数据集与清洗配置
│   └── model/               # 能见度、天气、YOLO、策略配置
├── docs/                    # 架构、数据、标签与接管策略文档
├── scripts/                 # 数据准备、训练、评估、推理入口
├── src/car_smart_assist/
│   ├── perception/          # 能见度门控、天气模型、YOLO 检测
│   ├── advisory/            # 风险规则、接管判断、提示模板
│   ├── inference/           # 端到端推理管线
│   ├── data/                # 数据集与预处理
│   ├── engine/              # 训练、评估、检查点
│   ├── evaluation/          # 指标与报告
│   ├── config/              # 配置加载与校验
│   └── utils/               # 日志、随机种子、可视化
├── tests/                   # 单元测试与集成测试
├── artifacts/               # 权重、报告、缓存（不入库）
└── data/                    # 原始与处理数据（不入库）
```

## 当前边界与路线图

### 已知边界

- **距离和运动方向需要外部证据。** 原生检测器输出类别、框和置信度。单帧和批量推理均可接入[同步几何来源](docs/geometry_labels.md)，按帧与目标核对距离、不确定度和运动方向。未接入或证据不足时仍保守处理。
- **提示生成以规则和模板为主**：本地 VLM 后端的配置与接口已预留，但尚未接入推理链路；模板路径作为长期兜底保留。
- **闭集检测**：只覆盖训练中定义的类别与已标注道路杂物，不能保证识别任意未知障碍。
- **天气识别仍有短板**：总体分数较高，但轻雨、夜间降雨等子场景召回偏低，实际部署应按场景重新评估。
- **无物理量输出**：当前不输出雨量、积水深度或米制能见距离。
- **非实车验证**：所有分数来自项目内部开发集，未经过真实道路闭环或车辆控制验证。

### 路线图

- [ ] 单目目标距离与方向估计（KITTI 标签与几何约束）
- [ ] 学习式接管分类头
- [ ] 语言模型驱动的自然语言驾驶提示（保留模板兜底）
- [ ] 语义分割与多任务感知
- [ ] 真实道路数据闭环与车规级性能验证

## 文档

- [模型训练与评估报告](model_report.md)
- [架构说明](docs/architecture.md)
- [数据说明](docs/dataset.md)
- [标签与接口规范](docs/label_spec.md)
- [风险与接管策略](docs/handover_policy.md)
- [检测基线诊断](docs/yolo_baseline_profile.md)和[输入输出优化](docs/yolo_io_optimization.md)
- [训练与评估](docs/training_and_evaluation.md)和[训练控制](docs/training_stop.md)

## 许可证与致谢

本项目原创代码和文档采用 [MITNC-1.0（MIT + NO CLAUDE）](LICENSE)。第三方代码、数据集与预训练权重仍遵循各自的许可条款。

本项目使用并感谢以下开源工作与数据集：

- [ACDC](https://acdc.vision.ee.ethz.ch/)、[Lost & Found](https://wwwlehre.dhbw-stuttgart.de/~sgehrig/lostAndFoundDataset/index.html)、[KITTI](https://www.cvlibs.net/datasets/kitti/)、[Cityscapes](https://www.cityscapes-dataset.com/)
- [PyTorch](https://pytorch.org/)、[Ultralytics](https://github.com/ultralytics/ultralytics)、[timm](https://github.com/huggingface/pytorch-image-models)
