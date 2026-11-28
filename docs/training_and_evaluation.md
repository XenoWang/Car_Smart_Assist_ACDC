# 训练与评估

## 数据清洗

```powershell
.venv\Scripts\python.exe scripts\clean_data.py --only acdc
.venv\Scripts\python.exe scripts\clean_data.py --only pixel_accurate_benchmark
.venv\Scripts\python.exe scripts\clean_data.py --config configs/data/cleaning_lost_and_found.yaml
```

清洗生成数据可用性清单与报告，不修改或删除原始数据。

## 模型训练

### 天气属性模型

```powershell
# 训练前检查数据、权重与显存
.venv\Scripts\python.exe -X utf8 scripts\train_weather_attention.py --config configs/model/weather_attention_train.yaml --preflight

# 训练
.venv\Scripts\python.exe -u -X utf8 scripts\train_weather_attention.py --config configs/model/weather_attention_train.yaml
```

训练使用 `weather_attention_train.yaml`，检查点和报告保存到独立实验目录；推理通过 `weather_default.yaml` 选择天气模型及权重。

### 能见度自编码器

```powershell
.venv\Scripts\python.exe scripts\train_visibility.py --config configs/model/visibility.yaml
```

### YOLO 检测器

```powershell
.venv\Scripts\python.exe scripts\prepare_detection.py --config configs/data/acdc_lost_and_found_detection.yaml
.venv\Scripts\python.exe scripts\train_detection.py --config configs/model/yolo_detection.yaml
```

联合检测数据迁移目录后，训练或评估命令可添加 `--joint-data-config configs/data/acdc_lost_and_found_detection.yaml`，用当前数据配置显式解析路径。只有内容、划分和监督语义一致时才保留既有身份；原清单和数据配置文件保持只读。

联合检测数据集仅支持完整九类数据：`fraction=1.0`、`classes=None`、`cache=False`、`single_cls=False`。这些参数的非默认设置会在训练开始前报错。

### 串行训练全部模型

```powershell
.venv\Scripts\python.exe scripts\train_pipeline.py --fresh
```

独立重训候选使用 `configs/model/weather_attention_retrain_300.yaml`、`configs/model/visibility_retrain_300.yaml` 与 `configs/model/yolo_retrain_300.yaml`。

## 评估

```powershell
# 天气：训练预算完成后重复训练命令，会重新导出评估结果
.venv\Scripts\python.exe -u -X utf8 scripts\train_weather_attention.py --config configs/model/weather_attention_train.yaml

# 能见度：将检查点路径替换为实际训练产物
.venv\Scripts\python.exe scripts\evaluate_visibility.py --config configs/model/visibility.yaml --checkpoint "<能见度检查点路径>"

# 检测（在 test 划分上评估）
.venv\Scripts\python.exe scripts\evaluate_detection.py --config configs/model/yolo_detection.yaml --split test
```

能见度评估的检查点必须与训练数据清单和划分配置匹配；使用 `--checkpoint` 指定要评估的权重。

端到端性能量测：

```powershell
.venv\Scripts\python.exe -X utf8 scripts\benchmark_pipeline.py --image "图片路径.png" --device auto --warmup 1 --repeats 5 --output artifacts/reports/benchmark
```

## 停止或恢复

向启动时使用的配置或运行目录发送 `--stop`。终端确认训练进程在本轮验证和保存后退出，再关闭原终端。已停止的任务只在明确选择继续时使用 `--continue`。[停止、恢复与重新开始](training_stop.md)

[项目首页](../README.md) · [数据说明](dataset.md) · [评估报告](../model_report.md)
