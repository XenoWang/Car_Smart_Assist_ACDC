# 当前架构

从单帧图像到司机提示，默认依次执行门控、天气、联合检测与规则。入口见[推理管线](../src/car_smart_assist/inference/pipeline.py)。

## 推理与安全顺序

```mermaid
flowchart TD
    Input[声明格式的图像输入] --> RGB[共享转换 RGB HWC uint8]
    RGB --> Gate[能见度评分与门控]
    RGB -->|坏输入| InputFault[记录不可用并保守提示]
    Gate -->|BLIND| Stop[跳过天气与检测 直接接管]
    Gate -->|VISIBLE或DEGRADED| Weather[A85 四独立属性]
    Weather --> Detection[联合九类YOLO]
    Detection --> Geometry[可选同帧几何证据]
    Geometry --> Rules[原始置信度与现代天气属性参与规则]
    Rules --> Result[PipelineResult 严格JSON]
    Gate -->|评分故障| Fallback[不可用与接管兜底]
    Stop --> Result
    InputFault --> Result
    Fallback --> Result
```

run_batch仅门控批量评分；天气与检测当前逐帧顺序调用。坏输入单帧隔离、结果等长同序；评分或门控判定数量与有效输入不一致时，所有有效帧都跳过感知并请求接管，坏输入仍保留自己的诊断。blocked只代表BLIND，不把模块不可用混同为空框或全体blocked。

检测后可由调用方显式注入[外部几何来源](geometry_labels.md)。每帧独立核对帧身份、标定、类别与原图框。只有成功匹配的有效字段参与风险评估，缺失时保持未知。

## 当前模块

- [图像输入](../src/car_smart_assist/data/image_input.py)：所有相机面对入口共享转换；NumPy视图可用自身shape/dtype/stride，原始buffer须声明尺寸/dtype/行跨度，YUV声明矩阵/量化范围，P010/P012位深由格式固定。真实SDK/GPU surface等适配见[边界](camera_inputs.md)。
- [能见度](../src/car_smart_assist/perception/visibility/)：多尺度AE诊断和信息量门控；默认use_recon_z=false，AE仍运行。低信息量BLIND不因缺校准弱化，非有限评分走故障路径。
- [天气](../src/car_smart_assist/perception/weather_attention.py)：默认路由由weather_default.yaml绑定A85；三尺度特征、四属性查询、ASL/known-mask与来源采样已存在。
- [检测](../src/car_smart_assist/perception/joint_yolo.py)：八类交通目标和road_obstacle；保持原最高类别资格、阈值、NMS/数量截断合同及校准身份。失败不静默回退旧模型。
- [策略schema](../src/car_smart_assist/advisory/schema.py)与[规则](../src/car_smart_assist/advisory/policy/)：现代属性优先，取最高基础风险/最大距离倍率；旧road_condition仅缺现代结果时兼容。距离缺失None、方向unknown，当前提示为规则/模板。

## 训练与评估边界

天气推理导出format1、AE训练format3、YOLO完整恢复format5、串行队列state format1各自独立。新权重、校准、数据划分、best身份和pending梯度恢复必须匹配；[停止协议](training_stop.md)为轮末协作，不自动继续用户暂停任务。

ROI指标、合成门控退化与反复查看的开发test均有范围限制，不当实车或未见泛化证据。阶段计时不等于采集到提示完整延迟。单目测距和运动方向估计、分割、学习式接管、LLM/VLM 及车辆控制尚未接入。

## 审计与量测入口

验证器与逐帧部署可能使用不同的矩形填边。比较时核对权重、张量尺寸、缩放、阈值、匹配顺序和 ROI 分母；测速区分文件读取与预解码、完整管线与单阶段。[检测诊断](yolo_baseline_profile.md) · [模型评估](../model_report.md)

## 独立三模型恢复目录

如果本机已有可信的恢复包，可以在 [演示脚本](../scripts/run_pipeline.py) 显式传入 `--recovery-dir`。指定 `--device` 时三个分支使用同一设备。模型路径、天气损失选项和恢复目录不能同时覆盖。不指定恢复目录时仍走原配置。演示中的全黑对照帧照常追加。

[独立加载器](../src/car_smart_assist/inference/recovery.py) 从目录下读取 `profile.json`。版本 1 使用 `format_version`、`visibility_split` 和 `files`。后者按以下相对路径记录每个文件的 SHA-256，生成时须使用已经独立核对过的来源与最佳权重。

| 模块 | 恢复包内的文件 |
|---|---|
| 能见度 | `visibility.yaml`、`visibility/best.pt`、`reports/train_history.json` |
| 天气 | `weather/recipe.yaml`、`weather/best.pt`、`weather/calibrated_thresholds.json` |
| 检测 | `detection/inference.yaml`、`detection/best.pt`、`detection/best_class_threshold_v1/calibration.json` |

恢复目录隔离权重与标定。检测器仍读取项目中的数据清单以核对类别顺序和划分身份。只有能见度训练完成且校准与权重相符、天气阈值与权重相符、检测校准符合现有检测合同，管线才可用。缺件或身份不符时终止构建。文件摘要用于检查内容是否发生变化，恢复包及其清单都应来自可信的本地来源。

### 风险策略锁

独立恢复入口还要求恢复目录下的 `policy_lock.json`。它将原九份文件的清单和生效规则绑定在一起，不改写历史 `profile.json`。由可信打包方根据已经核对的发布输入制作，字段如下。

| 字段 | 取值 |
|---|---|
| `format_version` | 整数 1 |
| `profile_sha256` | 恢复目录内 `profile.json` 原始字节的 SHA-256 |
| `policy_sha256` | 显式项目根下 `configs/model/advisory_llm.yaml` 的生效规则，经 `load_policy_config(path=...)` 解析校验后调用 `fingerprint()` |

加载器只读策略锁。缺锁、组合摘要不同或生效策略漂移都会停止构建。首次策略判断直接使用已校验的不可变配置，`pipe.cfg["advisory_policy_sha256"]` 可供记录。仅调整注释、排版或未启用的语言模型配置不会改变规则摘要。旧恢复包需由可信打包方先补齐与审核记录一致的锁，不能根据未知来源的配置自动签发。普通 `InferencePipeline.from_config` 将策略文件路径绑定到构建时的 `project_root`，首次需要规则时读取并缓存。缺失或无效时返回兜底接管，不能从其他安装目录借用规则。独立创建 `AdvisoryGenerator` 且未指定路径时仍使用原有默认位置。
