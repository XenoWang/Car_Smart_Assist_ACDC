# 风险与接管输出

[输入](#输入) · [风险等级](#风险等级) · [接管请求](#接管请求) · [门控边界](#门控边界) · [输出](#输出)

## 输入

`PerceptionResult` 提供能见度、天气属性、目标列表及各分支是否可用。

- `object_detection_available=true` 且目标列表为空，表示检测成功但没有框；空框不单独触发接管。
- 检测不可用、目标距离／方向缺失或置信度无效，会影响判断可靠性；天气未知只作诊断。
- 目标距离使用米，缺失为 `None`；方向未知为 `unknown`。
- 天气为 fog／rain／snow／night 独立属性。天气不确定不单独触发接管。

字段定义见 [标签与接口](label_spec.md)。

## 风险等级

`risk.assess_risk` 返回最高已知风险、识别证据、诊断、缺失信息和 `reliable`。

| 等级 | 含义 |
|---|---|
| none | 没有触发当前风险规则 |
| notice | 轻度提醒 |
| warning | 风险提醒 |
| critical | 紧急风险条件 |
| unknown | 无法形成可靠判断 |

存在部分有效证据时保留其风险等级，同时可设置 `reliable=false`。
距离、方向、天气倍率和置信度门槛读取 `configs/model/advisory_llm.yaml → advisory.policy`。

有效目标的规则距离：

```text
保守距离 = max(0, distance_m - uncertainty_sigma * distance_uncertainty_m)
规则距离 = 保守距离 / weather_risk_multiplier / direction_factor
```

按配置中的 critical／warning／notice 距离阈值分档，等于阈值时落入下一档。
风险与辅助接管共用 `src/car_smart_assist/advisory/policy/risk.py::confirmed_weather`。已确认的 `weather_attributes` 优先；多属性取最高基础风险和最大距离倍率，不叠乘，不再统一用0.7筛一次天气概率。仅属性输入也可用，概率只作有效性检查。

仅当新属性与概率均为空且格式有效时，才读取旧 `road_condition`，其原始置信度仍需达到配置门槛。新属性为空但概率有值，表示没有确认正属性，不能回退旧天气。任一新属性名称、格式或概率非法时，整份新天气不采信，只记诊断，不回退旧字段，也不单独请求接管。

## 接管请求

`handover_rules.evaluate_handover` 返回 `should_takeover`、`unable_to_judge`、动作、原因和风险结果。
以下条件可请求接管：

1. 无法可靠判断。
2. 已知风险达到 critical。
3. 可用接管分类头要求接管。
4. 已确认配置内的恶劣天气，且能见度为 DEGRADED。

BLIND 在 pipeline 中阻断感知，直接生成接管提示。
可信的低接管等级不能覆盖其他接管条件；接管分类头默认可缺省。
目标和接管头按原始置信度与既有门槛比较；DEGRADED另作风险证据。0.6乘子与 `effective_confidence` 保留作兼容，不再把折减值与0.7可靠性门槛混用。距离／方向未知、低置信度和critical仍沿用保守处理。

fog／rain／snow与DEGRADED可以联合辅助接管；night单独不触发该条件。兼容的旧天气也使用相同辅助规则。

## 门控边界

信息量低于原BLIND阈值时直接阻断，不因AE缺校准降为DEGRADED。information为NaN或无穷大时抛出评分故障，由pipeline既有兜底输出unknown风险并请求接管。

默认 `use_recon_z=false` 时，诊断用重建z不改变档位。显式启用重建判据后，z为NaN且要求校准时走故障；不要求校准时跳过重建判据；z为无穷大走故障。已确定的信息量BLIND优先于这些重建检查。AE本轮仍会运行，没有实现跳过AE的加速路径。

门控批量评分故障仍导致同批有效帧一起保守兜底；坏图解码已按RQ-01逐帧隔离，同序输出不可用和接管原因，好帧继续处理。原生 YOLO 只输出类别、框和置信度。可通过[可信几何来源](geometry_labels.md)补充距离、1σ 不确定度和相对运动方向。无来源、证据不匹配或信息不全时继续按未知处理。几何字段齐全也不绕过置信度、不确定度、天气辅助和已知紧急风险规则。

## 输出

`AdvisoryResult` 包含风险等级、提示文本、`should_takeover`、`evidence`、`source` 和 `policy_details`。能见度输出中的information／recon_z若为非有限诊断值，会序列化为null；内部评分及故障接管语义不变。
模板依据规则结果渲染；缺少可用输入或策略故障时返回兜底提示。
当前输出接管请求，没有驾驶员确认或车辆控制执行接口。

同帧可信观测与原生几何冲突时，不可靠原因中会记录 `geometry_conflict`。分开评估观测并保留可确认的较高风险，低置信度和不确定度检查不变。相同文字在最终 `advisory.evidence` 中按首次出现顺序保留一份，原各分支的结构化原因、触发码和接管条件均保留。

## 覆盖与接管联合复核

接管次数下降可能同时伴随目标漏检。在[离线汇总工具](../scripts/summarize_pipeline_evidence.py)中，原有无标注汇总入口继续可用。以下两种带标注的汇总只在推理结束后读取保存的结果。

- `--input paired_frames.json --detection-frames validation_frames.jsonl --output 新目录` 按图像编号与摘要核对两批数据，默认选择 `candidate`，可用 `--arm` 指定模型分组。载入原生输出及可选受控场景，逐框核对类别、坐标、置信度和顺序，使用同一批封存的监督范围和一对一匹配。按来源、证据状态和控制条件分别报告未匹配标注与接管变化。门控阻断、检测不可用或没有有效标注区域的帧不计入可评分分母。
- `--input kitti_frames.jsonl --kitti-coverage --output 新目录` 分开记录有框、空框、未唯一配对和无法评分的帧，并单列相机深度在 2 米到不足 15 米的行人。唯一配对受类别、交并比和歧义影响，未配对不能一律算作漏检。

输出包含 `summary.json` 与 `coverage.csv`。原生分支与受控分支使用相同的已核对检测结果，按各自实际参与帧数统计。控制值只用于检验规则。真值和未匹配标注不会传入判定接管的运行路径。

检测成功且有可评分区域时，缺少策略详情仍保留框、匹配与实际接管决定，可靠性计入 `reliability_unknown`，不生成虚构触发码。非空框的这类记录归入 `policy_unavailable`，空框仍归入 `empty`。内容损坏的策略结构会被拒绝。

离线受控记录中的 `geometry.frame_id` 和 `capture_ns` 必须与父帧的 `image` 和 `replay_ns` 逐项一致。已提供但不完整、类型无效或明确冲突的身份会终止汇总。历史仅含决策的记录及无身份的空框记录保留在原分母中，无法独立核验。逐帧表的 `control_identity_verified` 按控制条件标明是否核对了这两项，汇总分列 `identity_verified` 与 `identity_unverified`。

## 历史验证

早期回归覆盖已校准 best、未校准 last 的黑帧阻断和严格 JSON 输出，后续补充了坏帧逐项隔离及显式设备覆盖。各阶段结果与条件见[变更记录](../CHANGELOG.md)。
