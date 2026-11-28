# 预留任务的标签设计

本页面保存语义分割、学习式接管和指令训练的候选定义。当前项目部署规则接管和模板提示。单目距离与方向有[独立设计页](geometry_labels.md)，已接入的标签与训练数据见[现用规范](label_spec.md)。

## 语义分割标签

| 项目 | 定义 |
|------|------|
| 类别体系 | Cityscapes 19 类 |
| ignore_index | 255 |
| 映射位置（待实现） | `src/car_smart_assist/data/label_mapping.py`，当前仅占位 |
| 调色板 | 官方 Cityscapes 调色板，保证可视化跨实验可比 |

**为什么用 Cityscapes 19 类而不是 ACDC 原始类**：
Cityscapes 上的预训练权重可以直接复用，19 类也是分割领域常用的基准，
便于和公开结果对比。

## 接管边界标签

| 项目 | 定义 |
|------|------|
| 类别 | 0=clear / 1=approaching / 2=takeover_required |
| 编码 | 有序整数（**有序**，不是 one-hot 无序类别） |
| 类型 | 三档有序分级 |
| 来源 | 待构造并人工核验；当前规则输出不等同训练真值，规则见 `docs/handover_policy.md` |

**有序性的影响**：等级之间不是等距的，但顺序有意义。
如果后续尝试序回归（ordinal regression），这个标签可以直接用；
如果当作无序多分类处理，会丢失顺序信息。

## 指令数据标签（Stage 2）

| 项目 | 定义 |
|------|------|
| 格式 | chat jsonl，`{"image": ..., "conversations": [{role, content}, ...]}` |
| loss 计算 | **只对 assistant 回复计算**，system 与 user 部分 mask 掉 |
| 划分 | 按 ACDC scene 切分，与 Stage 1 使用**同一套** split.json |
| 负样本比例 | 不低于 40%（要包含大量「可以不接管」的情形） |

**负样本比例为什么重要**：
如果训练数据里绝大多数样本都是「建议接管」，
模型会学成一个永远喊接管的复读机。指标上可能看着不错（漏报率极低），
但实际完全不可用（误报率接近 100%）。

因此评测必须同时看漏报率和误报率（见 `configs/train/advisory_sft.yaml`）。
