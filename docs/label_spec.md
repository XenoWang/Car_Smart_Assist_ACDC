# 现用标签与接口

本页覆盖天气属性与联合九类检测。训练清单、权重和校准依赖相同的类别编码与监督语义。[数据集](dataset.md) · [规则输出](handover_policy.md)

## 天气现象与光照属性

当前使用 `perception/weather_attention.py` 的独立属性注意力模型，默认路由在 `configs/model/weather_default.yaml`，当前A组训练参数在 `configs/model/weather_attention_a.yaml`，SWAD对照参数另见 `configs/model/weather_attention_swad.yaml`。Stage 1 的旧 `road_condition` 头已禁用；不另行训练一套天气分类。属性顺序由配置校验，四个推理阈值读取已完成独立校准的检查点。

| 分组 | 属性 | 向量位置 | 含义 |
|------|------|----------|------|
| 天气现象 | fog | 0 | 雾场景属性 |
| 天气现象 | rain | 1 | 雨场景属性 |
| 天气现象 | snow | 2 | 雪场景属性 |
| 光照 | night | 3 | 夜间光照属性，可与前三项共存 |

固定向量顺序为 `[fog, rain, snow, night]`。每一位是独立的 0/1 标签，训练使用
ASL，SWAD 用验证 BCE 监测谷底；推理分别使用 sigmoid 和各属性阈值，分数不要求加起来等于 1。
例如夜雾为 `[1, 0, 0, 1]`，夜雨为 `[0, 1, 0, 1]`。这些是属性组合，不是新增的互斥类别。

### 现有数据的标签映射

| 数据来源 | 标签向量 `[fog, rain, snow, night]` |
|----------|-------------------------------------|
| ACDC fog 子集 | `[1, 0, 0, 0]` |
| ACDC rain 子集 | `[0, 1, 0, 0]` |
| ACDC snow 子集 | `[0, 0, 1, 0]` |
| ACDC night 子集 | `[0, 0, 0, 1]` |
| ACDC 白天正常参考图 | `[0, 0, 0, 0]` |
| Pixel Accurate `day_fog*` / `night_fog*` | `[1, 0, 0, 0]` / `[1, 0, 0, 1]` |
| Pixel Accurate `day_rain*` / `night_rain*` | `[0, 1, 0, 0]` / `[0, 1, 0, 1]` |
| Pixel Accurate `day_clear` / `night_clear` | `[0, 0, 0, 0]` / `[0, 0, 0, 1]` |

ACDC 目前按子集名称生成单正标签，其余位置为 0；这是现有的监督映射，并不表示逐图额外核实过其他现象不存在。
不能把旧的 `fog/night/rain/snow` 整数编号直接当作新向量的位置。Pixel Accurate 按文件名分别解析天气与昼夜；
`fog20`、`rain55` 等数值目前不作为强度或距离回归标签，也没有 snow 正样本。

### 推理结果和适用范围

- `probabilities` 保存四个属性的模型分数，`decisions` 保存各自是否达到配置阈值，`attributes` 列出达到阈值的属性。
- 所有属性低于阈值只表示“未检出配置中的属性”，不等于确认晴天、白天或道路安全；当前没有独立的晴天类别或未知类别输出。
- 高分表示模型对属性的判断倾向，不代表雨更大、雾更浓或积水更深。夜雪、雾雨等组合虽可表示，不能因此宣称所有组合都已充分验证。
- `weather_warning` 用于独立天气提醒。接管策略只在已识别 fog/rain/snow 且能见度为 DEGRADED 时将其作为辅助条件；night 单独不触发。
- 旧 `PerceptionResult.road_condition` 保留给既有调用方；独立模型通过 `weather_attributes` / `weather_probabilities` 传递，不将多标签压回单类别。

当前默认是 format_version=1 的A组第85轮权重 `artifacts/checkpoints/weather_attention_ablation/reduced_tuning/best.pt`，由 `weather_default.yaml` 路由。SWAD实验导出的第52轮单点与平均权重保留作对照；各版本由 `WeatherAttentionPredictor` 检查结构与校准签名。

旧 CNN 的 format_version=2 及金字塔 ASL 的 format_version=3 只保留作历史对照，分别由原预测器读取。雨天残差增强路线已废弃，其实现、配置和多余权重已清理。

当前按 ACDC 采集协议和 Pixel Accurate 元数据生成四属性标签，known_mask全1；这不表示共存天气已逐图人工核验；损坏清单、完整录制组、参考配对和重复图绑定沿用现有数据入口。数据量 9,612 张，四分 5,696／796／962／2,158，种子 42。没有新增物理雨量、水深或逐像素积雪面积标签。当前预测的 `cues` 保持空字典，接口仍兼容历史字段。

## 检测类别、格式与监督区域

ACDC 原始 COCO 框为 `[x, y, w, h]`，缩放、裁剪和导出须同步处理框坐标。有效小框（含高度不足 20 像素）仍保留；截断框裁到图像范围，完全在图外或非有限框会报错。候选测距质量过滤独立于检测导出。

### 当前 YOLO 使用的数据格式

连续类别 ID 按配置顺序为 car/truck/bus/motorcycle/bicycle/person/rider/train（0–7），
由源 Cityscapes ID 26/27/28/32/33/24/25/31 映射。
标签为 `class xc yc width height`，坐标除以原图宽高；推理输出 xyxy 为原图绝对像素。

仅使用合并 train/val JSON，按原始 GoPro 拍摄组分层四分。crowd 图片暂时整张不导出，
不把忽略群体区域当成背景；官方 test 图片没有检测真值，不进入有监督评估。
单独 ACDC 检测输出不包含掉落货物监督，也不提供方向／距离真值；联合监督范围见下节。

### 联合道路杂物标签（2026-10-08）

ACDC 原类别 ID 0–7 保持不变；联合数据增加 `road_obstacle=8`，由 Lost & Found
`labelTrainIds=2` 的实例像素生成包围框。忽略值 255、被映射为背景的对象类型不转换为正样本。
它表示标注杂物候选，不保证覆盖“所有道路阻塞”或“所有未知物体”。
未标注类别与 ROI 外区域不提供背景负样本；标注正样本按交通类别／杂物类别互斥监督。
Source-aware 验证只评价对应类别及已标注区域，推理不读取真值；距离／方向仍无新增真值。

### ACDC 标注格式与雨天训练文件

以下全部基于实际解压后的文件核实，不是转述。

**类别清单**（COCO `categories`，ID 沿用 Cityscapes 体系）：

| ID | 名称 | supercategory | train 集实例数 |
|----|------|---------------|---------------|
| 26 | car | vehicle | 6657 |
| 24 | person | human | 1692 |
| 27 | truck | vehicle | 537 |
| 33 | bicycle | vehicle | 392 |
| 32 | motorcycle | vehicle | 250 |
| 25 | rider | human | 227 |
| 31 | train | vehicle | 212 |
| 28 | bus | vehicle | 168 |

> `train` 是**铁路列车**（Cityscapes 沿用的类别）。城市道路场景中出现 212 个实例
> 值得怀疑是标注噪声或确实途经铁路。**不要**把它当作"训练集"的笔误，
> 当前按配置保留为独立类别；不能仅凭实例数将其判成噪声或合并，进一步标签审计需核对原图。

**标注条目字段**：`iscrowd, category_id, bbox, area, segmentation, image_id, id`
`segmentation` 是 **COCO RLE 压缩格式**，解码需要 `pycocotools`（已列入依赖）。

**划分文件**（每个文件含 `images` / `categories` / `annotations` 三个键）：

| 文件 | 图像数 | 标注数 |
|------|--------|--------|
| `gt_detection/instancesonly_train_gt_detection.json` | 1600 | 10135 |
| `gt_detection/instancesonly_val_gt_detection.json` | 406 | 2794 |
| `gt_detection/{fog,night,snow}/instancesonly_*_{train,val}_gt_detection.json` | 各 400/100+ | 见下 |
| `gt_detection/*/instancesonly_*_test_image_info.json` | 2000 总量 | **无标注**（test 标注按基准惯例不公开） |

各天气 train：fog 400 图/2290 标注、night 400/2975、snow 400/2831。
各天气 val：fog 100/640、night 106/559、rain 100/763、snow 100/832。

> 🐞 **官方打包缺陷（已用 md5 确证）**
>
> `gt_detection/rain/instancesonly_rain_train_gt_detection.json` 与
> `gt_detection/instancesonly_train_gt_detection.json` **md5 完全相同**
> （`176582bc2b69a8e05dbcc88123ec041e`），都是 1600 图 / 10135 标注。
> 即 per-condition 的 **rain/train 文件是错的**，内容是全部天气的合并结果。
>
> **影响**：按天气分层采样或做 rain 子集消融时，若读这个文件会静默拿到全量数据。
> **规避**：需要 rain 的训练子集时，从 all-conditions 文件按 `file_name` 前缀
> （`rain/train/`）过滤，**不要读那个 per-condition 文件**。
> `rain/val` 是正常的（100 图 / 763 标注），可直接用。

## 历史与预留接口

- [距离、方向和相机几何](geometry_labels.md)
- [语义分割、学习式接管与指令](planned_labels.md)

## 标签变更记录

| 日期 | 变更 | 影响 |
|------|------|------|
| 2026-09-20 | 初始版本 | — |
| 2026-10-06 | 天气规范对齐已训练的独立多属性模型，明确顺序、数据映射及旧头禁用 | 文档/旧配置对齐；当时 v2 天气权重及标签不变 |
| 2026-10-15 | 默认使用预训练属性注意力及验证选出的单点权重，SWAD 保留对照；移除雨残差增强 | 输出字段和四属性顺序保持兼容，阈值从各自校准检查点读取 |
