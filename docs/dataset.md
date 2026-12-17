# 数据说明

## 目录与文件

| 数据集 | 目录 | 使用文件 |
|---|---|---|
| ACDC | `data/raw/acdc/` | RGB 图像、参考图、原生标注 |
| KITTI | `data/external/kitti/` | image_2、label_2、calib |
| Pixel Accurate | `data/external/pixel_accurate_depth_benchmark/pixel_accurate_depth_benchmark/` | `rgb_left_8bit.zip` |
| Lost & Found | `data/external/lost_and_found/` | leftImg8bit、gtCoarse |

## ACDC

从 ACDC 官方入口申请数据，下载后按包内目录解压到 `data/raw/acdc/`。
图像主包为 `rgb_anon_trainvaltest.zip`；语义与检测标注分别为 `gt_trainval.zip`、`gt_detection_trainval.zip`。
ACDC 的使用范围和许可按数据提供方条款执行。

天气 RGB 路径：

```text
rgb_anon/{fog,rain,snow,night}/{train,val,test}/{sequence}/*_rgb_anon.png
rgb_anon/{fog,rain,snow,night}/{train_ref,val_ref,test_ref}/{sequence}/*_rgb_ref_anon.png
```

主条件目录用于天气标签；白天正常参考图用于能见度训练，也作为四属性天气的明确负样本，与对应恶劣图保持同组。
GOPRxxxx 与 GP01xxxx 等章节属于同一录制组，划分时整体处理。
语义标签使用 Cityscapes 19 类；检测框按配置中的八类映射导出。
ACDC 不提供本项目需要的积水深度、雪厚、米制可见距离、真实接管行为和单目目标距离真值。

## KITTI

使用目标检测基准中的左目图片、目标标签和相机标定：

```text
training/image_2/
training/label_2/
training/calib/
```

KITTI 的几何与候选距离约定见[距离和方向](geometry_labels.md)。距离训练和标签构造入口目前还没实现。

## Pixel Accurate

保留原始 ZIP，天气入口直接读取 `rgb_left_8bit.zip` 中的成员。
识别文件名：

```text
scene{编号}_{day|night}_{clear|fog数值|rain数值}_{帧编号}.png
```

fog／rain 与 night 分别形成标签；文件名中的数值保留为来源元数据，模型目前不输出物理雨量或雾距离。
同一个 scene 整体划分。当前注意力天气模型的项目四分为scene 3训练、scene 2验证、scene 4校准、scene 1开发测试；旧雨残差增强的三分约定仅属历史，不用于当前默认模型。

## Lost & Found

RGB 与标签目录：

```text
leftImg8bit/{train,test}/{scene}/
gtCoarse/{train,test}/{scene}/
```

保留 labelIds、labelTrainIds、instanceIds 与原说明文件。
检测数据准备从实例标注和障碍标签的交集生成框，按拍摄地点分组；官方 test 不参与训练。
未标注区域不当作完整的背景负例，RGB 与标签几何尺寸保持一致。

## 清洗与处理产物

清洗统一运行 `scripts/clean_data.py`，配置位于 `configs/data/cleaning*.yaml`。
过滤清单在 `data/processed/manifests/`，检查报告在 `artifacts/reports/cleaning/`。
invalid 只表示确认损坏的项；suspect 保留。原始图像、标签和 ZIP 不修改。
ZIP 损坏项以 `archive::member` 标识。

当前天气模型缓存及固定四分清单位于 `data/processed/weather_pyramid/`；`data/processed/weather/` 是历史 CNN 的缓存。检测准备入口为 `scripts/prepare_detection.py`，输出位置由对应数据 YAML 指定。
标签与输出字段见 [标签规范](label_spec.md)，运行命令见[训练与评估](training_and_evaluation.md)。

## 独立夜间检测来源

可选的 [BDD100K 夜间清单工具](../scripts/prepare_bdd_night.py)读取已获许可且解压的 100K 关键帧与 Detection 2020 标注。请先核对[原始包和校验值](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst)与[数据许可](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst)。清单会记录实际文件摘要，不能单凭摘要证明下载来源。工具不联网、不代为接受条款，也不更改现有训练数据。

输入根目录应包含 `images/100k/{train,val}/*.jpg` 和 `labels/det_20/det_{train,val}.json`。标注采用 [Scalabel 帧数组](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst)，图像为 1280×720。若检测文件缺少拍摄时间属性，可用 `--attributes-dir` 指定包含 `bdd100k_labels_images_train.json` 和 `bdd100k_labels_images_val.json` 的目录，按完整文件名补充元数据，不替换检测框。

在项目根目录使用已解压的本地数据，示例路径如下。

~~~powershell
& '.venv/Scripts/python.exe' -B -X utf8 'scripts/prepare_bdd_night.py' --root 'data/external/bdd100k' --output 'artifacts/reports/bdd_night/first/index.json'
~~~

仅纳入明确标注为 `night` 的关键帧。原始训练划分进入候选池，原始验证划分保留为外部评估，原始测试划分不读取。每张图保留全部项目交通类别的框，重点单列小汽车和行人，不合并骑行者，不监督道路障碍。以 [BDD100K 类别约定](https://github.com/bdd100k/bdd100k/blob/master/bdd100k/configs/det.toml)和 [Scalabel 端点约定](https://github.com/scalabel/scalabel/blob/master/scalabel/label/transforms.py)为依据，将右下端点转为半开区间并限定到画面内。群体、忽略、歧义类或标注缺失的夜间帧单独记为排除。明确的空标注列表可保留为负例。

清单按视频标识或关键帧名、文件摘要及选中图像的解码摘要检查重复。未核验同一路段、同一车载相机或相似场景。首次落地应核对这些残余风险和各类排除分母。该清单独立于默认联合训练，不能直接作为训练配置或官方评测成绩。输出需使用新文件。

### 夜间来源配对计划

[夜间采样入口](../scripts/prepare_night_mix.py)读取已经核对的本地夜间清单回执与联合数据清单，生成一份供审查的采样计划。传入 `--receipt`、事先记录的 `--receipt-sha256` 及位于 `artifacts/reports/` 下的新文件 `--output`。只读源数据，需要带有 `scipy.optimize.milp` 的 SciPy 版本。

两组保留联合训练清单中的全部样本。对照组额外重放原有 ACDC 夜间训练图一次，外部组从 BDD100K 的训练候选中选等量整图。两组新增的极小与非极小汽车、行人框数以及含行人、含极小行人和无两类目标的图数须分别相同。极小按长边 960 参照面积严格小于 256 平方像素划分。每张候选的四种框数不能超过对照组对应单图最大值。按文件路径摘要排序，同一视频标识首段最多保留一张。这是保守的分散采样约束，不能保证不同道路。

[规划器](../src/car_smart_assist/data/night_mix.py)在满足硬约束后尽量贴近原夜图的单图目标数量组合和外部训练候选的天气比例。统计目标相同不代表遮挡、位置和其他交通类也相同。无可认证方案或求解超时即停止，不自动放宽条件。输出仅包含两个增量列表、来源摘要和监督要求。没有将 BDD100K 冒充原有来源，默认训练器不会自动加载。以后接入训练时，两个新增分组均需保留整图八类交通标注，且未标注的道路障碍即使在交通前景位置也不能作负监督。请遵守数据许可，当前研究副本仅限本机非商业用途。

[第二版夜间配额](night_mix_v2.md)在原有对照上增加更小的面积分档、其他交通类别总数和雨雪行人覆盖约束。独立入口只写新清单，保留第一版结果。
