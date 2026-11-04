# Fracture Algorithm · v0.9.0

输入 **原始 CT＋单根目标骨 mask**，按灰度 / BDRD 与指定骨折形态生成**带周围组织灰度的模拟 CT**、骨块标签、裂隙和评分。新增形态接口不调用力学、外力或冲击求解器。

**接口状态：当前推荐使用非力学形态模拟接口；外力驱动／冲击动力学接口仍在优化，作为实验性接口保留。**

## 下载与安装

[v0.9.0 发布页](https://github.com/OceandeepGavin/fracture-algorithm/releases/tag/v0.9.0)，仓库保持 **Private**。

| 文件 | 用途 |
|---|---|
| `fracture_algorithm-0.9.0-py3-none-any.whl` | 安装版，安装后直接调用 |
| `fracture-algorithm-0.9.0-source.zip` | 代码版，含源码、文档、测试和示例 |
| `morphology-v0.9-transfer-atlas.pdf` | 股骨与胫骨的原图 / 模拟图对照 |

Python 3.9+；依赖 NumPy、SciPy、SimpleITK、nibabel。

```bash
python -m pip install ./fracture_algorithm-0.9.0-py3-none-any.whl
```

代码版解压后在含 `pyproject.toml` 的目录执行 `python -m pip install -e .`。生成展示图另外安装 `python -m pip install ".[figures]"`。

## 调用并输出 CT 图像

```python
from fracture_algorithm import simulate_morphology_files, save_morphology_result

result = simulate_morphology_files(
    "ct.nii.gz", "bone_mask.nii.gz",
    pattern="wedge_fragmented", local_fragments=2,
    position=0.5, motion_scale=1.0, seed=20261029,
)
save_morphology_result(result, "output_case")
print(result["confidence"])
```

命令行：

```bash
fracture-morphology --ct ct.nii.gz --mask bone_mask.nii.gz --output output_case --pattern wedge_fragmented --local-fragments 2
```

CT 与 mask 必须同尺寸、同空间坐标，mask 为单根骨的0/1标签；支持各向异性正交体素与任意骨轴方向。输出目录应不存在。若输入是数组，调用 `simulate_morphology(gray, bone_mask, affine, **parameters)`。

## 七类形态与可调参数

| pattern | 形态 | 典型设置 |
|---|---|---|
| transverse | 横断 | angle_deg=8 |
| oblique | 斜形 | angle_deg=40 或65 |
| spiral | 螺旋 | angle_deg=55, twist_deg=170 |
| wedge_intact | 完整楔形 | 两端主片＋侧方骨楔 |
| wedge_fragmented | 碎裂楔形 | local_fragments=2 或3，只细分骨楔 |
| segmental_intact | 完整节段 | segment_length_diameters=2.0 |
| segmental_fragmented | 碎裂节段 | 中间段局部再分割 |

`position` 控制轴向位置；`azimuth_deg` 控制周向朝向；`roughness_ratio` 控制BDRD边界细化带宽；`motion_scale` 控制默认移位，`rotation_scale` 控制默认旋转。默认平移上限8体素，旋转单轴上限12度；实际值受视野和身体包络约束。

按骨块编号单独调整：

```python
result = simulate_morphology_files(
    "ct.nii.gz", "bone_mask.nii.gz",
    pattern="wedge_intact", seed=20261029,
    fragment_shifts_xyz={3: [1, 0, 0]},
    fragment_rotations_deg={3: [0, 0, 4]},
)
```

平移单位为原生体素，旋转沿CT网格物理轴，以度为单位。身体包络与视野约束后的实际变换见 `trace`。完整说明见 [形态接口文档](docs/CLINICAL_MORPHOLOGY.md)。

## 实际图像结果

3例股骨＋3例胫骨，固定参数各生成七类形态，共42组；另有4组重采样 / 轴重排技术测试。42组均输出有限值CT，实际位移、旋转、重叠和包络诊断见迁移记录。六份源数据使用相同预处理网格，供体独立性未核实；腓骨尚未测试。

![6例股骨与胫骨：原骨、模拟骨、原CT和模拟CT](docs/images/morphology_cases_compact.png)

六例采用不同形态：斜形、螺旋、完整／碎裂楔形、完整／碎裂节段。[查看高清图](docs/images/morphology_cases_compact.png)。

[全部6份源骨对照与迁移记录](docs/MORPHOLOGY_TRANSFER.md)；[逐例参数和诊断](demo_results/morphology_transfer_summary.json)。胫骨采用相同形态规则，不赋予股骨32系列临床分型标签。

## 输出文件

- `simulated_ct.nii.gz`：带周围组织灰度的模拟CT。
- `fragment_labels.nii.gz`、`bone_mask.nii.gz`：移动后的骨块和骨骼标签。
- `source_crack_mask.nii.gz`：移动前的源裂隙。
- `image_confidence.nii.gz`：逐体素灰度支持信息。
- `tissue_synthesis_mask.nii.gz`：原骨移走后估计的组织区域。
- `result.npz`、`metadata.json`：全部数组、参数、实际变换和几何评分。

NIfTI图像可直接在3D Slicer / ITK-SNAP中打开。评分随结果返回，不作为失败门槛；评分不是临床真实性概率。体素开缝后可能有少量离散岛，结果中保留并记录。

## 运行示例与测试

```bash
python examples/morphology_demo.py --output phantom_result
python -m unittest discover -s tests
```

体模示例不需要外部数据，输出明确标为合成体模的原始CT与模拟CT。真实数据迁移脚本为 `examples/transfer_morphology.py`，读取每个源骨子目录的 `data_crop.nii` 和 `label_new.nii`。形态参数展示脚本为 `examples/clinical_gallery.py`。

## 其他独立接口

原有BDRD `simulate` / `simulate_files` 接口继续保留：[原接口使用说明](docs/USAGE.md)、[旋转说明](docs/ROTATION.md)。

外力冲击接口**仍在优化**，包括材料参数、碎裂形态与 CT 图像重建，当前作为实验性接口保留：[冲击动力学](docs/IMPACT.md)、[相对灰度材料模式](docs/RELATIVE_GRAY.md)。

## 引用本仓库

通过仓库页面右侧的 **Cite this repository** 获取APA或BibTeX格式，引用元数据见 [CITATION.cff](CITATION.cff)。

## 参考文献

1. Zeng B, Wang H, Tao X, Shi H, Joskowicz L, Chen X. A bidirectional framework for fracture simulation and deformation-based restoration prediction in pelvic fracture surgical planning. *Medical Image Analysis*. 2024;97:103267. [DOI:10.1016/j.media.2024.103267](https://doi.org/10.1016/j.media.2024.103267).
2. Zhao X, Xiao D, Zhang T, et al. Pelvic Fracture Reduction Planning via Joint Shape-Intensity Reference. *IEEE Transactions on Medical Imaging*. 2026;45(4):1352-1368. [DOI:10.1109/TMI.2025.3621670](https://doi.org/10.1109/TMI.2025.3621670).
3. Meinberg EG, Agel J, Roberts CS, Karam MD, Kellam JF. Fracture and Dislocation Classification Compendium-2018. *Journal of Orthopaedic Trauma*. 2018;32(Suppl 1):S1-S170. [DOI:10.1097/BOT.0000000000001063](https://doi.org/10.1097/BOT.0000000000001063).
4. Giannoudis PV, Pape HC, Schütz M. *AO Surgery Reference: Femoral shaft*. AO Foundation. [官方形态定义](https://surgeryreference.aofoundation.org/orthopedic-trauma/adult-trauma/femoral-shaft). 访问日期：2026-11-04.

[各骨折形态的官方定义](docs/REFERENCES.md#骨折形态定义) · [BibTeX](docs/references.bib)
