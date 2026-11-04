# 按临床形态控制的 BDRD 骨折模拟

BDRD原方法来源：Zeng B, et al. *Medical Image Analysis*, 2024;97:103267。[DOI:10.1016/j.media.2024.103267](https://doi.org/10.1016/j.media.2024.103267)。完整资料见[参考文献](REFERENCES.md)。 分水岭基础参见Beucher（1992），亦列于参考文献。

v0.9.0 接口 `fracture_algorithm.morphology`，输入 CT 和单根目标骨 mask，生成七种股骨干形态目标，保留周围组织灰度。此接口不调用力学、冲击或材料求解器。

安装：`python -m pip install ./fracture_algorithm-0.9.0-py3-none-any.whl`。代码版解压后运行 `python -m pip install -e .`。图像展示脚本另外需要 `python -m pip install ".[figures]"`。

```python
from fracture_algorithm import simulate_morphology_files, save_morphology_result

result = simulate_morphology_files(
    "ct.nii.gz", "bone_mask.nii.gz",
    pattern="wedge_fragmented", local_fragments=3,
    position=0.5, roughness_ratio=0.12,
    motion_scale=1.0, seed=20261029,
    fragment_rotations_deg={3: [0, 0, 4]},
)
save_morphology_result(result, "output_case")
print(result["confidence"])
```

输入必须在同一坐标系；仅对已经人工确认配对、mask 丢失原点的资料显式传入 `bind_zero_origin_mask=True`。

数组调用：`simulate_morphology(gray, binary_bone_mask, affine, **parameters)`，输入 XYZ 三维数组，affine 为原生体素到 RAS 坐标的正交仿射。骨骼可沿任意方向，支持各向异性体素；shear 网格需先将 CT 和 mask 一起重采样到正交网格。mask 必须为有限二值数组。

命令行可直接输出图像：

```bash
fracture-morphology --ct ct.nii.gz --mask bone_mask.nii.gz --output output_case --pattern wedge_fragmented --local-fragments 3 --motion-scale 1.0
```

或运行 `python -m fracture_algorithm.morphology_cli`，参数相同。该命令仅运行非力学形态模拟。

无需外部数据的运行示例：`python examples/morphology_demo.py --output phantom_result`，输出原始合成管状骨CT、模拟CT和标签；该例明确为合成体模。

| pattern | 形态目标 | 主要设置 |
|---|---|---|
| transverse | 横断，32A3 | angle_deg=8 |
| oblique | 斜形，32A2 | angle_deg=40 或 65 |
| spiral | 螺旋，32A1 | angle_deg=55, twist_deg=170 |
| wedge_intact | 完整楔形，32B2 | 侧方楔块；共3个标签 |
| wedge_fragmented | 碎裂楔形，32B3 | local_fragments=2 或3，仅细分楔块 |
| segmental_intact | 完整节段，32C2 | segment_length_diameters=2.0 |
| segmental_fragmented | 碎裂节段，32C3 | segment_length_diameters=2.2, local_fragments=3 |

`angle_deg` 是引导裂面的趋势角，`twist_deg` 是沿一个骨干直径的方向变化参数，不是测得的临床角度。`position` 为轴向相对位置；`azimuth_deg` 控制周向朝向。`roughness_ratio` 控制原 BDRD 边界可偏离宏观引导形态的带宽。分段长度以骨干直径为单位。

`fragment_shifts_xyz={3: [1, 0, 0]}` 单独指定标签3的原生体素整数平移；`fragment_rotations_deg={3: [0, 0, 4]}` 指定沿 CT 网格物理轴的 XYZ 旋转角，按 Rz @ Ry @ Rx 顺序合成。最终实际变换见 trace，其中同时保存体素和 RAS 变换矩阵。`motion_scale=0` 关闭默认移位，`rotation_scale=0` 关闭自动旋转；两者同时为0才关闭全部默认运动。显式指定的单块平移/旋转仍可生效。

## 与用户提供形态参考的结合

《股骨骨折数据模拟方法与代码索引_20261103.pdf》第4-5页描述了六类骨干配方：一道横/斜裂面、两道相反倾向裂面围成楔块、双层裂面隔出节段；B3/C3 只进一步切分局部中间区域。本接口采用这些形态关系，并补充螺旋目标。参考中的近端和远端配方尚未接入本接口。

参考的实现是完整表面网格与非平面实体切割；本实现从原始 CT 开始，调用原 BDRD 灰度/距离变换及分水岭函数，以临床形态作为大区域标记，在 BDRD 势场上做标记分水岭。原 BDRD 函数保持不变；分区扩展是新增实现。未复制参考中的恒定皮质厚度、Poisson 重建或毫米级尖齿参数。

## 输出与评分

输出包括模拟 CT `gray`、骨块 `fragment`、原始分区 `source_fragment_id_before_crack`、裂隙 `source_crack_mask`、实际平移/旋转及置信评分。评分是几何诊断启发值，不是临床真实性概率。几何诊断不作为输出失败门槛。基础输入维度、坐标和非有限值检查用于避免错误调用。

`save_morphology_result` 保存 `result.npz`、`metadata.json`，以及可直接在 3D Slicer / ITK-SNAP 中打开的 `simulated_ct.nii.gz`、`fragment_labels.nii.gz`、`bone_mask.nii.gz`、`source_crack_mask.nii.gz`、`image_confidence.nii.gz`。这些图像共享原生尺寸与 affine。`source_crack_mask` 位于移动前的源骨坐标；模拟 CT 和骨块标签位于移动后同一图像网格。

`image_confidence` 是原始/运输/重建支持信息图；全局 `confidence.score` 是覆盖率、重叠、接触、按体素体积加权的连通性等几何诊断的乘积。两者均非经过临床数据校准的概率。

细小离散成分可能在体素裂隙打开后出现，原始结果中保留并计入诊断；展示三角网格使用0.55体素距离场平滑，原生 CT 和标签不平滑。

官方形态来源：[AO Surgery Reference 股骨干](https://surgeryreference.aofoundation.org/orthopedic-trauma/adult-trauma/femoral-shaft)，[AO/OTA 分类](https://classification.aoeducation.org/)。代码中的 MORPHOLOGIES 含逐类原始链接。

实际迁移结果见 [迁移试验记录](MORPHOLOGY_TRANSFER.md)。形态参考表中的32系列编码来自股骨干；将形态用于胫骨时，不直接把这些编码作为胫骨的临床标签。

## 默认错位幅度

`opening_ratio=0.30`、`motion_scale=1.0`、`max_translation_voxels=8`；`rotation_scale=1.0`、`max_rotation_deg=12`。两主骨段请求较小相反旋转，局部骨块请求较大交替旋转，局部单轴请求约8-10度。位置与角度仍受原生视野和推定身体包络约束，实际值以trace为准。单块显式角度覆盖该块的默认角度；其他骨块仍使用自动角度。

## 原骨空缺的图像重建

先排除源骨边缘约1.5个最小体素间距的皮质灰度污染，再从同一CT附近已观测软组织选取小块残差纹理，重叠加权融合到连续低频背景，最后更新局部软组织形变。移动后的骨块灰度不被组织填补覆盖。远离局部影响区的观测CT保持不变。

`tissue_synthesis_mask.nii.gz`标出估计的组织，便于后续使用时区分真实观测与合成填补；它不是移位前无法观测软组织的真实复原。元数据记录donor_patch_count、纹理供体灰度范围和重建方法。

## 分割标签与骨块控制示例

[骨骼、骨块、骨折面及间隙mask说明](OUTPUTS.md)。

![指定骨块平移与旋转](images/fragment_controls.png)

示例脚本：`examples/fragment_control_gallery.py`；四幅图采用同一原生CT、同一骨块分区，只对3号骨块分别施加整数平移、XYZ旋转或组合变换。图中参数来自保存的实际变换，其他骨块保持原位。
