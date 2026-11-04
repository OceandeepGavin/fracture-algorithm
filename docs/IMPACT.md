# 外力驱动的冲击骨折模拟

> **状态：仍在优化，实验性接口。** 材料参数、碎裂形态与 CT 图像重建正在持续优化。当前推荐使用已发布的[非力学形态模拟接口](CLINICAL_MORPHOLOGY.md)。

输入质量、速度、冲击体半径和接触起始位置，求解接触力、骨与组织的瞬态运动、材料损伤、连接断裂及碎块运动。新增接口与原来的灰度分区接口分别调用。

## 安装与运行

```bash
pip install fracture_algorithm-0.8.0-py3-none-any.whl
# 可选加速，使用相同力学方程
pip install numba
# 示例图片额外需要 Pillow
pip install pillow
python examples/impact_demo.py --output demo_results/my_impact --speeds 2 5 8
```

示例是程序生成的三维骨管与周围组织，固定两端、横向冲击。相同质量和材料参数下改变速度；接触力、损伤和碎块由计算产生。CT 图、动力学数组和参数均保存。示例材料参数用于展示计算流程，应使用实验数据标定用于具体骨骼的参数。

NIfTI 文件调用（JSON 必须按当前 CT 修改标定、单位和球心位置）：

```bash
python -m fracture_algorithm.impact_cli --ct ct.nii.gz --bone-mask bone.nii.gz --body-mask body.nii.gz --fixed-mask supports.nii.gz --settings examples/impact_settings.json --output output/new_case
```

掩膜与 CT 必须在同一物理网格。源文件 SHA256 保存到元数据。JSON 中的球心坐标是物理坐标，不能直接填体素索引。

## 数组接口

```python
import numpy as np
from fracture_algorithm.impact import (
    Material, DensityMaterial, SphereImpactor, ImpactConfig,
    model_from_ct, simulate_impact, save_impact_result,
)

# gray_xyz、bone_mask、body_mask 已配准，affine 将 XYZ 索引映射到物理坐标。
# 以下数值是参数填写示例；应替换为该扫描及材料的标定。
bone = DensityMaterial(
    hu_to_density_slope=0.001, hu_to_density_intercept=0.0,
    modulus_coefficient_pa=6e9, modulus_exponent=2.0,
    mass_density_kg_m3=1800, critical_stretch=0.012, poisson=0.3,
    gray_to_hu_scale=1.0, gray_to_hu_offset=0.0,
)
tissue = Material(young_pa=2e5, poisson=0.45,
    mass_density_kg_m3=1000, critical_stretch=0.6)

model = model_from_ct(gray_xyz, bone_mask, body_mask, affine,
    header_unit_to_m=0.001,  # 仅当已确认 affine 的单位是 mm
    bone_material=bone, tissue_material=tissue,
    stride=2, fixed_mask=support_mask)

# 质量 kg；半径和球心 m；初速度 m/s；接触罚刚度 N/m。
# 球心应位于目标外侧；方向由速度向量控制。
impactor = SphereImpactor(mass_kg=0.1, radius_m=0.006,
    center_m=[-0.020, 0, 0], velocity_m_s=[5, 0, 0],
    contact_stiffness_n_m=2e8)
result = simulate_impact(model, [impactor],
    ImpactConfig(duration_s=0.0016, record_every=100,
                 interface_critical_stretch=0.25))
save_impact_result(model, result, 'output/new_case', air_gray=-1000)
```

需要指定身体/软组织 mask 和支撑 mask。可用空支撑表示自由运动，支撑直接影响弯曲和断裂。多个冲击体可传列表；目前冲击体为无摩擦刚性球，仅处理球与材料点接触，未实现球与球之间的碰撞。球面法向接触无需球的转动自由度；碎块有自然的平移和转动。

源 CT 若为偏移/归一化灰度，要先提供真实的灰度到 HU 转换；再提供扫描校准的 HU→密度映射。`modulus_coefficient_pa` 对应密度单位 g/cm³。矿物/灰分/表观密度必须与所采用的模量公式一致，不能混用。惯性质量密度独立指定。当前断裂参数是临界拉伸伸长率与可选的压缩断裂阈值，不由 HU 自动获得。支持逐点密度对应的 E；其他参数在同一材料内恒定。需要其他映射时可直接构造 `ParticleModel`。

`stride` 是实际力学分辨率：每个块按占据体积生成一个代表点，材料取多数，薄骨可能被丢失，必须检查 `material_ids` 和采样体积。horizon 为最大轴向采样间距的 `horizon_ratio` 倍（默认 3.01）。当前未实现表面/界面专项校正；比较结果应进行采样间距与 horizon 的收敛研究。

## 输出

| 文件/字段 | 内容 |
| --- | --- |
| `dynamics.npz` | 原始点、质量、模量、支撑、连接、完整采样轨迹与最终状态 |
| `position_m` / `velocity_m_s` | 最终材料点位置/速度 |
| `alive_bonds` / `damage` | 不可逆连接状态、断开连接比例 |
| `fragment_ids` | 存活骨连接的连通分量，包含所有小碎片 |
| `fragment_kinematics` | 每块质量、质心、速度、角速度、旋转矩阵、刚体拟合残差 |
| `reference_virial_stress_pa` | 弹性内力的参考体积 virial 应力张量，未混入接触/黏性应力 |
| `history.contact_force_n` | 每个冲击体的反力向量，单位 N |
| `history` 的能量字段 | 动能、弹性能、接触势能、断裂耗散、黏性耗散，单位 J |
| `diagnostics` | 能量残差、动量残差、支撑冲量、穿透量、步长与损伤数量 |
| `confidence` | 基于数值一致性的评分，未标定为骨折预测概率 |
| `ct.npz` | 根据实际材料位移运输的 CT、骨 mask、碎块 ID、损伤、覆盖/重叠权重、affine |
| `metadata.json` | 材料、标定、接触、积分参数和诊断，可复现本次运行 |

不按评分筛掉结果。输入单位、标定或积分出现非法/非有限值时会报出具体错误。输出目录必须是新目录，避免覆盖已有计算。

CT 采用材料运输与三线性前向投影，不补画骨裂。低采样分辨率会产生块状位移、空洞或灰度混合；`coverage`、`overlap_weight` 和越界运输量均返回。保持源 FOV，移出 FOV 的部分不强行缩回。

## 当前本构和数值验证

采用三维普通状态型近场动力学 LPS，可分别设置 E 与泊松比（当前能量实现限制 0.25–0.49），用显式 Verlet 求解惯性与接触。材料是各向同性弹性加伸长断裂，软组织参与同一动力学方程，可配置轴向连接黏性；尚未包含骨各向异性、应变率相关塑性、真实组织超弹性与筋膜滑移。临界伸长需要随材料和非局部长度标定。球接触和碎块短程接触均为罚接触，需要检查穿透与接触刚度收敛。

已建立力—能量梯度、刚体旋转客观性、体积模量、动量/角动量、支撑冲量、软组织传力、不可逆损伤、动态新接触和 CT 坐标/灰度运输测试。机械方程和可配置实验标定是两件具体工作；患者级预测还需要匹配冲击实验和网格/horizon 收敛验证。详见 [模型方程](IMPACT_DESIGN.md)。

参考：[Sandia/LAMMPS 近场动力学及时间积分](https://docs.lammps.org/Howto_peri.html)、[MOOSE 近场材料模型](https://mooseframework.inl.gov/modules/peridynamics/PeridynamicModels.html)。本包自行实现上述方程，不依赖这两个求解器。

## 已运行的参数结果

固定质量 0.1 kg、球半径 6 mm、相同支撑与材料，速度分别为 2/5/8 m/s，运行 1.6 ms。能量收支最大残差分别为 0.036%/0.031%/0.017%，接触穿透分别为采样间距的 1.99%/3.60%/4.50%。该组是完整骨段到局部损伤，尚未形成宏观分离骨段。原始指标见 [impact_summary.json](../demo_results/impact_summary.json)，复现时指定 `--dt-scale 0.6`。

![实际接触力和能量收支](images/impact_force_energy.png)

原冲击模式的17项测试与新增灰度模式测试均通过，整包共45项测试；包含冲击直接产生分离碎块的动态算例和安装包 NIfTI CLI 实测。黏性用精确轴向连接耗散步与弹性 Verlet 对称组合，耗散直接计入能量收支。
