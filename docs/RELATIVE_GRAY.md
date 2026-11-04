# 灰度驱动的相对密度冲击模式

> **状态：仍在优化，实验性外力接口。** 灰度与材料参数映射、碎裂形态和 CT 图像重建仍在优化。当前推荐使用[非力学形态模拟接口](CLINICAL_MORPHOLOGY.md)。

`fracture_algorithm.image_impact` 直接使用同一扫描中原始灰度的相对高低。原 CT 灰度保留，另外生成相对矿化程度场 q。输入应保留灰度的单调关系，避免使用已截断的截图或窗宽窗位后图像。

## 材料与采样

在骨区域内做归一化高斯平滑（默认 sigma=0.7 个原体素），用第2/98百分位作为相对范围：q=clip[(gray_smooth-low)/(high-low),0,1]。任意正比例灰度缩放和整体偏移不会改变 q。平坦灰度返回 q=0.5 和 flat_contrast 标记，继续计算。

默认参数为可配置的试验映射：

- E=0.1 GPa + 17.9 GPa × q²。
- 拉伸连接断裂阈值=0.006 + 0.004 × q。
- 压缩连接断裂阈值=0.03 + 0.02 × q。

因此图像中的致密部位同时具有较高的刚度与相对失效阈值。失效阈值关系是本实现的建模选择，不能由灰度正相关直接推出定量组织强度。惯性质量密度独立配置。q 是扫描内相对代理，未赋予绝对 BMD 单位；跨扫描强度预测仍需统一材料标定。

每个占据的粗采样单元保留一个积分点，使用固定种子在原图中非规则分布；积分点留在对应骨/组织类别内，体积仍为所属单元体积。相同 seed 可复现。单元内多数分类、有限积分间距与非局部 horizon 仍是分辨率近似，非规则采样不等于已经取得裂纹收敛。

## 图像边界和运动

存活力学连接决定最终骨块 ID。每个计算骨块在原骨图像中保留种子，用26邻域、真实体素间距和灰度相关代价做多源测地传播：高密度区域内传播代价较低，分区交界可落到较低密度区域。所有计算骨块和所有原骨体素保留，不按大小合并或删除。

该步骤细化的是原图上的骨块边界，不回写或替代求解器的连接断裂。位移仅由对应计算骨块的材料点插值，骨块之间不平均运动；软组织单独插值。CT 使用同一套边界与位移进行前向材料运输，返回覆盖、重叠与越界权重。没有额外开缝或人为爆炸图。

## 调用

```python
from fracture_algorithm.image_impact import (
    RelativeDensityMaterial, model_from_relative_ct, render_image_guided_ct,
)
from fracture_algorithm.impact import Material, SphereImpactor, ImpactConfig, simulate_impact, save_impact_result

model = model_from_relative_ct(gray_xyz, bone_mask, body_mask, affine,
    header_unit_to_m=0.001,  # 已确认 affine 单位为 mm 时
    bone_material=RelativeDensityMaterial(),
    tissue_material=Material(2e5, 0.45, 1000, 0.6),
    stride=4, jitter=0.23, seed=20261103, fixed_mask=support_mask)

impactor = SphereImpactor(0.2, 0.003, center_m, velocity_m_s, 2e8)
result = simulate_impact(model, [impactor], ImpactConfig(0.0014, dt_scale=0.6))
ct = render_image_guided_ct(model, result)
save_impact_result(model, result, 'output/new_relative_case', air_gray=0)
```

`save_impact_result` 自动保存相对密度场、采样坐标、逐点 E 和拉伸/压缩阈值，并对该模式使用灰度引导 CT 重建。三维骨面可以使用 `image_guided_source_fields` 返回的 `source_fragment_ids` 和计算位移，与 CT 共用同一分区。

依据：[CT 局部材料赋值研究](https://pubmed.ncbi.nlm.nih.gov/10223642/)、[非规则近场动力学离散与裂纹网格偏置](https://www.sciencedirect.com/science/article/pii/S0045782518305553)。上述默认相对失效映射和图像测地重建是本实现的具体选择，不是引用文献已经标定的骨折预测公式。

## 真实 CT 试算

F_110_1 原始 CT（64×64×128），同一0.2 kg/8 m/s/R3mm侧向冲击、两端固定、1.4 ms。力学采样间距1.336×1.336×1.6 mm，显示使用原体素0.334×0.334×0.4 mm。物理尺度按该文件 NIfTI mm 头解释，原始预处理尺度尚未独立核实。

![真实CT相对灰度模式](images/femur_relative_gray.png)

新计算的能量收支最大残差0.107%，动量残差约7.3×10⁻¹⁵。沿原4体素采样平面的原图分区边界比例96.1%→56.5%；该数值只衡量旧网格对齐，不是骨折准确率。原计算263分量，新计算291分量，两者均为3个主要骨块；新结果有283个单材料点分量，细碎裂问题仍在。所有291个计算分量和79958个原骨体素保留，未按大小合并或删除。

45项整包测试通过，包括相对灰度正比例/偏移不变性、单调材料场、采样复现、力守恒、弱灰度带响应、种子/小分量保留、原CT零运动一致性以及材料场保存与自动灰度CT重建。
