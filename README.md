# Fracture Algorithm

独立 CPU 骨折模拟接口，默认使用**两端主骨段＋局部不规则碎块**。同时输出完整 CT 灰度、碎块标签、断口间隙和 0–1 几何质量评分。未受影响的组织保留原灰度；邻近组织连续形变，骨块 CT 与标签使用相同位移。

## 当前 CT 结果：原始、旧版、新版及标签

![Femur CT before and after](docs/images/F_110_1_anatomical_ct.png)

![Tibia CT before and after](docs/images/F_T_138_1_anatomical_ct.png)

每行从左到右为原始 CT、旧版过度移位的结果、新版结果和标签叠加。上下为两个正交切面。两例保留6/7组碎块，骨块均在由 CT 推定的身体包络内，输出网格与原 CT 一致。完整测量见 `demo_results/anatomical_ct_metrics.json`。

新版的位移由组织可用空间限制，皮肤边缘固定，骨周围组织随骨块做平滑形变。沿原始分水岭保留窄裂缝，移走区域用局部三维调和插值修复。不再拉长边缘切片或最近邻盖章。

[打开静态对照页面](docs/index.html)

<details><summary>早期纯骨几何参考</summary>

![Historical femur local fragments](docs/images/F_110_1_local_few.png)

![Historical tibia local fragments](docs/images/F_T_138_1_local_few.png)

</details>

## 安装版

```bash
pip install wheels/fracture_algorithm-0.5.0-py3-none-any.whl
```

## 代码版

```bash
pip install -e .
python -m unittest discover -s tests
python examples/local_few.py --ct ct.nii.gz --mask mask.nii.gz --output output
```

`src/fracture_algorithm/` 为独立源码。`demo_results/` 的人工 phantom 输出可无需外部 CT 查看；真实 CT 体数据不随仓库上传。`examples/synthetic_demo.py` 保留基线配方的最小运行示例，不作为局部碎块效果展示。

# 骨折模拟算法接口 v0.5.0

独立 Python 包，CPU 运行，依赖 NumPy、SciPy、SimpleITK、nibabel。无需 TRWM 工程、训练模型、服务器或原数据目录。包内包含当前生成器及原始 BDRD 函数快照，运行时核对 SHA256。

安装：

```bash
pip install /path/to/fracture_algorithm
```

文件调用：

```python
from fracture_algorithm import simulate_files, save_result

result = simulate_files("ct.nii.gz", "bone_mask.nii.gz", seed=42, recipe=6)
score = result["confidence"]["score"]  # 0–1，由调用方决定怎么使用
save_result(result, "new_output_directory")
```

数组调用：

```python
from fracture_algorithm import simulate
result = simulate(ct_xyz, bone_mask_xyz, affine_ras, seed=42, recipe=0)
```

数组必须是 XYZ 顺序；mask 必须为二值，且与 CT 同形状、同坐标网格。affine 为体素索引到 RAS 坐标的 4×4 矩阵。不支持剪切网格。原 CT、mask 不修改。

`simulate_files` 默认严格核对 CT/mask affine。对于已经确认按索引配对、但标签原点错误地写成零的旧数据，可显式指定 `bind_zero_origin_mask=True`；该选项不进行重采样或自动配准。

默认配方 6：原 BDRD 分水岭区域合并为两个主骨段＋4–5个局部碎块，seed 和 opening_ratio 控制具体实现与开口。保留不规则断口，避免把中间骨段做成薄圆盘。输入长轴应沿原生 Z；更换输入可能无法找到足够局部区域，此时返回 score=0 的未生成状态。

其他配方：0/1/2/3 复用原 BDRD 分水岭区域合并，预期块数分别为 2/3/4/6，实际数量取决于分区结果；5 复用现有交叉楔形断裂实现。5 可能清理源 mask 的孤立小连通域，移除数量记录在 `trace.removed_isolated_source_voxels`。每次返回候选及评分，不按几何质量拒绝输出。有重叠时采用后写碎块覆盖，并用 collision_mask 保留重叠区域；评分降低。无法生成断裂时返回原始几何、score=0、status=no_fracture_generated。更改种子可获得不同实现。

返回字段：

| 字段 | 含义 |
|---|---|
| gray | 模拟后的 CT，保留原 float32 强度样本，不归一化 |
| bone / fragment | 骨占据 mask / 碎块实例标签 |
| gap / fracture_surface | 几何断口间隙代理 / 断口面 |
| vacancy | 源骨占据被移走后留下的空区，与 gap 分开 |
| affine | 输出 XYZ 网格的 RAS affine，包含补边位移修正 |
| qc / trace / metadata | 碰撞、裁切、26 接触检查、变换、实际块数、算法哈希 |

默认配方6保留原 CT 网格与身体包络，不把骨块移出观察到的身体区域。移动后的小空区用局部调和插值修复，周围组织采用皮肤边缘固定的平滑位移场；修复和变形范围单独输出。其他基线配方如需要补边，未知视野使用常量背景并把图像置信度标为0，不复制边缘切片。gap 由原成对断口面随变换分离后的空格点估计，不是未来愈合域。

`save_result` 创建新目录，写入 `result.npz` 和 `metadata.json`，拒绝覆盖。NPZ 包含全部数组，可用 `numpy.load(..., allow_pickle=False)` 读取。JSON 保留输入文件与算法 SHA、seed、recipe、QC。强度单位、长度单位沿用输入，算法不把它们自动认定为校准 HU 或毫米。

## 置信度接口

`result["confidence"]["score"]` 是 0–1 的启发式几何质量分，不是经过统计校准的成功概率或临床真实性概率。算法不设置接收阈值，调用方自行决定用途。

`confidence.components` 分别记录生成状态、骨量覆盖、非重叠比例、分离程度、连通程度、断口间隙是否形成，总分为这些分量的乘积；`confidence.messages` 记录无法生成断裂或无法提取 gap 的原因。评分公式版本为 `geometric_quality_product_v1`。

输入文件打不开、数组维度或 affine 无效等接口参数错误仍抛出异常；几何质量低则返回结果与低分。包内 SHA 是版本完整性校验，不作为模拟结果筛选。

## 图像与身体包络字段

- `body_mask`：从原生 CT 自动推定的身体包络，算法定位信息，不是人工确认的皮肤分割。
- `inpainted_region_mask`：骨移走后估计填充的区域。
- `soft_tissue_warp_mask` / `soft_tissue_displacement_xyz`：局部软组织变形范围及位移场，单位为 XYZ 体素，回采样采用 x-u(x)。
- `image_confidence`：逐体素的相对图像支持程度，修复区域较低；不是校准概率。
- `trace.cut_interface_voxels`：为窄裂缝移除的源骨体素数。两例约1.5–1.9%，不宣称骨量完全不变。
- `trace.ct_reconstruction.soft_tissue_motion`：记录变形场 Jacobian 和幅度；两例未见折叠。

几何评分仍如实反映碎块接触及连通问题。新版不会为了让评分变高而大幅拉开骨块，也不以评分门槛拒绝候选。部分组织是插值估计，未模拟真实创伤的出血、肿胀等生物变化。

## 自己调整错位（配方6）

```python
result = simulate_files(
    "ct.nii.gz", "mask.nii.gz", seed=20261029,
    opening_ratio=0.25,          # 自动开口相对骨径的比例
    motion_scale=0.6,            # 自动位移的总体倍率；0表示自动骨块保持原位
    max_translation_voxels=3,    # 每块平移矢量的最大体素长度
    fragment_shifts_xyz={4: [1, 0, 0]},  # 可选：手动指定第4块位移
)
print(result["trace"]["anatomical_motion"]["requested_shifts_xyz"])
print(result["trace"]["anatomical_motion"]["actual_shifts_xyz"])
```

手动向量以原始 CT 的 XYZ 整数体素为单位，与解剖左右方向的对应由 affine 决定。手动指定的骨块在身体包络和最大幅度范围内时按该位移执行；越界请求会缩小到可行范围，并同时保留请求值/实际值。未手动指定的骨块仍由算法决定。先用固定 seed 生成一次即可查看 `fragment` 中的编号；后续保持该 seed 调整位移。

`motion_scale=0` 且不传手动向量时，所有骨块保持原位，保留分区和窄裂缝。当前接口控制平移与开口，不支持单块旋转角度。
