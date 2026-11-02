# 按骨块设置旋转 · v0.6.0

## 最短调用

```python
from fracture_algorithm import simulate_files, save_result

r = simulate_files(
    "ct.nii.gz", "mask.nii.gz",
    seed=20261029,
    motion_scale=0,
    fragment_rotations_deg={4: [0, 15, 0]},
    max_rotation_deg=15,
)
save_result(r, "rotate_4_y15")
print(r["trace"]["fragment_rotation"]["requested_deg"])
print(r["trace"]["fragment_rotation"]["actual_deg"])
```

第4块绕源骨块自身中心、CT原生Y物理轴旋转15度，自动平移关闭。其余块旋转为0。编号必须在该输入、seed和配方下存在，先用输出 `fragment` 查看编号。

## 参数

| 参数 | 默认值 | 含义 |
|---|---|---|
| `fragment_rotations_deg` | `None` | `{编号:[rx,ry,rz]}`，单位度，可正可负、可小数 |
| `rotation_centers_xyz` | `None` | 可选 `{编号:[x,y,z]}`，源CT体素坐标，可小数 |
| `max_rotation_deg` | `15.0` | 单轴角度上限；0禁用旋转 |

默认中心是源骨块体素的物理质心，不是整根骨的中心。自定义中心必须对应同一编号的旋转请求。设置多个编号可独立旋转多个骨块。

旋转轴沿原CT的正交物理网格轴，按 X、Y、Z 顺序作用，矩阵为 `Rz @ Ry @ Rx`；随后施加平移。它不是固定RAS全局轴旋转，CT各轴的空间方向由 affine 决定。间距不等的体素按实际间距计算物理旋转，不能把像素长宽当作相同。

当任一请求角度超过上限，三个角度会同比缩小；若旋转后超出原CT视野或推定身体包络，会进一步同比缩小到可行范围。实际角度必须读取 trace，不能只看请求值。该过程不按质量分筛掉结果，碰撞、接触和体素量变化仍如实计入评分。

## 平移与旋转组合

```python
r = simulate_files(
    "ct.nii.gz", "mask.nii.gz", seed=20261029,
    motion_scale=0,
    max_translation_voxels=3,
    fragment_shifts_xyz={4: [1, 0, 0]},
    fragment_rotations_deg={4: [0, 10, 0]},
)
```

`motion_scale=0` 仅关闭未手动指定骨块的自动平移，不会关闭显式旋转。上例先绕4号块中心转10度，再沿原CT的X轴平移1个体素；组合仍受身体包络限制。

如要指定其他中心：

```python
import numpy as np

reference = simulate_files("ct.nii.gz", "mask.nii.gz", seed=20261029, motion_scale=0)
center = np.argwhere(reference["fragment"] == 4).mean(axis=0).tolist()
r = simulate_files(
    "ct.nii.gz", "mask.nii.gz", seed=20261029, motion_scale=0,
    fragment_rotations_deg={4: [0, 10, 0]},
    rotation_centers_xyz={4: center},
)
```

也可用自己在原 CT 中选择的点替代 `center`。它是源 CT 坐标，不是模拟结果中的新位置。

## 图像、标签与周围组织

CT 与标签共用同一个完整逆刚体变换。CT采用三线性插值，标签采用最近邻插值，标签编号不会被插值成小数。旋转产生重新采样，因此灰度不再宣称逐样本不变，体素数量也可能略有变化；源/重新栅格化/最终可见体素量写入 `trace.rotation_rasterization_counts`。

断口面和间隙用各骨块的完整刚体矩阵传递，不再只加平移向量。邻近软组织的平滑场也使用完整逆刚体映射；即使平移全为0，旋转仍会带动周围组织。皮肤边缘固定，修复和形变区域单独输出。

没有旋转请求、角度全为0或 `max_rotation_deg=0` 时，保留原整数平移路径。需要旋转时，可读取：

```python
transform = r["trace"]["rigid_fragment_transforms"]["4"]
print(transform["center_xyz"])
print(transform["actual_rotation_deg"])
print(transform["source_to_target_voxel"])
print(transform["target_to_source_voxel"])
print(transform["source_to_target_ras"])
```

完整矩阵记录仅在进入旋转采样路径时存在，通用程序可先用 `.get("rigid_fragment_transforms")` 判断。

## 角度效果

同一病例、同一分区和 seed，全部平移为0，仅改变4号块的Y角度。图中标出请求角度和实际角度，粉色标出4号块。

![Femur rotation settings](images/femur_rotations.png)

![Tibia rotation settings](images/tibia_rotations.png)

两组示例实际均执行了 `0°、+8°、+15°、−15°`。全部骨块位于推定身体包络内，软组织变形场的最小 Jacobian 为正。参数和评分见 `demo_results/femur_rotations.json` 与 `demo_results/tibia_rotations.json`。

绘图脚本额外需要 Pillow：

```bash
python -m pip install pillow
python examples/rotation_gallery.py --ct ct.nii.gz --mask mask.nii.gz --output angle_figures --fragment-id 4 --seed 20261029
```

## 命令行

将角度保存为 `rotations.json`：

```json
{"4": [0, 15, 0]}
```

```bash
python examples/local_few.py --ct ct.nii.gz --mask mask.nii.gz --output rotated_result --motion-scale 0 --fragment-rotations-file rotations.json --max-rotation-deg 15
```

自定义中心文件使用 `--rotation-centers-file centers.json`，格式同样为 `{编号:[x,y,z]}`。安装和基础输入要求见 [USAGE.md](USAGE.md)。
