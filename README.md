# Fracture Algorithm · v0.5.0

输入 **CT 和对应的二值骨 mask**，输出带周围组织灰度的模拟 CT、局部不规则碎块、断口间隙和评分。CPU 运行，不需要训练模型。默认两端主骨段＋局部碎块，位移约束在原视野与推定身体包络内，邻近软组织随动。

## 下载安装版或代码版

打开 [v0.5.0 发布页](https://github.com/OceandeepGavin/fracture-algorithm/releases/tag/v0.5.0)。仓库为 **Private**，请登录有访问权限的 GitHub 账号。

| 版本 | 下载文件 | 用途 |
|---|---|---|
| 安装版 | `fracture_algorithm-0.5.0-py3-none-any.whl` | 安装后直接调用 |
| 代码版 | `fracture-algorithm-0.5.0-source.zip` | 查看、修改算法和运行示例 |

Python 3.9+，依赖 NumPy、SciPy、SimpleITK、nibabel，安装时自动安装。

**安装版**：下载 wheel，在该文件所在目录运行：

```bash
python -m pip install ./fracture_algorithm-0.5.0-py3-none-any.whl
```

**代码版**：解压 ZIP，进入含 `pyproject.toml` 的目录运行：

```bash
python -m pip install -e .
python -m unittest discover -s tests
```

## 最短调用

```python
from fracture_algorithm import simulate_files, save_result

result = simulate_files("ct.nii.gz", "bone_mask.nii.gz", seed=20261029)
save_result(result, "output_001")
print(result["metadata"]["status"])
print(result["metadata"]["actual_fragments"])
print(result["confidence"]["score"])
```

CT 和 mask 必须同尺寸、同空间坐标；mask 为0/1。默认 `recipe=6`，要求长骨长轴沿原生 Z。输出目录必须不存在，以免覆盖。

## 自己调整错位

```python
result = simulate_files(
    "ct.nii.gz", "bone_mask.nii.gz", seed=20261029,
    opening_ratio=0.25,
    motion_scale=0.6,
    max_translation_voxels=3,
    fragment_shifts_xyz={4: [1, 0, 0]},
)
print(result["trace"]["anatomical_motion"]["actual_shifts_xyz"])
```

| 参数 | 默认值 | 用途 |
|---|---:|---|
| `seed` | `0` | 固定种子可复现分区和编号 |
| `opening_ratio` | `0.35` | 自动开口目标相对骨径的比例 |
| `motion_scale` | `1.0` | 自动位移倍率；0表示未手动指定的骨块不动 |
| `max_translation_voxels` | `6.0` | 每块平移矢量最大长度，单位为原 CT 体素 |
| `fragment_shifts_xyz` | `None` | 指定骨块的整数 XYZ 位移目标 |

手动设置前先查看 `fragment` 中实际存在的编号，并保持 seed 不变。越界目标会缩小，trace 同时记录请求值和实际值；自动优化及体素取整也可能使实际幅度不等比例变化。当前开放平移和开口，尚未支持旋转角度。详见 [完整使用文档](docs/USAGE.md)。

## 输出与查看

`output_001/result.npz` 包含模拟 CT、碎块、间隙、affine 等数组；`metadata.json` 包含评分、参数、来源哈希和实际变换。

```python
import numpy as np
with np.load("output_001/result.npz", allow_pickle=False) as data:
    ct = data["gray"]          # 模拟 CT，有周围组织灰度
    labels = data["fragment"]  # 标签，0为背景
    affine = data["affine"]
```

未受影响的组织保留原灰度；骨块携带原 CT 样本；局部组织形变和修复是估计灰度，分别用 mask 标记。整体几何分和逐体素 `image_confidence` 都不是校准概率，算法不根据分数拒绝候选，由调用方决定如何使用。

## 参数效果示例

固定同一输入、seed=20261029、recipe=6 和 opening_ratio=0.35，对比四种设置。第一列是输入 CT，其余列使用相同切面、显示窗口和放大区域。

| 设置 | motion_scale | max_translation_voxels | 手动位移 |
|---|---:|---:|---|
| 骨块保持原位，保留裂缝 | 0 | 6 | 无 |
| 小幅自动错位 | 0.5 | 2 | 无 |
| 自动错位 | 1 | 6 | 无 |
| 仅移动第4块 | 0 | 3 | `{4: [1, 0, 0]}` |

![Femur parameter settings](docs/images/femur_parameters.png)

![Tibia parameter settings](docs/images/tibia_parameters.png)

每张图显示冠状 CT、矢状 CT 和断口局部放大。图头同时列出参数和实际位移，最大位移上限不代表一定达到该幅度。[详细参数与测量](docs/PARAMETERS.md)。

## 单独移动哪一块

看 `fragment` 标签图中的整数编号。下图明确标出1–6号，第4块就是 `fragment_shifts_xyz={4: [1, 0, 0]}` 中的4。设置 `motion_scale=0` 可让未手动指定的骨块不动。

![Femur fragment numbers](docs/images/femur_fragment_ids.png)

同一病例、seed 和配方下编号可复现；换病例或 seed 后重新查看编号。[胫骨编号图](docs/images/tibia_fragment_ids.png)。

## 文档与示例

- [完整使用文档](docs/USAGE.md)：输入、安装、参数、手动编号、输出、评分、NIfTI 导出及常见问题。
- [算法说明](docs/ALGORITHM.md)：分块、位移、周围组织处理和评分定义。
- [参数效果与编号说明](docs/PARAMETERS.md)：参数表、实际位移和同一病例的可复现设置。
- [命令行示例](examples/local_few.py)：支持开口、位移倍率、上限及手动位移 JSON 文件。
- [人工 phantom 示例](examples/synthetic_demo.py)：无需外部 CT，演示基线配方，不作为局部碎块效果展示。
- [静态结果页](docs/index.html)：下载后用浏览器打开；GitHub 网页内直接查看 README 图片。

真实 CT 体数据未随仓库上传。默认模拟方法、安装包及可调参数接口均为 v0.5.0。
