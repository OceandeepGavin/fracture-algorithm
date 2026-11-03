# 完整使用文档 · v0.8.0

外力冲击模拟请看 [冲击动力学接口](IMPACT.md)；下文为灰度分区与手动骨块运动接口。

## 1. 安装和输入

在 [发布页](https://github.com/OceandeepGavin/fracture-algorithm/releases/tag/v0.8.0) 下载 wheel 或源码 ZIP。仓库保持 Private，请登录有访问权限的 GitHub 账号。

安装版：进入下载文件所在目录，运行：

```bash
python -m pip install ./fracture_algorithm-0.8.0-py3-none-any.whl
```

代码版：解压 `fracture-algorithm-0.8.0-source.zip`，进入含 `pyproject.toml` 的目录，运行：

```bash
python -m pip install -e .
python -m unittest discover -s tests
```

需要 Python 3.9+，依赖 NumPy、SciPy、SimpleITK、nibabel，安装时自动安装。CPU 运行，无需 GPU 和训练模型。安装和运行应使用同一个 Python，建议使用 `python -m pip`。

输入为三维 CT 和对应的二值骨 mask：骨为1，其余为0。CT 提供周围组织灰度，不能只传骨 mask。两者必须同形状、同物理网格，默认不做裁剪、缩放、配准或方向重排。默认配方6要求长骨长轴沿原生 Z。

数组使用 **XYZ** 顺序，affine 是索引到 **RAS** 的4×4矩阵。SimpleITK 数组通常为 ZYX，不要未经转换传入数组接口。直接传 NIfTI 文件最简单。输入强度、长度单位沿用原数据，不自动认定为校准 HU 或毫米。

## 2. 文件和数组接口

```python
from fracture_algorithm import simulate_files, save_result

r = simulate_files("ct.nii.gz", "mask.nii.gz", seed=20261029)
save_result(r, "run_001")
print(r["metadata"]["status"])
print(r["metadata"]["actual_fragments"])
print(r["confidence"]["score"])
```

默认 `recipe=6`，输出目录必须不存在。若输出目录已存在，换一个目录名，避免覆盖。相同输入、版本、seed 和参数可复现。

数组接口：

```python
import nibabel as nib
from fracture_algorithm import simulate

ct = nib.load("ct.nii.gz")
mask = nib.load("mask.nii.gz")
# 先确认 ct.affine 和 mask.affine 一致。
r = simulate(ct.get_fdata(dtype="float32"),
             mask.get_fdata(dtype="float32"), ct.affine,
             seed=20261029, recipe=6)
```

输入数组不会被原地修改。多器官标签或概率图需先明确选择目标骨，转成二值 mask。

少数旧数据按索引配对，但标签原点错误地写为0。只有确认该配对关系后，才可给 `simulate_files` 指定 `bind_zero_origin_mask=True`。该选项仍核对形状和线性 affine，只允许已确认的零原点标签绑定，不是自动配准。

## 3. 自己调整错位

[先看参数效果与带编号的骨块图](PARAMETERS.md)。

| 参数 | 范围/类型 | 默认值 | 用途 |
|---|---|---|---|
| `recipe` | `0,1,2,3,5,6` | `6` | 默认局部不规则碎块配方 |
| `seed` | 非负整数 | `0` | 固定随机分区，保持编号可复现 |
| `opening_ratio` | 非负有限数 | `0.35` | 自动目标开口相对骨径的比例 |
| `motion_scale` | 非负有限数 | `1.0` | 自动位移目标倍率 |
| `max_translation_voxels` | 非负有限数 | `6.0` | 每块 XYZ 平移矢量的欧氏长度上限，单位为原 CT 体素 |
| `fragment_rotations_deg` | `{编号: [rx,ry,rz]}` | `None` | 绕各源骨块中心的 XYZ 角度，单位度，可小数、正负 |
| `rotation_centers_xyz` | `{编号: [x,y,z]}` | `None` | 自定义旋转中心，源 CT 体素坐标 |
| `max_rotation_deg` | 非负有限数 | `15.0` | 单轴角度上限，越界时同比缩小 |
| `fragment_shifts_xyz` | `{编号: [dx,dy,dz]}` | `None` | 手动指定整数 XYZ 体素位移目标 |

自定义位移和旋转控制参数用于配方6。X/Y/Z 是数组轴，不直接等于患者左右、前后和上下，物理方向由 affine 的对应列决定。当前支持整数平移及以度为单位的 XYZ 旋转；平移不支持小数体素。

先看编号，再调整：

```python
import numpy as np
from fracture_algorithm import simulate_files

r = simulate_files("ct.nii.gz", "mask.nii.gz", seed=20261029)
ids, counts = np.unique(r["fragment"][r["fragment"] > 0], return_counts=True)
print(dict(zip(ids.tolist(), counts.tolist())))

# 仅当上一步确实有第4块时使用该例；保持 seed 不变。
r = simulate_files(
    "ct.nii.gz", "mask.nii.gz", seed=20261029,
    motion_scale=0,
    max_translation_voxels=3,
    fragment_shifts_xyz={4: [1, 0, 0]},
)
motion = r["trace"]["anatomical_motion"]
print("请求：", motion["requested_shifts_xyz"])
print("实际：", motion["actual_shifts_xyz"])
```

手动骨块在身体包络和幅度限制内时按目标执行；越界目标缩小到可行范围，请以实际位移为准。不存在的骨块编号会报参数错误。未指定的骨块继续自动优化，因此增大开口或倍率不保证最后等比例增大。

`motion_scale=0` 且不传手动向量时，全部骨块不动，保留分区和窄裂缝。传手动向量时，仅手动指定的块按目标移动。`max_translation_voxels=0` 则全部平移为0。

### 旋转与平移组合

```python
r = simulate_files(
    "ct.nii.gz", "mask.nii.gz", seed=20261029, motion_scale=0,
    fragment_shifts_xyz={4: [1, 0, 0]},
    fragment_rotations_deg={4: [0, 10, 0]},
)
print(r["trace"]["fragment_rotation"]["actual_deg"])
```

先绕源骨块中心旋转，再平移。详见 [旋转设置](ROTATION.md)。不设置旋转或角度为0时，保留原整数平移路径；旋转角度不为0时，CT 为三线性采样，标签为最近邻采样，共用同一逆坐标映射，离散化可能改变体素数。

## 4. 输出和评分

`save_result` 写入 `result.npz` 和 `metadata.json`：

```python
import numpy as np
import json

with np.load("run_001/result.npz", allow_pickle=False) as data:
    simulated_ct = data["gray"]
    fragment_labels = data["fragment"]
    affine = data["affine"]
with open("run_001/metadata.json", encoding="utf-8") as file:
    info = json.load(file)
print(info["confidence"]["score"])
```

| 字段 | 含义 |
|---|---|
| `gray` | 完整模拟 CT；含组织形变及明确标记的修复灰度 |
| `bone` / `fragment` | 骨占据 mask / 碎块组标签，0为背景 |
| `gap` / `fracture_surface` | 几何间隙代理 / 输出骨上的断口面 |
| `vacancy` | 原骨占据被移走后的空区，不等同于纯断口 gap |
| `collision_mask` | 碎块重叠区域，重叠时后写碎块覆盖 |
| `affine` | 输出网格到 RAS 的变换 |
| `body_mask` | 推定身体包络，默认配方6提供 |
| `inpainted_region_mask` | 局部估计填充区域 |
| `soft_tissue_warp_mask` | 周围组织形变区域 |
| `soft_tissue_displacement_xyz` | XYZ 体素位移场，回采样为 `x-u(x)` |
| `source_fov_mask` | 原 CT 的观察视野 |
| `image_confidence` | 逐体素相对图像支持程度，不是校准概率 |
| `confidence` / `trace` / `metadata` / `qc` | 几何评分、变换、来源、算法版本及体素计数 |

部分组织字段仅在对应配方成功生成时存在，通用程序可用 `r.get("body_mask")` 等读取。默认配方6保持原 CT 网格；基线配方可能补边，返回 affine 会随之修正。

`confidence.score` 是0–1的启发式几何质量分，由生成状态、骨量覆盖、非重叠、分离程度、连通程度、断口是否形成六项相乘得到。它不是临床成功概率或图像真实度概率，紧邻碎块会因接触项得到较低分。算法不按分数拒绝候选，由调用方决定如何使用。

没有生成出骨折时，返回原始几何、`metadata.status="no_fracture_generated"`、评分0及原因，不能把它当成功模拟。文件打不开、非二值 mask、网格不匹配、无效参数等接口错误仍抛异常。

### 导出 NIfTI

```python
import nibabel as nib

nib.save(nib.Nifti1Image(r["gray"].astype("float32"), r["affine"]), "simulated_ct.nii.gz")
nib.save(nib.Nifti1Image(r["fragment"].astype("int16"), r["affine"]), "fragments.nii.gz")
nib.save(nib.Nifti1Image(r["gap"].astype("uint8"), r["affine"]), "gap.nii.gz")
```

查看图像应打开 `gray` 或 `simulated_ct.nii.gz`；`fragment` 只是标签。两者都使用返回的 affine。

## 5. 命令行

安装包并获取源码中的示例后：

```bash
python examples/local_few.py --ct ct.nii.gz --mask mask.nii.gz --output run_001 --seed 20261029 --opening-ratio 0.25 --motion-scale 0.6 --max-translation-voxels 3
```

手动位移保存为 `shifts.json`：

```json
{"4": [1, 0, 0]}
```

```bash
python examples/local_few.py --ct ct.nii.gz --mask mask.nii.gz --output run_002 --motion-scale 0 --fragment-shifts-file shifts.json
```

命令行示例会创建与 Python 接口相同的 NPZ 和 JSON。已确认零原点标签配对时可加 `--bind-zero-origin-mask`。

旋转可另存为 `rotations.json`：

```json
{"4": [0, 15, 0]}
```

```bash
python examples/local_few.py --ct ct.nii.gz --mask mask.nii.gz --output run_rotated --motion-scale 0 --fragment-rotations-file rotations.json --max-rotation-deg 15
```

自定义中心 JSON 使用 `--rotation-centers-file centers.json`，格式为 `{编号:[x,y,z]}`。

## 6. 查看结果和排错

- GitHub 不直接运行 HTML。在线请看 README 图片；下载代码后可在浏览器打开 `docs/index.html`。
- 目录存在时换一个输出名；找不到 Python 包时确认安装和运行用了同一解释器。
- 无骨折时看 `metadata.status`、`confidence.messages`，不要只看 `fragment` 是否有标签。
- 原数据不自动按 HU 或毫米校准。默认配方依赖长轴方向、骨 mask 和源分水岭形态，实际数量不保证固定。
- 身体包络从 CT 推定，不是人工确认的皮肤分割。修复区为估计灰度，未模拟真实出血或肿胀。
