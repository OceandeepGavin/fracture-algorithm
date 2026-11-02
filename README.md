# Fracture Algorithm

独立 CPU 骨折模拟接口，默认使用**两端主骨段＋局部不规则碎块**。同时输出完整 CT 灰度、碎块标签、断口间隙和 0–1 几何质量评分。周围组织灰度保留，CT 与标签使用相同整数位移。

## 用户确认的形态参考

![Femur: two main ends plus four local pieces](docs/images/F_110_1_local_few.png)

![Tibia: two main ends plus five local pieces](docs/images/F_T_138_1_local_few.png)

以上是经典 local-few 版本的原始展示（原骨、实际分块、移位结果及局部放大）。该版本的分区/开口策略已接入默认 recipe=6。下方是当前 API 从原生 CT 重新生成的完整灰度图，具体标签边界不宣称与历史缓存逐体素相同。

## 当前 API：含周围组织的 CT

![Native CT femur simulation](docs/images/F_110_1_native_ct.png)

![Native CT tibia simulation](docs/images/F_T_138_1_native_ct.png)

每行左为原始 CT，中为模拟 CT，右为 CT 上的碎块标签叠加；上下为同一网格的两个正交切面。股骨生成2＋4块，胫骨生成2＋5块。实例参数、评分及灰度回放测量见 `demo_results/local_few_ct_metrics.json`。

[打开完整静态结果页](docs/index.html)

## 安装版

```bash
pip install wheels/fracture_algorithm-0.3.0-py3-none-any.whl
```

## 代码版

```bash
pip install -e .
python -m unittest discover -s tests
python examples/local_few.py --ct ct.nii.gz --mask mask.nii.gz --output output
```

`src/fracture_algorithm/` 为独立源码。`demo_results/` 的人工 phantom 输出可无需外部 CT 查看；真实 CT 体数据不随仓库上传。`examples/synthetic_demo.py` 保留基线配方的最小运行示例，不作为局部碎块效果展示。

# 骨折模拟算法接口 v0.3.0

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

输出会补边以容纳位移，空间采样与原始方向保持。原非骨背景保留，骨移走的位置使用最近原非骨灰度填充，新增视野使用边界背景延拓。gap 由原成对断口面随变换分离后的空格点估计，不是未来愈合域。

`save_result` 创建新目录，写入 `result.npz` 和 `metadata.json`，拒绝覆盖。NPZ 包含全部数组，可用 `numpy.load(..., allow_pickle=False)` 读取。JSON 保留输入文件与算法 SHA、seed、recipe、QC。强度单位、长度单位沿用输入，算法不把它们自动认定为校准 HU 或毫米。

## 置信度接口

`result["confidence"]["score"]` 是 0–1 的启发式几何质量分，不是经过统计校准的成功概率或临床真实性概率。算法不设置接收阈值，调用方自行决定用途。

`confidence.components` 分别记录生成状态、骨量覆盖、非重叠比例、分离程度、连通程度、断口间隙是否形成，总分为这些分量的乘积；`confidence.messages` 记录无法生成断裂或无法提取 gap 的原因。评分公式版本为 `geometric_quality_product_v1`。

输入文件打不开、数组维度或 affine 无效等接口参数错误仍抛出异常；几何质量低则返回结果与低分。包内 SHA 是版本完整性校验，不作为模拟结果筛选。
