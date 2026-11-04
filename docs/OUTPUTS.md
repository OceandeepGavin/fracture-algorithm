# 图像与分割输出

| 输出 | 内容 |
|---|---|
| `simulated_ct.nii.gz` | 模拟CT，含骨骼与周围组织灰度 |
| `bone_mask.nii.gz` | 二值骨骼分割；1为当前骨骼，0为背景 |
| `fragment_labels.nii.gz` | 整数骨块分割；0为背景，每个正整数代表一个骨块 |
| `source_crack_mask.nii.gz` | 移位前源骨中的骨折裂隙，二值mask |
| `tissue_synthesis_mask.nii.gz` | 组织图像填补区域，二值mask |
| `image_confidence.nii.gz` | 逐体素灰度支持评分图 |
| `result.npz` 中的 `gap` | 移位后骨折间隙mask |
| `result.npz` 中的 `fracture_surface` | 移位后骨折面mask |
| `metadata.json` | 输入信息、骨块编号、实际变换、评分和来源记录 |

模拟CT、骨骼分割和骨块标签共用原生尺寸及affine。`bone == (fragment > 0)`；骨块编号在CT运输与旋转中保留。`source_crack_mask`记录移位前的源裂隙，其余骨骼、骨块、间隙和骨折面表示输出状态。

骨折面和间隙当前保存在NPZ数组中，可直接读取：

```python
import numpy as np

with np.load("output_case/result.npz") as data:
    ct = data["gray"]
    bone_mask = data["bone"]
    fragment_ids = data["fragment"]
    gap_mask = data["gap"]
    fracture_surface_mask = data["fracture_surface"]
    affine = data["affine"]
```

![模拟CT、骨骼分割、骨块标签及叠加](images/segmentation_outputs.png)
