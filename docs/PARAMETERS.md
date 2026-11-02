# 参数效果与选择骨块

两组示例均使用当前 v0.6.0 API，seed=20261029、recipe=6、opening_ratio=0.35。只调整位移控制；输入、分区、切面、显示窗口和局部裁剪保持一致。

## 设置含义

| 列 | 参数 | 含义 |
|---|---|---|
| Original CT | 输入 | 原始未骨折 CT |
| Fixed fragments | motion_scale=0, max=6 | 保留分区与窄裂缝，不移位 |
| Small automatic shift | motion_scale=0.5, max=2 | 小幅自动错位 |
| Automatic shift | motion_scale=1, max=6 | 允许更大自动位移目标 |
| Move fragment #4 | motion_scale=0, max=3, manual={4:[1,0,0]} | 仅4号块沿原 CT 的 X 轴移动1个体素 |

所有位移单位为原 CT 体素，自动结果仍受身体包络及接触优化影响，因此上限增大不保证实际位移同比增大。参数图采用同一显示插值，保存的 CT 数组不做该显示插值。

## Femur

![Parameter settings](images/femur_parameters.png)

| 设置 | 实际最大位移（体素） | 4号块实际 XYZ 位移 |
|---|---:|---|
| fixed | 0.000 | `[0, 0, 0]` |
| small | 2.000 | `[0, 2, 0]` |
| auto | 4.123 | `[1, 4, 0]` |
| manual | 1.000 | `[1, 0, 0]` |

### 看编号选择骨块

![Fragment IDs](images/femur_fragment_ids.png)

编号来自同一 seed 的无位移标签图，三个切面经过4号块。其他编号不一定出现在每个切面。编号仅在同一输入和分区下对应同一块，不能跨病例沿用。

## Tibia

![Parameter settings](images/tibia_parameters.png)

| 设置 | 实际最大位移（体素） | 4号块实际 XYZ 位移 |
|---|---:|---|
| fixed | 0.000 | `[0, 0, 0]` |
| small | 1.000 | `[0, -1, 0]` |
| auto | 1.000 | `[-1, 0, 0]` |
| manual | 1.000 | `[1, 0, 0]` |

### 看编号选择骨块

![Fragment IDs](images/tibia_fragment_ids.png)

编号来自同一 seed 的无位移标签图，三个切面经过4号块。其他编号不一定出现在每个切面。编号仅在同一输入和分区下对应同一块，不能跨病例沿用。

## 复现图表

源码中的生成脚本使用同样的四个预设。绘图额外依赖 Pillow，算法本身不需要它：

```bash
python -m pip install pillow
python examples/parameter_gallery.py --ct ct.nii.gz --mask mask.nii.gz --output parameter_figures --case Bone --seed 20261029
```

输出参数图、带编号的 CT 叠加图和实际位移 JSON。仅在已经确认零原点标签配对时增加 `--bind-zero-origin-mask`。实际图片示例来自现有 CT，原始体数据不随仓库上传。
