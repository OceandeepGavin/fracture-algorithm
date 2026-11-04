# 引用信息

使用本仓库时，请首先引用BDRD原方法（Zeng等，2024），同时引用相关形状-灰度研究（Zhao等，2026），并注明实际使用的软件版本或提交号。

## BDRD原方法：首要引用

Zeng B, Wang H, Tao X, Shi H, Joskowicz L, Chen X. **A bidirectional framework for fracture simulation and deformation-based restoration prediction in pelvic fracture surgical planning.** *Medical Image Analysis*. 2024;97:103267. DOI: [10.1016/j.media.2024.103267](https://doi.org/10.1016/j.media.2024.103267). [PubMed PMID: 39053167](https://pubmed.ncbi.nlm.nih.gov/39053167/).

该论文来自上海交通大学陈小军（Xiaojun Chen）团队，是本仓库BDRD骨折模拟思想的上游来源。其骨折模拟结合骨骼结构、骨密度信息与随机性。Zhao等TMI论文的实验部分第8页、参考文献[4]也明确引用了该方法。

```bibtex
@article{zeng2024bidirectional,
  author  = {Zeng, Bolun and Wang, Huixiang and Tao, Xingguang and
             Shi, Haochen and Joskowicz, Leo and Chen, Xiaojun},
  title   = {A bidirectional framework for fracture simulation and deformation-based restoration prediction in pelvic fracture surgical planning},
  journal = {Medical Image Analysis},
  year    = {2024},
  volume  = {97},
  pages   = {103267},
  doi     = {10.1016/j.media.2024.103267}
}
```

本仓库复用既有BDRD实现，并增加长骨形态控制、逐骨块运动和组织图像填补。BDRD原方法归属Zeng等的上述论文；仓库中的后续扩展不归作该论文原实现。

## 相关形状-灰度研究

Zhao X, Xiao D, Zhang T, Shao L, Ai D, Fan J, Fu T, Lin Y, Song H, Wang J, Yang J. **Pelvic Fracture Reduction Planning via Joint Shape-Intensity Reference.** *IEEE Transactions on Medical Imaging*. 2026;45(4):1352-1368. DOI: [10.1109/TMI.2025.3621670](https://doi.org/10.1109/TMI.2025.3621670). [PubMed PMID: 41091615](https://pubmed.ncbi.nlm.nih.gov/41091615/).

```bibtex
@article{zhao2026pelvic,
  author  = {Zhao, Xirui and Xiao, Deqiang and Zhang, Teng and Shao, Long and
             Ai, Danni and Fan, Jingfan and Fu, Tianyu and Lin, Yucong and
             Song, Hong and Wang, Junqiang and Yang, Jian},
  title   = {Pelvic Fracture Reduction Planning via Joint Shape-Intensity Reference},
  journal = {IEEE Transactions on Medical Imaging},
  year    = {2026},
  volume  = {45},
  number  = {4},
  pages   = {1352--1368},
  doi     = {10.1109/TMI.2025.3621670}
}
```

按正式卷期使用2026年；DOI中的2025为标识符的一部分。该论文对应原研究，当前仓库的长骨形态模板、图像填补和实验性外力接口是后续实现与扩展。

## 软件版本

OceandeepGavin. **Fracture Algorithm: BDRD Morphology and CT Synthesis.** Version 0.9.0. 2026. https://github.com/OceandeepGavin/fracture-algorithm/releases/tag/v0.9.0.

```bibtex
@software{fracture_algorithm_v090,
  author  = {{OceandeepGavin}},
  title   = {Fracture Algorithm: BDRD Morphology and CT Synthesis},
  year    = {2026},
  version = {0.9.0},
  url     = {https://github.com/OceandeepGavin/fracture-algorithm/releases/tag/v0.9.0}
}
```

根目录的 [CITATION.cff](../CITATION.cff) 提供GitHub引用入口与机器可读元数据。软件目前未登记独立DOI。

## 骨折形态参考

Meinberg EG, Agel J, Roberts CS, Karam MD, Kellam JF. **Fracture and Dislocation Classification Compendium-2018.** *Journal of Orthopaedic Trauma*. 2018;32 Suppl 1:S1-S170. DOI: [10.1097/BOT.0000000000001063](https://doi.org/10.1097/BOT.0000000000001063). [PubMed PMID: 29256945](https://pubmed.ncbi.nlm.nih.gov/29256945/).

各股骨干形态定义参见 [AO Surgery Reference](https://surgeryreference.aofoundation.org/orthopedic-trauma/adult-trauma/femoral-shaft)。具体分型链接保存在 `fracture_algorithm.morphology.MORPHOLOGIES`。
