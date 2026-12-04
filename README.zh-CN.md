# NRSW 少量标注文件伪造检测

[English](README.md) · [繁體中文](README.zh-TW.md)

NRSW 利用同一版式的真件估计每个字段的正常变化，再从少量标有疑似篡改字段的伪件中找出偏离方向。所有字段得分的最大值是**频谱峰值 T**。**NRSW 得分 S** 还利用文档特征和可用的字段分类得分。论文分别检验在同一检测器 R 中加入 T 或 S 后，漏判率如何变化。

- [交互演示](site/index.html?lang=zh-CN)。选择测试设置、检测器和 ROC 误报率，在同一批文件上比较 R、R + T 和 R + S 的 ROC 曲线、AUROC 和漏判率。在同页的 200 张示例证件中可以查看字段证据、峰值来源与阈值判定。
- [研究结果](docs/results.md)。在 CrossVerify 和 IDSpace 的 37 组检测器与设置配对中，5% 和 10% ROC 误报率下，加入 T 或 S 后估计漏判率均下降。在 5% 目标下，漏判率的相对降幅中位数分别为 50.91% 和 78.87%。结果页也列出 1% 目标和区间估计。
- [研究复现](docs/reproduction.md)。从封存的校准与测试得分重算结果，或用官方原图和原始划分重新训练频谱与对角峰值。[IDSpace 演示模型](examples/idspace/README.md) 使用单独的演示划分。
- [训练自己的版式](docs/training.md)。可使用原始图像或已提取的特征。在示例图库中可以切换等权平均与最大值对照，两者分别使用在真件上校准的阈值。

在项目根目录运行 `python research_results/verify.py` 即可检查数值。直接打开 `site/index.html` 可离线查看研究结果和示例。要验证图 1，可点击“查看图 1 中的证件”，也可以依照[本地推理说明](examples/idspace/README.md#score-a-gallery-image-locally)重新计算这张证件的峰值与 NRSW 得分。
