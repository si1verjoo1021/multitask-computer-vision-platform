# 给 C 的模型、权重与训练说明

组内统一用同一个 ResNet-50 检查点完成分类、检测和分割。请在仓库的 `main` 分支运行评测和平台。

**本次共训练 8 轮，选用第 8 轮。** 在同一验证集上，三项主要指标的平均值由第 6 轮的 64.35% 提升至第 8 轮的 70.94%。以下结果来自 117 张验证图像。

| 逐标签准确率 | 宏平均 F1 | 分类 mAP | 检测 mAP@0.5 | 前景 mIoU | 前景 Dice |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 95.04% | 66.46% | 86.09% | 63.02% | 63.72% | 77.01% |

## 下载与复现

1. 下载 [best.pt](https://github.com/si1verjoo1021/multitask-computer-vision-platform/raw/ec8ac935d1d028e67abeaffe64072ef156319092/best.pt)，在仓库根目录新建 `weights` 文件夹并放入该文件。
2. 使用同目录下的 [split.json](split.json) 确定验证集。以下命令从仓库根目录运行，替换数据集路径即可。

```bash
python evaluate.py --data-root "D:/datasets/computer_vision_dataset" --checkpoint weights/best.pt --split results/resnet50/split.json --output outputs/recheck.json --batch-size 4
```

只使用 Git 时，也可以在仓库根目录执行以下命令读取单独分支中的权重，目标路径应为空。

```bash
git fetch origin weights/resnet50-v1
git worktree add --detach weights FETCH_HEAD
```

文件大小为 98,304,925 字节。SHA-256 为 `229ba760822bcf60d5157738cb94e90ca94924406242a9d34455146284e753bb`。

权重包包含 `epoch`、`args`、`model`。用 `checkpoint["model"]` 加载全部 373 个张量。继续训练请用训练目录下带优化器、随机状态及 EMA 的 `last.pt`。提交课程源码时排除权重和数据集。

## A 提供的文件

| 文件 | 使用方法 |
| --- | --- |
| [hyperparameters.json](hyperparameters.json) | 实际训练参数、最佳轮次与选模依据 |
| [split.json](split.json) | 训练及验证 ID、随机种子与逐类样本数 |
| [loss_history.json](loss_history.json) · [loss_curves.png](loss_curves.png) | 训练与验证损失，数组下标 0 对应第 1 轮 |
| [metrics_history.json](metrics_history.json) · [metrics_curves.png](metrics_curves.png) | 每轮分类 mAP、检测 mAP@0.5 和前景 mIoU |
| [validation_metrics.json](validation_metrics.json) | 选定模型的逐类结果、汇总指标、混淆矩阵及阈值 |

## 输出及权重兼容性

从 `CourseDataset.num_classes` 读取类别数 C，本次 C = 10。输入为 256×256，B 表示批大小。推理时使用 `model.eval()`，每张图只通过一次共享主干。

| 输出键 | 形状 | 后处理 |
| --- | --- | --- |
| `classification` | B × C | 对每类独立做 sigmoid，保留连续分数 |
| `det_logits` | B × C × 64 × 64 | sigmoid 后按分数筛选，按类别做 NMS |
| `det_boxes` | B × 4 × 64 × 64 | 已经 sigmoid，直接解码中心偏移与宽高，取值在 [0, 1] |
| `segmentation` | B × (C+1) × 256 × 256 | 将分数恢复到原图大小再取 argmax，0 为背景 |

使用仓库的 `inference.postprocess` 可完成上述转换。前景类别 ID 为 1 至 10。分类向量的第 0 项对应类别 1。检测结果按原图像素坐标输出 [x, y, width, height]。

旧模型有 343 个张量，其中 335 个键与形状匹配。旧检测头和分割头的 8 个键已移除，新头共有 38 个新键。本次模型使用 torchvision 的 ResNet-50 ImageNet-1K V2 权重初始化主干，三个任务头共同训练。

## 训练与指标口径

按图像 ID 划分 468 张训练图像和 117 张验证图像，随机种子为 42。仅训练时进行随机水平和垂直翻转。使用 CPU、PyTorch 2.5.1、AdamW、batch size 4、weight decay 0.0001。共享层学习率 0.0001，三个头的学习率 0.001。第 6 轮结束后恢复同一训练状态，继续至第 8 轮。65 张测试图像仅供最终推理。

分类使用 BCE，检测使用 Focal Loss 和 Smooth L1，分割使用交叉熵加 0.5 倍前景 Dice 损失。每项原始损失除以各自的训练期指数移动平均值（EMA，动量 0.9），再按 α = β = γ = 1 求和。验证时冻结 EMA。三个系数相同，实际梯度大小仍会变化。

`loss_history.json` 中的 `val[i].total` 是相对于当时训练尺度的归一化损失之和。各任务字段记录原始损失。跨实验请在相同划分上比较任务指标，避免直接比较归一化总损失。按三项主要指标的算术平均值选择一轮统一权重，用该轮结果填写整行对比表。

分类 mAP 使用连续分数，逐标签准确率和宏 F1 使用 0.5 阈值。检测分数阈值 0.05，NMS IoU 0.5，匹配 IoU 0.5。分割先在整个验证集按原图分辨率累积像素，再对并集非零的前景类取平均。正式测试以课程评测为准。

![逐轮验证指标](metrics_curves.png)

![各任务损失与归一化总损失](loss_curves.png)
