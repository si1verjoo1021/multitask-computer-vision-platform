# 多任务计算机视觉智能分析平台

本项目使用共享 ResNet-50 骨干网络，对课程航拍图像同时进行多标签分类、目标检测和语义分割。

## 模型结构

使用 torchvision 的 ResNet-50，加载 ImageNet-1K V2 预训练权重。网络提取四个阶段的特征，将通道数统一为 128 后调整尺寸并相加。三个任务共用融合后的特征。

```text
输入图像 -> ResNet-50 -> 共享特征
                          |-- 分类头：10 个类别分数
                          |-- 检测头：类别、中心偏移、宽高
                          |-- 分割头：11 个像素类别（含背景）
```

分类头使用全局平均池化。模型分三步改进：

1. **损失平衡**（PR #1）。训练时，各任务的损失先除以该任务的指数移动平均值（EMA），再分别乘以 `alpha`、`beta` 和 `gamma` 后求和。第一批损失用于初始化，之后按 `0.9 × 历史均值 + 0.1 × 当前损失` 更新。三个任务的曲线记录各自的原始损失，总损失曲线记录加权后的结果。当前版本在验证时固定训练得到的均值。
2. **检测头**。在步长为 4 的特征图上，分别用两个卷积分支预测类别分数和边界框参数。每个网格单元预测一个框。
3. **分割头**。将共享特征上采样，与 ResNet 首层提取的半分辨率特征拼接，卷积后恢复到输入尺寸。分割损失为 `交叉熵 + 0.5 × Dice 损失`，Dice 项对当前批次中出现的前景类别等权平均。

## 环境准备

使用 Python 3.10 或 3.11，在项目目录下安装依赖。

```bash
pip install -r requirements.txt
```

将课程提供的 `computer_vision_dataset.zip` 解压。运行时传入包含 `train/` 和 `test/` 的 `computer_vision_dataset` 目录。原始数据、模型权重和虚拟环境不提交到 Git。

## 训练

在项目目录中执行以下命令，将路径替换为实际解压目录。

```bash
python train.py --data-root "D:/datasets/computer_vision_dataset" --epochs 30 --batch-size 4
```

首次运行时，torchvision 可能下载 ImageNet 预训练权重。离线运行可使用 `--pretrained false` 从随机权重开始训练。检测头和分割头的结构已更新，请为当前版本重新训练。使用 `--resume checkpoints/last.pt` 可继续同一版本的训练，损失的移动平均值会从恢复后的首批数据重新初始化。

可通过 `--lr`、`--image-size`、`--val-ratio`、`--seed` 和 `--alpha`、`--beta`、`--gamma` 调整学习率、图像尺寸、验证比例、随机种子和任务损失权重。例如

```bash
python train.py --data-root "D:/datasets/computer_vision_dataset" --epochs 1 --batch-size 2 --alpha 1 --beta 1 --gamma 1
```

默认使用课程提供的 585 张训练图像，按图像 ID 随机划分为训练集和验证集。65 张测试图像仅用于最终推理。划分和类别分布保存在 `outputs/split.json`，可据此检查各类别覆盖情况。

## 模型与数据

- `dataset.py` 读取分类、检测和分割标注，同步调整图像、框和掩膜尺寸，并进行水平和垂直翻转增强。
- `model.py` 定义共享网络、三个任务头和联合损失。分类使用二元交叉熵，检测使用焦点损失和 Smooth L1 回归损失，分割结合交叉熵与 Dice 损失。
- `train.py` 联合优化三个任务，记录训练和验证损失。检测网格中若有多个目标中心落在同一单元，保留面积较小的目标。
- `inference.py` 的 `postprocess` 将模型输出转换为分类分数、原图坐标下的检测框和分割掩膜。传入的图像尺寸为 `(width, height)`。

## 输出文件

- `checkpoints/best.pt` 保存验证总损失最低的权重及训练状态。
- `checkpoints/last.pt` 保存最近一轮的训练状态。
- `outputs/loss_history.json` 保存逐轮损失。
- `outputs/loss_curves.png` 保存总损失及三个任务的损失曲线。

## 验证集评估

训练结束后运行以下命令。程序读取训练时保存的验证图像 ID，并加载最佳权重。

```bash
python evaluate.py --data-root "D:/datasets/computer_vision_dataset"
```

结果保存在 `outputs/validation_metrics.json`。分类报告 mAP、逐标签准确率和宏平均 F1，检测报告 IoU 0.5 下的 mAP，分割报告前景 mIoU 和 Dice。评估采用本项目的排序 AP 实现，课程最终评分以课程提供的评测程序为准。

预训练权重来自 torchvision。报告中请记录实际使用的权重、运行环境、划分种子和超参数。模型性能需在验证集上评估后再确定。

## 初始模型的验证结果（版本 b4f2f85，三步改进前）

使用 ResNet-50 ImageNet-1K V2 权重，CPU 训练 3 轮。图像缩放为 256×256，批大小为 4，学习率为 0.0001，AdamW 优化器，三个任务损失权重均为 1。随机种子为 42，468 张用于训练，117 张用于验证。选择第 3 轮的最佳权重。

验证集结果如下，分割按原图尺寸统计。

| 指标 | 结果 |
| --- | ---: |
| 分类 mAP | 0.620 |
| 分类宏平均 F1 | 0.246 |
| 检测 mAP@0.5 | 0.272 |
| 分割前景 mIoU | 0.219 |
| 分割前景 Dice | 0.274 |

以上为本项目在验证集上的初步结果。分类阈值为 0.5，检测分数阈值为 0.05，NMS 阈值为 0.5。AP 使用项目内的排序计算方法，最终成绩以课程评测程序为准。小目标和分割边界仍需改进。
