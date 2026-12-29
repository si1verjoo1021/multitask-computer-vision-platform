# 多任务计算机视觉智能分析平台

本项目使用共享 ResNet-50 骨干网络，对课程航拍图像同时进行多标签分类、目标检测和语义分割。

[训练结果](results/resnet50) 包含第 11 轮推理权重、分类阈值对照、数据划分、超参数和完整 12 轮的训练记录。平台使用第 11 轮模型，分类标签采用固定阈值 0.5。在仓库根目录运行以下命令复现验证结果。

```bash
python evaluate.py --data-root "D:/datasets/computer_vision_dataset" --checkpoint results/resnet50/best.pt --split results/resnet50/split.json --output outputs/recheck.json --batch-size 4
```

## 按类别调整分类阈值

将组员提供的 `tune_thresholds.py` 放在项目根目录。脚本按类别 ID 1 至 10 的顺序，在 468 张训练图像上分别搜索 0.05 到 0.95 的阈值，步长为 0.05。选择该类 F1 最高的阈值（并列时取最小值），在 117 张验证图像上统计结果。

```bash
python tune_thresholds.py --data-root "D:/datasets/computer_vision_dataset" --checkpoint results/resnet50/best.pt --split results/resnet50/split.json --tune-on train --output outputs/thresholds.json
```

[thresholds.json](results/resnet50/thresholds.json) 保存第 11 轮模型的阈值对照实验。复现实验时核对 `checkpoint_epoch` 和模型轮次。计算分类 mAP 和导出测试 JSON 时使用全部 10 个连续分数。逐类阈值只影响标签判定及 F1 等依赖阈值的指标。

| 验证集宏 F1 | 固定阈值 0.5 | 训练集选取的逐类阈值 |
| --- | ---: | ---: |
| 第 8 轮 | 0.6646 | 0.8099 |
| 第 11 轮 | 0.8260 | 0.8242 |

第 11 轮逐类阈值使港口 F1 从 0.667 升至 0.857，船舶 F1 从 0.957 降至 0.857，宏平均略有下降。因此平台沿用固定阈值 0.5。`validation_metrics.json` 中的准确率和 F1 均按该阈值统计。

[第 8 轮的模型与阈值记录](https://github.com/si1verjoo1021/multitask-computer-vision-platform/tree/55f3d4ef74962f0a2af9946ca2a1a132e4f26ba6/results/resnet50) 保留供同轮次实验比较。该模型的验证集宏 F1 从固定阈值 0.5 下的 0.6646 提升到逐类阈值下的 0.8099。储罐和港口的最高分分别为 0.365 和 0.392。使用训练集选出的 0.25 和 0.20 后，两类的 F1 分别从 0 提高到 0.571 和 0.800。每类验证正例仅 4 张。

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

将课程提供的 `computer_vision_dataset.zip` 解压。运行时传入包含 `train/` 和 `test/` 的 `computer_vision_dataset` 目录。课程提交的源码包中请排除 `results/resnet50/best.pt`、其他权重、原始数据、虚拟环境和缓存。

## 训练

在项目目录中执行以下命令，将路径替换为实际解压目录。

```bash
python train.py --data-root "D:/datasets/computer_vision_dataset" --epochs 12 --batch-size 4 --image-size 256 --lr 0.0001 --head-lr 0.001 --decay-epochs 9 11 --seed 42 --run-dir runs/final_resnet50
```

首次运行时，torchvision 可能下载 ImageNet 预训练权重。离线运行可使用 `--pretrained false` 从随机权重开始训练。恢复训练时使用相同的参数，添加 `--resume runs/final_resnet50/checkpoints/last.pt` 并将 `--epochs` 设为目标总轮数。训练目录中的 `last.pt` 保存模型、优化器、EMA、历史指标与随机状态。仓库中约 98 MB 的 `results/resnet50/best.pt` 供推理和评测使用，仅包含 `model`、`args`、`epoch`。

此配置使用 AdamW，权重衰减为 0.0001。省略 `--head-lr` 时共用同一学习率。指定 `--decay-epochs 9 11` 后，第 9、11 轮开始时两组学习率分别减半。

| 轮次 | 共享网络学习率 | 三个任务头学习率 |
| --- | ---: | ---: |
| 1–8 | 0.0001 | 0.001 |
| 9–10 | 0.00005 | 0.0005 |
| 11–12 | 0.000025 | 0.00025 |

检测头将宽高的初始偏置设为 −2.44，经过 sigmoid 后约为 0.08。依据是训练子集 2,857 个标注框的相对宽度和高度中位数约为 0.061 和 0.093。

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

以下路径相对于 `--run-dir` 指定的目录（示例为 `runs/final_resnet50`，默认是当前目录）。

- `checkpoints/best.pt` 保存验证集上分类 mAP、检测 mAP@0.5、前景 mIoU 三者算术平均值最高的模型及训练状态。该平均值仅用于组内选模。由于损失使用动态归一化，不同轮次的总损失尺度会变化。
- `checkpoints/last.pt` 保存最近一轮的训练状态。
- `outputs/loss_history.json` 保存逐轮损失。
- `outputs/loss_curves.png` 保存总损失及三个任务的损失曲线。
- `outputs/metrics_history.json` 和 `outputs/metrics_curves.png` 记录各轮的三项验证指标及变化曲线，横轴从第 1 轮开始。
- `outputs/hyperparameters.json`、`outputs/split.json` 和 `outputs/validation_metrics.json` 分别记录训练设置、数据划分及最佳模型的逐类验证结果。

## 验证集评估

训练结束后运行以下命令。程序读取训练时保存的验证图像 ID，并加载最佳权重。

```bash
python evaluate.py --data-root "D:/datasets/computer_vision_dataset" --checkpoint runs/final_resnet50/checkpoints/best.pt --split runs/final_resnet50/outputs/split.json --output runs/final_resnet50/outputs/validation_metrics.json
```

分类报告 mAP、逐标签准确率和宏平均 F1，检测报告 IoU 0.5 下的 mAP，分割报告前景 mIoU 和 Dice。评估采用本项目的排序 AP 实现，课程最终评分以课程提供的评测程序为准。

预训练权重来自 torchvision。报告中请记录实际使用的权重、运行环境、划分种子和超参数。模型性能需在验证集上评估后再确定。

## 联合训练结果（验证集 117 张）

本次训练在第 6、8 轮后恢复训练，沿用相同的图像 ID、优化器状态和 EMA。损失权重 α = β = γ = 1。续训同时调整了学习率，无法将指标变化单独归因于延长训练或某一项改动。损失平衡开关的对照应使用相同的 8 轮配置。

| 轮次 | 分类 mAP | 检测 mAP@0.5 | 前景 mIoU |
| ---: | ---: | ---: | ---: |
| 1 | 0.4364 | 0.2647 | 0.1714 |
| 2 | 0.6147 | 0.3251 | 0.2859 |
| 3 | 0.6332 | 0.4083 | 0.4988 |
| 4 | 0.6453 | 0.4893 | 0.5790 |
| 5 | 0.6917 | 0.5309 | 0.6124 |
| 6 | 0.8359 | 0.5558 | 0.5389 |
| 7 | 0.8170 | 0.6045 | 0.6214 |
| 8 | 0.8609 | 0.6302 | 0.6372 |
| 9 | 0.8645 | 0.6712 | 0.6241 |
| 10 | 0.8807 | 0.6834 | 0.6614 |
| **11** | **0.8873** | **0.6863** | **0.6657** |
| 12 | 0.8932 | 0.6740 | 0.6474 |

第 11 轮三项主要指标的算术平均值为 0.7464。第 12 轮分类 mAP 提高，但检测和分割指标下降，平均值降至 0.7382。因此，三个任务统一使用第 11 轮模型。该轮前景 Dice 为 0.7909，固定分类阈值 0.5 时逐标签准确率为 0.9564，宏 F1 为 0.8260。逐类阈值单独报告。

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
