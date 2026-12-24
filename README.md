# 多任务计算机视觉智能分析平台

本项目使用共享 ResNet-50 骨干网络，对课程航拍图像同时进行多标签分类、目标检测和语义分割。当前代码实现数据加载、联合训练、验证损失记录、权重保存和推理结果后处理。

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

首次运行时，torchvision 可能下载在 ImageNet 上预训练的 ResNet-50 权重。离线运行可使用 `--pretrained false` 从随机权重开始训练。

可通过 `--lr`、`--image-size`、`--val-ratio`、`--seed` 和 `--alpha`、`--beta`、`--gamma` 调整学习率、图像尺寸、验证比例、随机种子和任务损失权重。例如

```bash
python train.py --data-root "D:/datasets/computer_vision_dataset" --epochs 1 --batch-size 2 --alpha 1 --beta 1 --gamma 1
```

默认使用课程提供的 585 张训练图像，按图像 ID 随机划分为训练集和验证集。65 张测试图像仅用于最终推理。划分和类别分布保存在 `outputs/split.json`，可据此检查各类别覆盖情况。

## 模型与数据

- `dataset.py` 读取分类、检测和分割标注，同步调整图像、框和掩膜尺寸，并进行水平和垂直翻转增强。
- `model.py` 使用 ResNet-50 提取共享特征，融合不同尺度的特征后输出分类分数、检测网格预测和像素类别分数。分类使用二元交叉熵，检测使用焦点损失和边界框回归损失，分割使用交叉熵。
- `train.py` 联合优化三个任务，记录训练和验证损失。检测网格中若有多个目标中心落在同一单元，保留面积较小的目标。
- `inference.py` 的 `postprocess` 将模型输出转换为分类分数、原图坐标下的检测框和分割掩膜。传入的图像尺寸为 `(width, height)`。

## 输出文件

- `checkpoints/best.pt` 保存验证总损失最低的权重及训练状态。
- `checkpoints/last.pt` 保存最近一轮的训练状态。
- `outputs/loss_history.json` 保存逐轮损失。
- `outputs/loss_curves.png` 保存总损失及三个任务的损失曲线。

模型权重来源为 torchvision 的 ResNet-50 默认 ImageNet 预训练权重。报告中请记录实际使用的权重、运行环境、划分种子和超参数。模型性能需在验证集上评估后再确定。
