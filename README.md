# ResNet-50 多任务推理权重

下载 [best.pt](best.pt) 并放在主分支项目的 `weights/` 目录下。使用 [main 中的模型与训练说明](https://github.com/si1verjoo1021/multitask-computer-vision-platform/tree/main/results/resnet50) 和同一份验证集划分进行推理。

文件包含 `model`、`args` 和 `epoch`。模型输入为 256×256，分类与检测各 10 类，语义分割包含背景共 11 类。请将 `checkpoint["model"]` 加载到 `SharedResNetMultiTask` 中。该文件供组内推理与评测使用，课程提交的源码包应排除模型权重。
