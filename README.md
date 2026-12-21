# Multi-task Computer Vision

Shared-ResNet baseline for the course dataset: multi-label classification, object detection, and semantic segmentation.

## Setup

1. Create a Python 3.10 or 3.11 environment.
2. Install dependencies: `pip install -r requirements.txt`.
3. Extract `computer_vision_dataset.zip` and note the path to its `computer_vision_dataset` directory. Do not add the dataset or checkpoints to Git.
4. Run a short training first: `python train.py --data-root PATH_TO/computer_vision_dataset --epochs 1 --batch-size 2`.

The first torchvision run may download ImageNet pretrained ResNet-50 weights. For an offline run, pass `--pretrained false`.

The training script splits the 585 supplied training images by image ID into train and validation subsets. The 65 supplied test images are never used for training or tuning. It saves `checkpoints/best.pt`, `checkpoints/last.pt`, and `outputs/loss_curves.png`.

## Model and data

ResNet-50 stages are shared. A small feature pyramid feeds three heads. Detection uses an 8-pixel grid with one center assignment per cell; if two object centers collide, the smaller box is retained. This is a compact course baseline and can be improved after checking validation errors. Segmentation polygons are rasterized at the resized image resolution.

The dataset contains ten foreground classes. Classification uses ten independent sigmoid scores; detection boxes use original-image `[x, y, width, height]` coordinates in the exported predictions; segmentation uses class IDs 0 (background) and 1–10.

## Reproducibility

Record the split seed, package versions, GPU, and any changes to the loss weights. Do not use test images to tune settings. Predictions and evaluation scripts can be added after the baseline training is working.
