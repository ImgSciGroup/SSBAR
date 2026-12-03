# SSBAR

遥感影像变化检测实验代码，包含 Python 和 MATLAB 两部分。

- `DSAMNet -TGRS/` 包含 DSAMNet 等模型、训练与预测脚本。
- `CDMRF_LI/CDMRF_li/` 包含基于马尔可夫随机场的变化检测示例。

## Python

```bash
cd "DSAMNet -TGRS"
python -m pip install torch torchvision numpy opencv-python scikit-learn matplotlib einops tensorboardX
```

默认使用 `data/JN/train/` 和 `data/JN/test/`。每组数据按 `image1/`、`image2/` 和 `label/` 存放，文件名应一一对应。训练加载 `.bmp` 文件，预测入口读取 `.tif` 文件。准备好数据后运行 `python train.py`。运行 `python predict.py` 前，请将对应的 `best_model.pth` 放在当前目录。

## MATLAB

进入 `CDMRF_LI/CDMRF_li/`，在 `CD_Test_Demo.m` 中设置两期影像和参考标注的路径，再运行该脚本。示例使用高斯混合模型，需要 Statistics and Machine Learning Toolbox。

数据集、模型权重和实验输出需另行准备。
