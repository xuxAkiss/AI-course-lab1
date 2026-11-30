# 当代人工智能作业三：CIFAR-10 图像分类

本项目实现了基于 PyTorch 的 CIFAR-10 图像分类完整实验流程，包含自建 CNN Baseline、适配 32×32 分辨率的 CIFAR-ResNet（含 Squeeze-and-Excitation 通道注意力机制）、ImageNet 预训练模型微调（ResNet-18 / MobileNetV2 / ViT-B/16）、多种数据增强与损失函数消融实验，以及混淆矩阵、误分类样本与 Grad-CAM 可解释性可视化。

## 目录结构

```text
lab3/
├── README.md
├── requirements.txt
├── train.py                  # 统一训练脚本（含 AMP 混合精度、Warmup+Cosine 调度、早停）
├── evaluate.py               # 测试集评估与可视化（混淆矩阵、每类准确率、误分类图、Grad-CAM）
└── src/
    ├── utils.py              # 随机种子固定、EarlyStopping、指标与 JSON 保存
    ├── dataset.py            # 分层 Train/Val 划分 (45k/5k) 与多级数据增强 (none/basic/strong/Mixup)
    ├── losses.py             # CrossEntropy 与 Label Smoothing 损失函数
    ├── gradcam.py            # Grad-CAM 可解释性热力图实现
    └── models/
        ├── __init__.py       # 模型工厂
        ├── custom_cnn.py     # BaselineCNN 与 CIFARResNet (+SE 注意力)
        └── pretrained.py     # 预训练模型微调封装
```

## 环境配置

```bash
conda create -n lab3 python=3.11 -y
conda activate lab3
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install matplotlib seaborn scikit-learn tqdm pyyaml
```

## 复现实验命令

### 1. Baseline：基础自建 CNN（无增强）

```bash
python train.py --model baseline_cnn --aug none --epochs 50 --lr 0.05 --run-name exp1_baseline_none
```

### 2. 数据增强消融（在 CIFAR-ResNet18 上对比 none / basic / strong+Mixup）

```bash
python train.py --model cifar_resnet18 --aug none --epochs 60 --lr 0.1 --run-name exp2_resnet18_none
python train.py --model cifar_resnet18 --aug basic --epochs 80 --lr 0.1 --run-name exp3_resnet18_basic
python train.py --model cifar_resnet18 --aug strong --mixup-prob 0.5 --label-smoothing 0.1 --epochs 100 --lr 0.1 --run-name exp4_resnet18_strong
```

### 3. 注意力机制改进（CIFAR-ResNet18 + SE + Label Smoothing + Strong Aug）

```bash
python train.py --model cifar_resnet18_se --aug strong --mixup-prob 0.5 --label-smoothing 0.1 --epochs 100 --lr 0.1 --run-name exp5_resnet18_se
```

### 4. 预训练模型微调（ResNet-18 & ViT-B/16）

```bash
python train.py --model resnet18_pretrained --aug basic --label-smoothing 0.1 --epochs 10 --batch-size 64 --lr 0.0005 --optimizer adamw --warmup-epochs 2 --run-name exp6_resnet18_pt
python train.py --model vit_b_16_pretrained --aug basic --label-smoothing 0.1 --epochs 6 --batch-size 64 --lr 0.0001 --optimizer adamw --warmup-epochs 1 --run-name exp7_vit_pt
```

### 5. 评估与可视化（混淆矩阵、每类准确率、误分类样本与 Grad-CAM）

```bash
python evaluate.py --run-dir outputs/exp7_vit_pt --compare-dirs outputs/exp1_baseline_none outputs/exp2_resnet18_none outputs/exp3_resnet18_basic outputs/exp4_resnet18_strong outputs/exp5_resnet18_se outputs/exp6_resnet18_pt outputs/exp7_vit_pt
```

## 实验结果汇总

| 实验名称 | 模型架构 | 最佳验证准确率 | 测试集准确率 |
| :--- | :--- | :---: | :---: |
| exp1_baseline_none | BaselineCNN | 89.72% | 89.37% |
| exp2_resnet18_none | CIFAR-ResNet18 (none) | 83.60% | 82.34% |
| exp3_resnet18_basic | CIFAR-ResNet18 (basic) | 94.70% | 94.77% |
| exp4_resnet18_strong | CIFAR-ResNet18 (strong + Mixup + LS) | 95.96% | 95.91% |
| exp5_resnet18_se | CIFAR-ResNet18-SE (strong + Mixup + LS) | 95.98% | 95.59% |
| exp6_resnet18_pt | ResNet-18 (Pretrained) | 96.74% | 96.04% |
| exp7_vit_pt | ViT-B/16 (Pretrained) | 98.20% | 98.05% |
