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

```powershell
conda create -n lab3 python=3.11 -y
conda activate lab3
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install matplotlib seaborn scikit-learn tqdm pyyaml
```

## 复现实验命令

1. **Baseline：基础自建 CNN（无增强）**
```powershell
python train.py --model baseline_cnn --aug none --epochs 50 --lr 0.05 --run-name exp1_baseline_none
```

2. **数据增强消融（在 CIFAR-ResNet18 上对比 none / basic / strong+Mixup）**
```powershell
python train.py --model cifar_resnet18 --aug none --epochs 80 --lr 0.1 --run-name exp2_resnet18_none
python train.py --model cifar_resnet18 --aug basic --epochs 80 --lr 0.1 --run-name exp3_resnet18_basic
python train.py --model cifar_resnet18 --aug strong --mixup-prob 0.5 --label-smoothing 0.1 --epochs 100 --lr 0.1 --run-name exp4_resnet18_strong
```

3. **注意力机制改进：CIFAR-ResNet18 + SE + Label Smoothing + Strong Aug**
```powershell
python train.py --model cifar_resnet18_se --aug strong --mixup-prob 0.5 --label-smoothing 0.1 --epochs 100 --lr 0.1 --run-name exp5_resnet18_se
```

4. **预训练模型微调（ResNet-18 & ViT-B/16）**
```powershell
python train.py --model resnet18_pretrained --aug basic --label-smoothing 0.1 --epochs 15 --batch-size 64 --lr 0.0005 --optimizer adamw --warmup-epochs 2 --run-name exp6_resnet18_pt
python train.py --model vit_b_16_pretrained --aug basic --label-smoothing 0.1 --epochs 12 --batch-size 64 --lr 0.0001 --optimizer adamw --warmup-epochs 2 --run-name exp7_vit_pt
```

5. **评估与可视化（生成混淆矩阵、每类准确率、误分类样本与 Grad-CAM）**
```powershell
python evaluate.py --run-dir outputs/exp5_resnet18_se --compare-dirs outputs/exp1_baseline_none outputs/exp3_resnet18_basic outputs/exp5_resnet18_se
```
