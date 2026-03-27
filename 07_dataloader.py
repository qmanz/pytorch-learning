"""
PyTorch 学习 - 第7课：数据加载与预处理（DataLoader）
======================================================

知识点：
- Dataset 类
- DataLoader 类
- 数据变换（Transforms）
- 自定义数据集
- 批处理、打乱、多进程

作者：PyTorch学习项目
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

print("=" * 50)
print("数据加载与预处理")
print("=" * 50)

# ==================== 知识点1：Dataset 类 ====================
print("""
知识点1：Dataset 类
==================

Dataset 是 PyTorch 中所有数据集的基类，必须实现两个方法：
- __len__: 返回数据集的大小
- __getitem__: 根据索引返回一个样本 (data, label)

三种使用方式：
1. 使用内置数据集（MNIST, CIFAR-10等）
2. 继承 Dataset 创建自定义数据集
3. 使用 TensorDataset 包装张量
""")

# ----- 1.1 最简单的示例：TensorDataset -----
print(">>> TensorDataset 示例")
from torch.utils.data import TensorDataset

# 模拟数据
X = torch.randn(100, 10)  # 100个样本，每个10维特征
y = torch.randint(0, 5, (100,))  # 100个标签，5个类别

# 创建数据集
dataset = TensorDataset(X, y)

print(f"数据集大小: {len(dataset)}")
data, label = dataset[0]
print(f"第一个样本: 数据形状={data.shape}, 标签={label}")

# ----- 1.2 自定义 Dataset -----
print("\n>>> 自定义 Dataset 示例")


class CustomDataset(Dataset):
    """
    自定义数据集示例
    模拟一个从文件加载数据的数据集
    """

    def __init__(self, num_samples=1000, num_features=20, num_classes=5, transform=None):
        """
        初始化数据集

        参数:
            num_samples: 样本数量
            num_features: 特征维度
            num_classes: 类别数
            transform: 数据变换函数
        """
        super().__init__()
        self.num_samples = num_samples
        self.transform = transform

        # 生成模拟数据（实际中这里是从文件加载）
        self.data = torch.randn(num_samples, num_features)
        self.labels = torch.randint(0, num_classes, (num_samples,))

        print(f"数据集初始化完成:")
        print(f"  样本数: {num_samples}")
        print(f"  特征维度: {num_features}")
        print(f"  类别数: {num_classes}")

    def __len__(self):
        """返回数据集大小"""
        return self.num_samples

    def __getitem__(self, idx):
        """
        根据索引获取样本

        参数:
            idx: 样本索引

        返回:
            (data, label): 数据和标签的元组
        """
        sample = self.data[idx]
        label = self.labels[idx]

        # 应用数据变换
        if self.transform:
            sample = self.transform(sample)

        return sample, label


# 创建自定义数据集
custom_dataset = CustomDataset(num_samples=100, num_features=10, num_classes=3)
print(f"\n数据集长度: {len(custom_dataset)}")

# 获取几个样本
for i in range(3):
    data, label = custom_dataset[i]
    print(f"样本 {i}: 数据形状={data.shape}, 标签={label}")

# ==================== 知识点2：Transforms（数据变换） ====================
print("\n" + "=" * 50)
print("2. 数据变换（Transforms）")
print("=" * 50)

print("""
数据变换在数据加载时应用，常见用途：
- 数据增强（旋转、翻转、裁剪等）
- 归一化
- 转换为张量
- 组合多个变换
""")

# ----- 2.1 简单的变换函数 -----
print(">>> 自定义变换函数")


def normalize_transform(x):
    """归一化变换：将数据标准化到均值为0，标准差为1"""
    return (x - x.mean()) / (x.std() + 1e-8)


def add_noise_transform(x, noise_factor=0.1):
    """添加噪声的数据增强"""
    noise = torch.randn_like(x) * noise_factor
    return x + noise


# 应用变换的数据集
dataset_with_transform = CustomDataset(
    num_samples=10,
    num_features=5,
    transform=normalize_transform
)

# 对比原始数据和变换后数据
raw_dataset = CustomDataset(num_samples=10, num_features=5, transform=None)

print(f"\n原始数据第一个样本 (前5个值):")
print(f"  {raw_dataset[0][0][:5]}")
print(f"  均值: {raw_dataset[0][0].mean():.4f}, 标准差: {raw_dataset[0][0].std():.4f}")

print(f"\n归一化后第一个样本 (前5个值):")
print(f"  {dataset_with_transform[0][0][:5]}")
print(f"  均值: {dataset_with_transform[0][0].mean():.4f}, 标准差: {dataset_with_transform[0][0].std():.4f}")

# ----- 2.2 组合变换 -----
print("\n>>> 组合多个变换")

from torchvision import transforms

# 使用 Compose 组合多个变换
transform = transforms.Compose([
    normalize_transform,  # 先归一化
    add_noise_transform,  # 再添加噪声
])

dataset_composed = CustomDataset(
    num_samples=5,
    num_features=5,
    transform=transform
)

print("应用组合变换后的样本：")
for i in range(3):
    data, label = dataset_composed[i]
    print(f"  样本 {i}: 均值={data.mean():.4f}, 标准差={data.std():.4f}")

# ==================== 知识点3：DataLoader ====================
print("\n" + "=" * 50)
print("3. DataLoader - 批量加载数据")
print("=" * 50)

print("""
DataLoader 将 Dataset 包装成可迭代对象，提供：
- 批处理（Batching）
- 数据打乱（Shuffling）
- 多进程加载（num_workers）
- 自动整理批次（collate_fn）
""")

# 创建数据集
dataset = CustomDataset(num_samples=100, num_features=10, num_classes=5)

# ----- 3.1 基本使用 -----
print(">>> 基本 DataLoader")
dataloader = DataLoader(
    dataset,
    batch_size=16,    # 每批16个样本
    shuffle=True,     # 打乱数据
    num_workers=0     # 使用主进程加载（Windows建议设为0）
)

print(f"批次数量: {len(dataloader)}")
print(f"每个批次大小: 16 (最后一个可能不足)")

# 迭代一个epoch
for batch_idx, (data, labels) in enumerate(dataloader):
    print(f"批次 {batch_idx}: 数据形状={data.shape}, 标签形状={labels.shape}")
    if batch_idx >= 2:  # 只打印前3个批次
        print("  ...")
        break

# ----- 3.2 重要参数详解 -----
print("\n>>> DataLoader 参数详解")

print("""
关键参数：
- batch_size: 每批样本数（默认1）
- shuffle: 是否打乱数据（训练集True，测试集False）
- num_workers: 加载数据的进程数（0表示主进程）
- drop_last: 是否丢弃最后不足一个batch的数据
- pin_memory: 是否将数据固定在GPU内存（加速GPU训练）
- collate_fn: 自定义批次整理函数
""")

# drop_last 示例
print("\n>>> drop_last 参数对比")
dataloader_keep = DataLoader(dataset, batch_size=30, shuffle=False, drop_last=False)
dataloader_drop = DataLoader(dataset, batch_size=30, shuffle=False, drop_last=True)

print(f"100个样本，batch_size=30:")
print(f"  drop_last=False: {len(dataloader_keep)} 个批次 (最后一批有10个)")
print(f"  drop_last=True:  {len(dataloader_drop)} 个批次 (丢弃最后10个)")

# 验证最后一批大小
for data, labels in dataloader_keep:
    last_batch_size = len(data)
print(f"  最后一实际大小: {last_batch_size}")

# ==================== 知识点4：完整训练数据流程 ====================
print("\n" + "=" * 50)
print("4. 完整的训练数据流程")
print("=" * 50)

# 模拟一个完整的分类任务
print(">>> 模拟完整的训练流程")

# 1. 创建数据集（通常从文件加载）
train_dataset = CustomDataset(num_samples=1000, num_features=20, num_classes=5)
test_dataset = CustomDataset(num_samples=200, num_features=20, num_classes=5)

# 2. 创建 DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,       # 训练时打乱
    num_workers=0,
    pin_memory=False    # 如果有GPU可以设为True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,      # 测试时不打乱
    num_workers=0
)

print(f"训练集批次: {len(train_loader)}")
print(f"测试集批次: {len(test_loader)}")

# 3. 模拟训练循环
print(f"\n>>> 模拟一个epoch的训练:")
for batch_idx, (data, labels) in enumerate(train_loader):
    # 这里放训练代码
    # output = model(data)
    # loss = criterion(output, labels)
    # loss.backward()
    # optimizer.step()
    # optimizer.zero_grad()

    if batch_idx % 10 == 0:
        print(f"  批次 [{batch_idx}/{len(train_loader)}]: 数据形状 {data.shape}")

print(f"\n>>> 模拟测试:")
with torch.no_grad():  # 测试时不计算梯度
    for data, labels in test_loader:
        # output = model(data)
        # predictions = output.argmax(dim=1)
        pass
print(f"  测试完成，共 {len(test_loader)} 个批次")

# ==================== 知识点5：图像数据的特殊处理 ====================
print("\n" + "=" * 50)
print("5. 图像数据的特殊处理（使用 torchvision）")
print("=" * 50)

print("""
图像数据常用变换（torchvision.transforms）：

from torchvision import transforms

# 训练时的变换（数据增强）
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),      # 随机裁剪并resize
    transforms.RandomHorizontalFlip(),      # 随机水平翻转
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # 颜色抖动
    transforms.ToTensor(),                   # 转为张量
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])  # 标准化
])

# 测试时的变换（不需要增强）
test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])
""")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 创建一个自定义Dataset，从numpy数组加载数据
2. 实现一个DataLoader，batch_size=64，shuffle=True
3. 解释为什么训练时需要shuffle，而测试时不需要
4. num_workers 参数的作用是什么？Windows上有什么注意事项？
5. 实现一个 collate_fn 函数，将不同长度的序列填充到相同长度

提示：
- __len__ 返回数据集大小
- __getitem__ 返回 (data, label)
- DataLoader 是可迭代对象，可以直接 for 循环
""")
