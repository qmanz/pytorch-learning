"""
PyTorch 学习 - 第12课：CNN卷积神经网络（MNIST手写数字识别）
============================================================

知识点：
- 卷积层（Conv2d）
- 池化层（Pooling）
- 批归一化（BatchNorm）
- Dropout正则化
- 完整CNN架构
- MNIST数据集

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

print("=" * 50)
print("CNN卷积神经网络 - MNIST手写数字识别")
print("=" * 50)

# ==================== 知识点1：卷积神经网络基础 ====================
print("""
知识点1：CNN基础
================

卷积神经网络由以下组件构成：
1. 卷积层（Conv2d）: 提取特征
2. 激活函数（ReLU）: 引入非线性
3. 池化层（Pooling）: 降采样，减少计算
4. 批归一化（BatchNorm）: 加速收敛
5. 全连接层（Linear）: 分类

优势：
- 局部连接：捕捉局部特征（边缘、纹理）
- 权重共享：减少参数数量
- 平移不变性：识别位置无关的特征
""")

# ==================== 知识点2：MNIST数据集 ====================
print("\n知识点2：MNIST数据集")
print("=" * 50)

print("""
MNIST数据集：
- 手写数字图像（0-9）
- 训练集：60,000张
- 测试集：10,000张
- 图像大小：28x28像素
- 单通道（灰度）
""")

# 数据变换
transform = transforms.Compose([
    transforms.ToTensor(),  # 转为张量，并归一化到[0,1]
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST的均值和标准差
])

# 下载并加载数据
print(">>> 加载MNIST数据集...")
train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

# DataLoader
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)

print(f"训练集大小: {len(train_dataset)}")
print(f"测试集大小: {len(test_dataset)}")
print(f"图像形状: {train_dataset[0][0].shape}")  # (1, 28, 28)
print(f"类别数: {len(train_dataset.classes)}")

# ==================== 知识点3：卷积层详解 ====================
print("\n知识点3：卷积层（Conv2d）")
print("=" * 50)

print("""
nn.Conv2d参数：
- in_channels: 输入通道数（如灰度图=1，RGB=3）
- out_channels: 输出通道数（卷积核数量）
- kernel_size: 卷积核大小（如3x3）
- stride: 步长（默认1）
- padding: 填充（默认0）

输出大小计算：
    H_out = (H_in + 2*padding - kernel_size) / stride + 1
""")

# 卷积层示例
conv_example = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
print(f"卷积层: {conv_example}")
print(f"权重形状: {conv_example.weight.shape}")  # (32, 1, 3, 3)
print(f"偏置形状: {conv_example.bias.shape}")    # (32,)

# 测试卷积
x = torch.randn(1, 1, 28, 28)  # batch=1, channel=1, 28x28
out = conv_example(x)
print(f"\n输入形状: {x.shape}")
print(f"输出形状: {out.shape}")  # (1, 32, 28, 28)，padding=1保持大小

# ==================== 知识点4：池化层 ====================
print("\n知识点4：池化层（Pooling）")
print("=" * 50)

print("""
池化层作用：
1. 降采样，减少计算量
2. 提取主要特征，增强平移不变性
3. 减少过拟合

常见类型：
- MaxPool2d: 取区域内的最大值
- AvgPool2d: 取区域内的平均值
""")

pool = nn.MaxPool2d(kernel_size=2, stride=2)
x = torch.randn(1, 32, 28, 28)
out = pool(x)
print(f"MaxPool2d(2, 2)")
print(f"输入: {x.shape}")
print(f"输出: {out.shape}")  # (1, 32, 14, 14)，尺寸减半

# ==================== 知识点5：定义CNN模型 ====================
print("\n知识点5：定义CNN模型")
print("=" * 50)


class CNN(nn.Module):
    """
    CNN架构：
    Conv -> ReLU -> MaxPool -> Conv -> ReLU -> MaxPool -> FC -> Dropout -> FC
    """

    def __init__(self):
        super(CNN, self).__init__()

        # 第一个卷积块
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        # 第二个卷积块
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        # Dropout
        self.dropout = nn.Dropout(0.25)

        # 全连接层
        # 经过两次池化，28x28 -> 14x14 -> 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)  # 10个数字类别

    def forward(self, x):
        # 第一个卷积块: 1x28x28 -> 32x28x28 -> 32x14x14
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)

        # 第二个卷积块: 32x14x14 -> 64x14x14 -> 64x7x7
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)

        # 展平: 64x7x7 = 3136
        x = x.view(x.size(0), -1)

        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


model = CNN()
print(f"模型结构:\n{model}")

# 计算参数量
total_params = sum(p.numel() for p in model.parameters())
print(f"\n总参数量: {total_params:,}")

# 测试前向传播
x = torch.randn(4, 1, 28, 28)
output = model(x)
print(f"\n测试输入: {x.shape}")
print(f"测试输出: {output.shape}")  # (4, 10)

# ==================== 知识点6：训练CNN ====================
print("\n知识点6：训练CNN")
print("=" * 50)

# 损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练函数

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()

    return total_loss / len(loader), 100. * correct / total


def test(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)

            total_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    return total_loss / len(loader), 100. * correct / total


# 训练（只训练3个epoch作为演示）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

model = model.to(device)

print("\n开始训练...")
for epoch in range(3):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    test_loss, test_acc = test(model, test_loader, criterion, device)

    print(f"Epoch {epoch+1}:")
    print(f"  训练: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
    print(f"  测试: Loss={test_loss:.4f}, Acc={test_acc:.2f}%")

# ==================== 知识点7：CNN架构变体 ====================
print("\n知识点7：CNN架构变体")
print("=" * 50)

print("""
经典CNN架构演进：
1. LeNet (1998): 5层，手写数字识别
2. AlexNet (2012): 8层，ImageNet冠军，深度学习兴起
3. VGG (2014): 16-19层，小卷积核(3x3)堆叠
4. ResNet (2015): 152+层，残差连接，解决梯度消失
5. EfficientNet (2019): 复合缩放，高效架构

设计原则：
- 小卷积核(3x3)替代大卷积核
- 使用批归一化加速收敛
- 适当使用Dropout防止过拟合
- 更深的网络配合残差连接
""")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 修改CNN架构，添加第三个卷积层，观察效果
2. 改变卷积核大小（如5x5），比较参数量和效果
3. 尝试不使用BatchNorm，观察训练速度和效果
4. 添加数据增强（随机旋转、平移），提高泛化能力
5. 可视化第一层卷积核学习到的特征

提示：
- 更多卷积层可以提取更复杂的特征
- BatchNorm通常能加速训练并提高稳定性
- 数据增强有助于防止过拟合
""")
