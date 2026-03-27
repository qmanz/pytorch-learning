"""
PyTorch 学习 - 第4课：神经网络基础（nn.Module）
================================================

知识点：
- nn.Module 类
- 定义网络结构
- 前向传播（forward）
- 层的组合
- 参数管理
- 模型的保存与加载（简介）

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn  # 神经网络模块
import torch.nn.functional as F  # 函数式接口

# ==================== 知识点1：nn.Module 基础 ====================
print("=" * 50)
print("1. nn.Module 类基础")
print("=" * 50)

# ----- 1.1 什么是 nn.Module -----
#
# nn.Module 是 PyTorch 中所有神经网络模块的基类：
# - 可以嵌套其他模块，构建复杂的网络结构
# - 自动跟踪所有可学习的参数
# - 提供了前向传播和反向传播的框架

print("""
nn.Module 的核心作用：
1. 封装网络层和参数
2. 自动注册和管理参数
3. 提供前向传播接口
4. 支持GPU转移和保存加载
""")

# ----- 1.2 定义一个简单的神经网络 -----
print(">>> 定义简单神经网络")


class SimpleNet(nn.Module):
    """
    一个简单的全连接神经网络
    输入层 -> 隐藏层 -> 输出层
    """

    def __init__(self, input_size, hidden_size, num_classes):
        """
        构造函数：定义网络的所有层

        参数:
            input_size: 输入特征维度
            hidden_size: 隐藏层神经元数量
            num_classes: 输出类别数量
        """
        # 调用父类构造函数（必须）
        super(SimpleNet, self).__init__()

        # 定义第一层：全连接层（线性变换）
        # 输入: input_size, 输出: hidden_size
        self.fc1 = nn.Linear(input_size, hidden_size)
        # 这是一个线性变换: y = x @ W^T + b
        # W 的形状是 (hidden_size, input_size)
        # b 的形状是 (hidden_size,)

        # 定义激活函数
        self.relu = nn.ReLU()
        # ReLU(x) = max(0, x)

        # 定义第二层：全连接层
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        """
        前向传播函数

        参数:
            x: 输入张量，形状为 (batch_size, input_size)

        返回:
            输出张量，形状为 (batch_size, num_classes)
        """
        out = self.fc1(x)    # 线性变换: batch_size x hidden_size
        out = self.relu(out)  # 激活: batch_size x hidden_size
        out = self.fc2(out)  # 线性变换: batch_size x num_classes
        return out


# 创建网络实例
model = SimpleNet(input_size=784, hidden_size=256, num_classes=10)
print(f"模型结构：\n{model}")

# ==================== 知识点2：网络参数 ====================
print("\n" + "=" * 50)
print("2. 网络参数管理")
print("=" * 50)

# ----- 2.1 查看所有参数 -----
print(">>> 查看模型参数")

# parameters() 返回所有可学习参数
print("模型参数列表：")
for name, param in model.named_parameters():
    print(f"  {name}: {param.shape}")

# ----- 2.2 参数统计 -----
print("\n>>> 参数数量统计")
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"总参数量: {total_params:,}")
print(f"可训练参数量: {trainable_params:,}")

# 手动计算验证
# fc1: 784 * 256 + 256 = 200,960
# fc2: 256 * 10 + 10 = 2,570
# 总计: 203,530
print(f"  → 手动验证: 784*256+256 + 256*10+10 = {784*256+256 + 256*10+10:,}")

# ----- 2.3 访问特定层的参数 -----
print("\n>>> 访问特定层参数")
print(f"fc1 权重形状: {model.fc1.weight.shape}")  # (256, 784)
print(f"fc1 偏置形状: {model.fc1.bias.shape}")    # (256,)

# ==================== 知识点3：前向传播 ====================
print("\n" + "=" * 50)
print("3. 前向传播")
print("=" * 50)

# ----- 3.1 单次前向传播 -----
print(">>> 单次前向传播")

# 创建输入数据（模拟4张28x28的图像展平后）
batch_size = 4
input_data = torch.randn(batch_size, 784)

# 前向传播
output = model(input_data)

print(f"输入形状: {input_data.shape}")
print(f"输出形状: {output.shape}")  # (4, 10)，每行是一个样本的10个类别分数
print(f"输出示例（第一个样本）:\n{output[0]}")

# ----- 3.2 使用激活函数获取概率 -----
print("\n>>> 转换为概率（Softmax）")
probs = F.softmax(output, dim=1)  # dim=1 表示对每一行做softmax
print(f"概率和: {probs[0].sum().item():.4f}")  # 应该接近1
print(f"预测类别: {probs.argmax(dim=1)}")  # 每行最大值的位置

# ==================== 知识点4：更复杂的网络结构 ====================
print("\n" + "=" * 50)
print("4. 更复杂的网络结构")
print("=" * 50)


class DeepNet(nn.Module):
    """
    一个更深的网络，展示层的组合方式
    """

    def __init__(self, input_size, hidden_sizes, num_classes, dropout=0.5):
        super(DeepNet, self).__init__()

        # 使用 ModuleList 管理多个层
        self.layers = nn.ModuleList()

        # 输入层到第一个隐藏层
        self.layers.append(nn.Linear(input_size, hidden_sizes[0]))

        # 隐藏层之间的连接
        for i in range(len(hidden_sizes) - 1):
            self.layers.append(nn.Linear(hidden_sizes[i], hidden_sizes[i+1]))

        # 输出层
        self.fc_out = nn.Linear(hidden_sizes[-1], num_classes)

        # Dropout层（用于正则化）
        self.dropout = nn.Dropout(dropout)

        # 批归一化层（可选）
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(size) for size in hidden_sizes
        ])

    def forward(self, x):
        # 遍历隐藏层
        for i, (layer, bn) in enumerate(zip(self.layers, self.batch_norms)):
            x = layer(x)
            x = bn(x)  # 批归一化
            x = F.relu(x)  # 使用函数式接口的激活函数
            x = self.dropout(x)  # Dropout

        # 输出层（通常不加激活，损失函数里会处理）
        x = self.fc_out(x)
        return x


# 创建深度网络
deep_model = DeepNet(
    input_size=784,
    hidden_sizes=[512, 256, 128],
    num_classes=10,
    dropout=0.3
)

print(f"深度网络结构：\n{deep_model}")
print(f"\n深度网络参数量: {sum(p.numel() for p in deep_model.parameters()):,}")

# ==================== 知识点5：函数式 vs 模块化接口 ====================
print("\n" + "=" * 50)
print("5. 模块化 vs 函数式接口")
print("=" * 50)

print("""
PyTorch 提供了两种使用层和激活函数的方式：

1. 模块化接口（nn.Module）：
   - 在 __init__ 中定义: self.relu = nn.ReLU()
   - 在 forward 中使用: x = self.relu(x)
   - 优点：可以保存状态，如 BatchNorm、Dropout 的训练/推理模式

2. 函数式接口（nn.functional）：
   - 直接调用: x = F.relu(x)
   - 适用于没有状态的运算（如激活函数）
   - 简洁，不需要在 __init__ 中定义

推荐实践：
- 有参数的层（Linear, Conv2d）使用模块化接口
- 无状态的激活函数使用函数式接口 F.relu 等
- Dropout、BatchNorm 等有状态的层使用模块化接口
""")


class BestPracticeNet(nn.Module):
    """推荐的最佳实践写法"""

    def __init__(self):
        super().__init__()
        # 有参数的层用模块化接口
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.bn1 = nn.BatchNorm2d(32)
        self.fc1 = nn.Linear(32 * 26 * 26, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # 激活函数用函数式接口
        x = F.relu(self.bn1(self.conv1(x)))
        x = x.view(x.size(0), -1)  # 展平
        x = F.relu(self.fc1(x))  # 激活函数用F.relu
        x = self.dropout(x)  # Dropout用模块化（有训练/推理区别）
        x = self.fc2(x)
        return x


# ==================== 知识点6：GPU 转移 ====================
print("\n" + "=" * 50)
print("6. 模型转移到 GPU")
print("=" * 50)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"可用设备: {device}")

# 转移模型到GPU（如果有）
model_gpu = model.to(device)
print(f"模型设备: {next(model_gpu.parameters()).device}")

# 注意：输入数据也需要转移到同一设备
if torch.cuda.is_available():
    input_gpu = torch.randn(4, 784).to(device)
    output_gpu = model_gpu(input_gpu)
    print(f"输入设备: {input_gpu.device}")
    print(f"输出设备: {output_gpu.device}")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 创建一个3层全连接网络，输入64维，输出10类，中间层分别为128和64
2. 计算你创建的模型的总参数量
3. 编写一个前向传播，输入batch_size=8，观察输出形状
4. 解释为什么 Dropout 和 BatchNorm 需要用模块化接口
5. 尝试将模型和输入数据都转移到GPU（如果可用）

提示：
- 参数量计算：对于 nn.Linear(in, out)，参数 = in*out + out
- 检查模型是否在GPU上：next(model.parameters()).device
""")
