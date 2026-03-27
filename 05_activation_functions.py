"""
PyTorch 学习 - 第5课：激活函数详解
====================================

知识点：
- 激活函数的作用
- Sigmoid 与 Tanh
- ReLU 及其变体
- Softmax
- 如何选择激活函数
- 激活函数的梯度特性

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 50)
print("激活函数详解")
print("=" * 50)

# ==================== 知识点1：为什么需要激活函数 ====================
print("""
知识点1：为什么需要激活函数？
==============================

没有激活函数的神经网络只是一个线性模型：
    y = W2 * (W1 * x + b1) + b2 = (W2*W1) * x + (W2*b1+b2)

多层线性变换等价于单层线性变换！

激活函数引入非线性，使网络能够学习复杂的模式：
    y = W2 * activation(W1 * x + b1) + b2

这就是神经网络强大的原因 - 万能逼近定理。
""")

# ==================== 知识点2：Sigmoid ====================
print("\n知识点2：Sigmoid 激活函数")
print("=" * 50)

print("""
Sigmoid: σ(x) = 1 / (1 + e^(-x))

特性：
- 输出范围 (0, 1)
- S形曲线，平滑可导
- 历史上常用于二分类输出层

问题：
1. 梯度消失：当 |x| 较大时，梯度接近0
2. 输出不是0均值（总是正数）
3. 计算包含指数，较慢
""")


# 可视化函数
def plot_activation(activation_fn, name, x_range=(-5, 5)):
    """绘制激活函数及其导数"""
    x = torch.linspace(x_range[0], x_range[1], 1000, requires_grad=True)
    y = activation_fn(x)

    # 计算梯度
    y.sum().backward()
    grad = x.grad

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # 激活函数
    ax1.plot(x.detach().numpy(), y.detach().numpy(), 'b-', linewidth=2)
    ax1.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax1.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    ax1.grid(True, alpha=0.3)
    ax1.set_title(f'{name} 激活函数')
    ax1.set_xlabel('x')
    ax1.set_ylabel(f'{name}(x)')

    # 导数
    ax2.plot(x.detach().numpy(), grad.numpy(), 'r-', linewidth=2)
    ax2.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax2.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    ax2.grid(True, alpha=0.3)
    ax2.set_title(f'{name} 的导数')
    ax2.set_xlabel('x')
    ax2.set_ylabel(f"{name}'(x)")

    plt.tight_layout()
    return fig


# Sigmoid 示例
x = torch.tensor([-2.0, 0.0, 2.0])
sigmoid = nn.Sigmoid()
print(f"Sigmoid 示例:")
print(f"  x = {x}")
print(f"  sigmoid(x) = {sigmoid(x)}")
print(f"  验证：sigmoid(0) = 1/(1+1) = 0.5")

# ==================== 知识点3：Tanh ====================
print("\n知识点3：Tanh 激活函数")
print("=" * 50)

print("""
Tanh: tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))

特性：
- 输出范围 (-1, 1)
- 0均值输出（优于Sigmoid）
- 仍然存在梯度消失问题
- 计算包含指数

适用场景：
- RNN/LSTM 中的门控机制
- 需要0均值输出的场景
""")

tanh = nn.Tanh()
print(f"Tanh 示例:")
print(f"  x = {x}")
print(f"  tanh(x) = {tanh(x)}")
print(f"  验证：tanh(0) = 0")

# ==================== 知识点4：ReLU ====================
print("\n知识点4：ReLU 激活函数（最常用）")
print("=" * 50)

print("""
ReLU: f(x) = max(0, x)

特性：
- 正数部分恒等，负数部分为0
- 计算简单，没有指数运算
- 缓解梯度消失问题（正数部分梯度为1）
- 可能产生"神经元死亡"（Dead ReLU）

为什么最常用？
1. 计算高效
2. 加速收敛
3. 引入稀疏性（负数输出为0）

问题：
- Dead ReLU：某些神经元可能永远不被激活
- 不是0均值输出
""")

relu = nn.ReLU()
print(f"ReLU 示例:")
print(f"  x = {x}")
print(f"  relu(x) = {relu(x)}")

# Dead ReLU 示例
print(f"\nDead ReLU 示例:")
x_dead = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], requires_grad=True)
y_dead = relu(x_dead * 10 - 5)  # 大部分输入会是负数
print(f"  输入: {x_dead}")
print(f"  经过 (x*10-5) 后: {x_dead * 10 - 5}")
print(f"  ReLU 输出: {y_dead}")
print(f"  → 前两个神经元输出为0，如果权重不再更新，就"死亡"了")

# ==================== 知识点5：ReLU 变体 ====================
print("\n知识点5：ReLU 变体")
print("=" * 50)

print("""
1. Leaky ReLU: f(x) = max(αx, x)，其中 α 很小（如0.01）
   - 解决 Dead ReLU 问题
   - 负数部分有小斜率

2. PReLU: Parametric ReLU，α 是可学习的参数
   - 自适应地调整负斜率

3. ELU: f(x) = x (x>0), α(e^x-1) (x<=0)
   - 平滑负数部分
   - 输出均值更接近0

4. GELU: 高斯误差线性单元，BERT等Transformer模型使用
   - 更平滑的ReLU变体
""")

x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

print(f"\n各种激活函数对比：")
print(f"输入: {x}")
print(f"ReLU:       {F.relu(x)}")
print(f"LeakyReLU:  {F.leaky_relu(x, negative_slope=0.1)}")
print(f"ELU:        {F.elu(x, alpha=1.0)}")
print(f"GELU:       {F.gelu(x)}")

# ==================== 知识点6：Softmax ====================
print("\n知识点6：Softmax 激活函数")
print("=" * 50)

print("""
Softmax: σ(x_i) = e^(x_i) / Σ_j e^(x_j)

特性：
- 将任意实数向量转换为概率分布
- 输出之和为1
- 放大差异（指数函数）

用途：
- 多分类问题的输出层
- 与交叉熵损失函数配合使用

注意：
- 通常不在隐藏层使用
- 计算时数值稳定性很重要
""")

logits = torch.tensor([2.0, 1.0, 0.1])
softmax = nn.Softmax(dim=0)
probs = softmax(logits)

print(f"Softmax 示例:")
print(f"  输入（logits）: {logits}")
print(f"  Softmax 输出: {probs}")
print(f"  概率之和: {probs.sum().item():.4f}")

# 数值稳定性
print(f"\n数值稳定性示例:")
logits_large = torch.tensor([1000.0, 1001.0, 1002.0])
try:
    # 直接计算可能溢出
    probs_direct = torch.exp(logits_large) / torch.exp(logits_large).sum()
    print(f"直接计算: {probs_direct}")
except:
    print("直接计算可能溢出！")

# PyTorch的实现会处理数值稳定性
probs_stable = F.softmax(logits_large, dim=0)
print(f"PyTorch稳定计算: {probs_stable}")

# ==================== 知识点7：如何选择激活函数 ====================
print("\n知识点7：激活函数选择指南")
print("=" * 50)

print("""
隐藏层选择：
┌─────────────────────────────────────────────────┐
│  ReLU（默认首选）                                │
│  - 简单、快速、效果好                            │
│  - 如果不工作，尝试 Leaky ReLU 或 ELU           │
│  - 深度网络可以尝试 GELU 或 Swish                │
└─────────────────────────────────────────────────┘

输出层选择：
┌─────────────────────────────────────────────────┐
│  二分类: Sigmoid  + BCELoss                     │
│  多分类: Softmax  + CrossEntropyLoss            │
│  回归:   无激活（或根据输出范围选择）            │
│  - 输出>0: ReLU                                 │
│  - 输出在[a,b]: Sigmoid 后缩放到[a,b]           │
│  - 任意范围: 无激活（线性输出）                  │
└─────────────────────────────────────────────────┘

特殊场景：
- RNN/LSTM: Tanh 和 Sigmoid 用于门控
- Transformer: GELU
""")

# ==================== 知识点8：PyTorch 中使用方式 ====================
print("\n知识点8：PyTorch 中的使用方式")
print("=" * 50)

print("""
方式1：模块化接口（nn.Module）
    class Net(nn.Module):
        def __init__(self):
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(x)

方式2：函数式接口（推荐用于激活函数）
    import torch.nn.functional as F

    def forward(self, x):
        return F.relu(x)

方式3：直接调用（简单场景）
    x = torch.relu(x)
""")

# 代码演示
print("\n代码演示：")
x = torch.randn(2, 5)

# 方式1
relu_module = nn.ReLU()
out1 = relu_module(x)

# 方式2
out2 = F.relu(x)

# 方式3
out3 = torch.relu(x)

print(f"三种方式结果相同: {torch.allclose(out1, out2) and torch.allclose(out2, out3)}")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 计算 ReLU 在 x = -1, 0, 1 处的导数
2. 解释为什么 Sigmoid 会导致梯度消失
3. Softmax([1, 1, 1]) 的输出是什么？解释原因
4. 在以下场景选择合适的激活函数：
   a) 隐藏层，想要避免 Dead ReLU
   b) 二分类问题的输出层
   c) 多分类问题的输出层
   d) 回归问题，输出范围在 [0, 1]
5. 实现一个带 Leaky ReLU 的简单神经网络

答案：
""")

# 练习3答案
print(f"练习3答案: {F.softmax(torch.tensor([1.0, 1.0, 1.0]), dim=0)}")
print("  → 输出相等，因为输入相等")
