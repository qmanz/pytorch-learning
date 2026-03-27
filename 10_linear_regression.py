"""
PyTorch 学习 - 第10课：线性回归实战
====================================

知识点：
- 线性回归原理
- 手动实现 vs PyTorch实现
- 数据生成与可视化
- 模型训练与评估
- 预测与结果分析

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 50)
print("线性回归实战")
print("=" * 50)

# ==================== 知识点1：线性回归原理 ====================
print("""
知识点1：线性回归原理
=====================

线性回归模型：
    y = w * x + b

其中：
- w: 权重（斜率）
- b: 偏置（截距）
- x: 输入特征
- y: 预测值

损失函数（MSE）：
    L = (1/N) * Σ(y_pred - y_true)²

优化目标：找到 w 和 b，使得 L 最小
""")

# 生成数据
print(">>> 生成模拟数据")
np.random.seed(42)
torch.manual_seed(42)

# 真实参数
true_w = 2.0
true_b = 1.0

# 生成数据点
n_samples = 100
X = np.random.randn(n_samples, 1)
y = true_w * X + true_b + np.random.randn(n_samples, 1) * 0.5  # 添加噪声

# 转换为PyTorch张量
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)

print(f"真实参数: w={true_w}, b={true_b}")
print(f"样本数: {n_samples}")
print(f"输入形状: {X_tensor.shape}")
print(f"输出形状: {y_tensor.shape}")

# ==================== 知识点2：手动实现 ====================
print("\n知识点2：手动实现梯度下降")
print("=" * 50)

print(">>> 不使用 nn.Module，纯张量操作")

# 初始化参数
w = torch.randn(1, requires_grad=True)
b = torch.randn(1, requires_grad=True)

print(f"初始参数: w={w.item():.4f}, b={b.item():.4f}")

# 超参数
learning_rate = 0.1
n_epochs = 100

# 训练
losses = []
for epoch in range(n_epochs):
    # 前向传播
    y_pred = X_tensor * w + b
    loss = ((y_pred - y_tensor) ** 2).mean()

    # 反向传播
    loss.backward()

    # 更新参数（不使用 optimizer）
    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad

    # 清零梯度
    w.grad.zero_()
    b.grad.zero_()

    losses.append(loss.item())

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}: w={w.item():.4f}, b={b.item():.4f}, loss={loss.item():.4f}")

print(f"\n最终参数: w={w.item():.4f} (真实={true_w}), b={b.item():.4f} (真实={true_b})")

# ==================== 知识点3：PyTorch实现 ====================
print("\n知识点3：使用 PyTorch 实现")
print("=" * 50)


class LinearRegressionModel(nn.Module):
    """线性回归模型"""

    def __init__(self):
        super().__init__()
        # 定义可学习参数
        self.linear = nn.Linear(1, 1)  # 输入1维，输出1维

    def forward(self, x):
        return self.linear(x)


# 创建模型、损失函数、优化器
model = LinearRegressionModel()
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

print(f"初始参数:")
print(f"  weight: {model.linear.weight.item():.4f}")
print(f"  bias: {model.linear.bias.item():.4f}")

# 训练
n_epochs = 100
losses_pytorch = []

for epoch in range(n_epochs):
    # 前向传播
    y_pred = model(X_tensor)
    loss = criterion(y_pred, y_tensor)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses_pytorch.append(loss.item())

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}: loss={loss.item():.4f}")

print(f"\n最终参数:")
print(f"  weight: {model.linear.weight.item():.4f} (真实={true_w})")
print(f"  bias: {model.linear.bias.item():.4f} (真实={true_b})")

# ==================== 知识点4：预测与评估 ====================
print("\n知识点4：预测与评估")
print("=" * 50)

# 生成测试数据
X_test = torch.linspace(-3, 3, 100).reshape(-1, 1)

# 预测
model.eval()
with torch.no_grad():
    y_pred = model(X_test)

# 计算评估指标
with torch.no_grad():
    y_train_pred = model(X_tensor)
    mse = ((y_train_pred - y_tensor) ** 2).mean().item()
    mae = (y_train_pred - y_tensor).abs().mean().item()
    r2 = 1 - ((y_train_pred - y_tensor) ** 2).sum() / ((y_tensor - y_tensor.mean()) ** 2).sum()

print(f"评估指标:")
print(f"  MSE (均方误差): {mse:.4f}")
print(f"  MAE (平均绝对误差): {mae:.4f}")
print(f"  R² (决定系数): {r2.item():.4f}")
print(f"    → R²=1 表示完美拟合，R²=0 表示和均值一样，R²<0 表示比均值还差")

# ==================== 知识点5：多变量线性回归 ====================
print("\n知识点5：多变量线性回归")
print("=" * 50)

print(">>> 多变量线性回归: y = w1*x1 + w2*x2 + w3*x3 + b")

# 生成多变量数据
n_samples = 200
n_features = 3

X_multi = torch.randn(n_samples, n_features)
true_weights = torch.tensor([[2.0], [-1.0], [0.5]])
true_bias = 1.0

y_multi = X_multi @ true_weights + true_bias + torch.randn(n_samples, 1) * 0.3

print(f"特征数: {n_features}")
print(f"真实权重: {true_weights.squeeze().tolist()}")
print(f"真实偏置: {true_bias}")


class MultiLinearRegression(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)


# 训练多变量模型
model_multi = MultiLinearRegression(n_features)
optimizer_multi = torch.optim.Adam(model_multi.parameters(), lr=0.05)
criterion = nn.MSELoss()

for epoch in range(200):
    y_pred = model_multi(X_multi)
    loss = criterion(y_pred, y_multi)

    optimizer_multi.zero_grad()
    loss.backward()
    optimizer_multi.step()

    if (epoch + 1) % 40 == 0:
        print(f"Epoch {epoch+1}: loss={loss.item():.4f}")

print(f"\n学习到的参数:")
print(f"  权重: {model_multi.linear.weight.squeeze().detach().tolist()}")
print(f"  偏置: {model_multi.linear.bias.item():.4f}")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 修改学习率，观察收敛速度的变化
2. 改变噪声的大小（目前标准差=0.5），观察拟合效果
3. 实现一个多项式回归（如 y = w1*x + w2*x² + b）
4. 用不同的优化器（SGD, Adam, RMSprop）训练，比较效果
5. 添加正则化（L2），观察对参数的影响

提示：
- 学习率过大可能导致震荡，过小收敛慢
- 噪声越大，拟合越困难，R² 越低
- Adam 通常收敛更快，但 SGD 可能找到更好的最终解
""")
