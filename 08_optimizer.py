"""
PyTorch 学习 - 第8课：优化器（Optimizer）
==========================================

知识点：
- 梯度下降原理
- SGD、Momentum
- Adam、AdamW
- 学习率设置
- 参数组（Param Groups）
- 学习率调度简介

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import torch.optim as optim

print("=" * 50)
print("优化器详解")
print("=" * 50)

# ==================== 知识点1：梯度下降基础 ====================
print("""
知识点1：梯度下降原理
=====================

梯度下降是神经网络训练的核心算法：

    θ_new = θ_old - lr * ∇L(θ)

其中：
- θ: 模型参数
- lr: 学习率（Learning Rate）
- ∇L(θ): 损失函数对参数的梯度

目标：找到使损失函数最小的参数值
""")

# 简单的梯度下降演示
print(">>> 简单梯度下降演示")
x = torch.tensor([5.0], requires_grad=True)
lr = 0.1

print(f"目标：最小化 f(x) = (x - 3)²")
print(f"初始值：x = {x.item():.4f}")

for step in range(10):
    loss = (x - 3) ** 2
    loss.backward()

    with torch.no_grad():
        x -= lr * x.grad
    x.grad.zero_()

    if step % 2 == 0:
        print(f"Step {step}: x = {x.item():.4f}, loss = {loss.item():.4f}")

# ==================== 知识点2：SGD ====================
print("\n知识点2：SGD（随机梯度下降）")
print("=" * 50)

print("""
SGD: Stochastic Gradient Descent

    θ = θ - lr * ∇L(θ; x_i, y_i)

两种形式：
1. Batch GD: 使用整个数据集计算梯度
2. SGD: 使用单个样本或小批量计算梯度

参数：
- lr: 学习率（必须设置）
- momentum: 动量系数（加速收敛，减少震荡）
- weight_decay: L2正则化系数
- dampening: 动量阻尼
- nesterov: 是否使用Nesterov动量
""")

# 创建简单的模型
model = nn.Linear(10, 2)

# SGD 优化器
optimizer = optim.SGD(
    model.parameters(),  # 要优化的参数
    lr=0.01,             # 学习率
    momentum=0.9,        # 动量
    weight_decay=1e-4    # L2正则化
)

print(f"优化器: {optimizer}")
print(f"参数数量: {sum(1 for _ in model.parameters())}")

# 模拟一次参数更新
print(f"\n>>> 模拟一次参数更新")

# 模拟前向传播
input_data = torch.randn(4, 10)
target = torch.randint(0, 2, (4,))

criterion = nn.CrossEntropyLoss()
output = model(input_data)
loss = criterion(output, target)

print(f"Loss: {loss.item():.4f}")

# 反向传播和优化
optimizer.zero_grad()   # 1. 清零梯度
loss.backward()         # 2. 计算梯度
optimizer.step()        # 3. 更新参数

print("参数更新完成")

# ==================== 知识点3：Momentum（动量）====================
print("\n知识点3：Momentum（动量）")
print("=" * 50)

print("""
Momentum 帮助加速SGD在相关方向上的收敛，抑制震荡：

    v_t = momentum * v_{t-1} + gradient
    θ = θ - lr * v_t

物理直觉：
- 想象一个球滚下山坡
- 动量相当于球的速度
- 在一致的方向上加速，在变化的方向上减速

优势：
- 加速收敛
- 减少震荡
- 有助于跳出局部最小值
""")

# Momentum 对比演示
print(">>> Momentum 效果对比")


def optimize_with(optimizer_class, lr, momentum, steps=50):
    """使用指定优化器优化一个简单的二次函数"""
    x = torch.tensor([5.0, 5.0], requires_grad=True)
    optimizer = optimizer_class([x], lr=lr, momentum=momentum)

    path = [x.detach().clone()]

    for _ in range(steps):
        loss = ((x - torch.tensor([1.0, 1.0])) ** 2).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        path.append(x.detach().clone())

    return path


# 对比不同动量
path_no_momentum = optimize_with(optim.SGD, lr=0.1, momentum=0.0)
path_with_momentum = optimize_with(optim.SGD, lr=0.1, momentum=0.9)

print(f"无动量: 初始距离={path_no_momentum[0].norm():.4f}, "
      f"最终距离={(path_no_momentum[-1] - torch.tensor([1.0, 1.0])).norm():.4f}")
print(f"有动量: 初始距离={path_with_momentum[0].norm():.4f}, "
      f"最终距离={(path_with_momentum[-1] - torch.tensor([1.0, 1.0])).norm():.4f}")
print("  → 动量通常能更快收敛")

# ==================== 知识点4：Adam 优化器 ====================
print("\n知识点4：Adam（自适应矩估计）")
print("=" * 50)

print("""
Adam = Adaptive Moment Estimation

结合了 Momentum 和 RMSprop 的优点：
- 一阶矩估计（均值）：类似动量
- 二阶矩估计（未中心化方差）：自适应学习率

更新公式：
    m_t = β1 * m_{t-1} + (1-β1) * g_t         # 一阶矩
    v_t = β2 * v_{t-1} + (1-β2) * g_t²        # 二阶矩
    m_hat = m_t / (1-β1^t)                    # 偏差修正
    v_hat = v_t / (1-β2^t)                    # 偏差修正
    θ = θ - lr * m_hat / (sqrt(v_hat) + ε)

默认参数：
- lr=0.001
- betas=(0.9, 0.999)
- eps=1e-8
""")

# Adam vs SGD
model_adam = nn.Linear(10, 2)
model_sgd = nn.Linear(10, 2)

# 复制相同权重
model_sgd.load_state_dict(model_adam.state_dict())

optimizer_adam = optim.Adam(model_adam.parameters(), lr=0.001)
optimizer_sgd = optim.SGD(model_sgd.parameters(), lr=0.01, momentum=0.9)

print("Adam 优化器:", optimizer_adam)
print("\nSGD 优化器:", optimizer_sgd)

# 对比
print(f"\n>>> Adam vs SGD 对比（50次迭代）")

losses_adam = []
losses_sgd = []

for _ in range(50):
    # Adam
    input_data = torch.randn(16, 10)
    target = torch.randint(0, 2, (16,))

    output = model_adam(input_data)
    loss = nn.CrossEntropyLoss()(output, target)
    optimizer_adam.zero_grad()
    loss.backward()
    optimizer_adam.step()
    losses_adam.append(loss.item())

    # SGD
    output = model_sgd(input_data)
    loss = nn.CrossEntropyLoss()(output, target)
    optimizer_sgd.zero_grad()
    loss.backward()
    optimizer_sgd.step()
    losses_sgd.append(loss.item())

print(f"Adam 最后损失: {losses_adam[-1]:.4f}")
print(f"SGD 最后损失: {losses_sgd[-1]:.4f}")
print("  → Adam 通常收敛更快，但 SGD 可能找到更好的最终解")

# ==================== 知识点5：常用优化器对比 ====================
print("\n知识点5：常用优化器对比")
print("=" * 50)

print("""
┌─────────────────────────────────────────────────────────┐
│                    优化器选择指南                        │
├─────────────┬───────────────────────────────────────────┤
│  优化器     │  特点                                      │
├─────────────┼───────────────────────────────────────────┤
│  SGD        │  经典，需要调学习率，可能收敛慢            │
│  SGD+Momentum│ 推荐，通常效果较好，需要调参              │
│  Adam       │  默认首选，自适应学习率，收敛快            │
│  AdamW      │  Adam + 正确的权重衰减，推荐使用           │
│  RMSprop    │  自适应学习率，适合RNN                     │
│  Adagrad    │  适合稀疏数据，但学习率单调递减            │
└─────────────┴───────────────────────────────────────────┘

推荐：
- 一般情况：AdamW (lr=1e-3, weight_decay=0.01)
- 追求最佳效果：SGD + Momentum（需要更多调参）
- 图像分类：通常 SGD + Momentum 效果更好
- NLP/Transformer：AdamW 是标准
""")

# ==================== 知识点6：参数组（Param Groups）====================
print("\n知识点6：参数组（Param Groups）")
print("=" * 50)

print("""
可以为不同参数设置不同的优化参数：
- 不同层使用不同学习率
- 某些层不更新（学习率=0）
- 预训练模型微调
""")

# 创建一个简单模型
class MultiLayerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(10, 20)
        self.layer2 = nn.Linear(20, 20)
        self.layer3 = nn.Linear(20, 2)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.layer3(x)


model = MultiLayerNet()

# 不同层使用不同学习率
optimizer = optim.SGD([
    {'params': model.layer1.parameters(), 'lr': 0.001},  # 第一层小学习率
    {'params': model.layer2.parameters(), 'lr': 0.01},   # 第二层大学习率
    {'params': model.layer3.parameters(), 'lr': 0.01},   # 第三层大学习率
], momentum=0.9)

print(f"参数组：")
for i, group in enumerate(optimizer.param_groups):
    print(f"  组 {i}: lr={group['lr']}")

# ==================== 知识点7：学习率调度 ====================
print("\n知识点7：学习率调度（Learning Rate Scheduling）")
print("=" * 50)

print("""
学习率调度在训练过程中调整学习率：

常见策略：
1. StepLR: 每隔一定步数衰减
2. ExponentialLR: 指数衰减
3. ReduceLROnPlateau: 验证损失不下降时衰减
4. CosineAnnealingLR: 余弦退火
5. OneCycleLR: 先升后降，一个周期
""")

# StepLR 示例
model = nn.Linear(10, 2)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

print(">>> StepLR 调度示例")
print(f"初始学习率: {optimizer.param_groups[0]['lr']}")

for epoch in range(35):
    # 训练代码...

    # 更新学习率
    if epoch > 0:
        scheduler.step()

    if epoch % 5 == 0:
        print(f"Epoch {epoch}: lr = {optimizer.param_groups[0]['lr']}")

print("  → 每10个epoch，学习率乘以0.1")

# ==================== 知识点8：完整使用流程 ====================
print("\n知识点8：完整的优化器使用流程")
print("=" * 50)

print("""
标准训练流程：

    # 1. 定义模型、损失函数、优化器
    model = MyModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

    for epoch in range(num_epochs):
        for batch_data, batch_labels in dataloader:
            # 2. 前向传播
            outputs = model(batch_data)
            loss = criterion(outputs, batch_labels)

            # 3. 反向传播和优化
            optimizer.zero_grad()   # 清零梯度
            loss.backward()         # 计算梯度
            optimizer.step()        # 更新参数

        # 4. 更新学习率
        scheduler.step()

注意事项：
1. optimizer.zero_grad() 必须在 backward() 之前
2. scheduler.step() 通常在 epoch 结束时调用
3. 验证时不需要 optimizer.step()
""")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 使用 SGD 优化器最小化函数 f(x) = (x-5)²，观察不同学习率的效果
2. 对比 Momentum=0 和 Momentum=0.9 的收敛速度
3. 解释 Adam 中的一阶矩和二阶矩分别代表什么
4. 为什么有时 SGD + Momentum 比 Adam 的最终效果更好？
5. 实现一个参数组，让预训练层学习率较小，新层学习率较大

提示：
- 学习率过大可能导致震荡或不收敛
- 学习率过小可能导致收敛慢
- 动量帮助加速收敛和减少震荡
""")
