"""
PyTorch 学习 - 第15课：学习率调度
==================================

知识点：
- 学习率衰减原理
- StepLR / ExponentialLR
- ReduceLROnPlateau
- CosineAnnealingLR
- OneCycleLR
- Warmup策略

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import *
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 50)
print("学习率调度")
print("=" * 50)

# ==================== 知识点1：为什么需要学习率调度 ====================
print("""
知识点1：为什么需要学习率调度？
================================

学习率太大：
- 训练不稳定，可能震荡或发散
- 可能跳过最优解

学习率太小：
- 收敛速度慢
- 可能陷入局部最优

解决方案：
- 初期使用较大学习率快速收敛
- 后期减小学习率精细调整
""")

# ==================== 知识点2：StepLR ====================
print("\n知识点2：StepLR（阶梯衰减）")
print("=" * 50)

print("""
StepLR：每隔step_size个epoch，学习率乘以gamma

lr = lr * gamma^(epoch // step_size)
""")

# 模拟
model = nn.Linear(10, 2)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

print(">>> StepLR(step_size=10, gamma=0.1)")
print(f"初始学习率: {optimizer.param_groups[0]['lr']}")

lrs = []
for epoch in range(50):
    lrs.append(optimizer.param_groups[0]['lr'])
    scheduler.step()

print(f"Epoch 0:  lr = {lrs[0]}")
print(f"Epoch 10: lr = {lrs[10]}")
print(f"Epoch 20: lr = {lrs[20]}")
print(f"Epoch 30: lr = {lrs[30]}")

# ==================== 知识点3：ExponentialLR ====================
print("\n知识点3：ExponentialLR（指数衰减）")
print("=" * 50)

print("""
ExponentialLR：每个epoch都衰减

lr = lr * gamma^epoch
""")

model = nn.Linear(10, 2)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = ExponentialLR(optimizer, gamma=0.95)

print(">>> ExponentialLR(gamma=0.95)")
lrs_exp = []
for epoch in range(50):
    lrs_exp.append(optimizer.param_groups[0]['lr'])
    scheduler.step()

print(f"Epoch 0:  lr = {lrs_exp[0]:.6f}")
print(f"Epoch 10: lr = {lrs_exp[10]:.6f}")
print(f"Epoch 20: lr = {lrs_exp[20]:.6f}")

# ==================== 知识点4：ReduceLROnPlateau ====================
print("\n知识点4：ReduceLROnPlateau（自适应衰减）")
print("=" * 50)

print("""
ReduceLROnPlateau：当验证指标不再改善时衰减学习率

参数：
- mode: 'min' 或 'max'
- factor: 衰减因子
- patience: 容忍多少个epoch不改善
- verbose: 是否打印信息
""")

model = nn.Linear(10, 2)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,
    patience=5,
    verbose=True
)

print(">>> ReduceLROnPlateau(mode='min', factor=0.5, patience=5)")

# 模拟训练
print("\n模拟训练过程（损失先降后平）：")
for epoch in range(20):
    # 模拟损失
    if epoch < 10:
        loss = 1.0 / (epoch + 1)
    else:
        loss = 0.1  # 不再改善

    print(f"Epoch {epoch}: loss = {loss:.4f}, lr = {optimizer.param_groups[0]['lr']:.6f}")
    scheduler.step(loss)

# ==================== 知识点5：CosineAnnealingLR ====================
print("\n知识点5：CosineAnnealingLR（余弦退火）")
print("=" * 50)

print("""
CosineAnnealingLR：余弦曲线衰减

lr = eta_min + (lr_initial - eta_min) * (1 + cos(pi * epoch / T_max)) / 2

特点：
- 平滑衰减
- 常用于图像分类
""")

model = nn.Linear(10, 2)
optimizer = optim.SGD(model.parameters(), lr=0.1)
scheduler = CosineAnnealingLR(optimizer, T_max=20, eta_min=0.001)

print(">>> CosineAnnealingLR(T_max=20, eta_min=0.001)")
lrs_cos = []
for epoch in range(50):
    lrs_cos.append(optimizer.param_groups[0]['lr'])
    scheduler.step()

print(f"Epoch 0:  lr = {lrs_cos[0]:.6f}")
print(f"Epoch 10: lr = {lrs_cos[10]:.6f}")
print(f"Epoch 20: lr = {lrs_cos[20]:.6f} (最小值)")
print(f"Epoch 30: lr = {lrs_cos[30]:.6f}")

# ==================== 知识点6：OneCycleLR ====================
print("\n知识点6：OneCycleLR（单周期学习率）")
print("=" * 50)

print("""
OneCycleLR：先上升后下降一个周期

特点：
- 初期warmup，快速找到合适方向
- 中期最大学习率，快速收敛
- 后期小学习率，精细调整

Super Convergence论文提出，训练更快效果更好
""")

model = nn.Linear(10, 2)
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 模拟dataloader
batch_size = 32
dataset_size = 1000
steps_per_epoch = dataset_size // batch_size  # 31

scheduler = OneCycleLR(
    optimizer,
    max_lr=0.1,
    steps_per_epoch=steps_per_epoch,
    epochs=10,
    pct_start=0.3,  # 30%时间用于上升
    anneal_strategy='cos'  # 余弦退火
)

print(">>> OneCycleLR(max_lr=0.1, epochs=10)")
lrs_one = []
for epoch in range(10):
    for batch in range(steps_per_epoch):
        lrs_one.append(optimizer.param_groups[0]['lr'])
        scheduler.step()

print(f"总步数: {len(lrs_one)}")
print(f"初始 lr: {lrs_one[0]:.6f}")
print(f"最大 lr: {max(lrs_one):.6f}")
print(f"最终 lr: {lrs_one[-1]:.6f}")

# ==================== 知识点7：LambdaLR（自定义）====================
print("\n知识点7：LambdaLR（自定义学习率）")
print("=" * 50)

print("""
LambdaLR：使用自定义函数计算学习率
""")

model = nn.Linear(10, 2)
optimizer = optim.SGD(model.parameters(), lr=0.1)

# 自定义学习率函数：前5个epoch线性增加，之后保持不变

def lr_lambda(epoch):
    if epoch < 5:
        return epoch / 5  # 0, 0.2, 0.4, 0.6, 0.8
    else:
        return 1.0


scheduler = LambdaLR(optimizer, lr_lambda)

print(">>> LambdaLR (Warmup 5 epochs)")
lrs_lambda = []
for epoch in range(15):
    lrs_lambda.append(optimizer.param_groups[0]['lr'])
    scheduler.step()

print(f"Epoch 0: lr = {lrs_lambda[0]:.6f} (Warmup)")
print(f"Epoch 3: lr = {lrs_lambda[3]:.6f} (Warmup)")
print(f"Epoch 5: lr = {lrs_lambda[5]:.6f} (达到最大)")
print(f"Epoch 10: lr = {lrs_lambda[10]:.6f}")

# ==================== 知识点8：Warmup策略 ====================
print("\n知识点8：学习率Warmup")
print("=" * 50)

print("""
Warmup：训练初期从小学习率逐渐增大

原因：
- 初期参数随机，梯度可能不稳定
- 避免大的随机梯度破坏预训练权重
- 常用于大batch训练或微调

实现方式：
1. Linear warmup: 线性增加
2. Constant warmup: 恒定小学习率
3. Cosine warmup: 余弦增加
""")


class WarmupScheduler:
    """带Warmup的学习率调度器"""

    def __init__(self, optimizer, warmup_steps, base_scheduler):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.base_scheduler = base_scheduler
        self.current_step = 0
        self.base_lr = optimizer.param_groups[0]['lr']

    def step(self):
        self.current_step += 1

        if self.current_step <= self.warmup_steps:
            # Warmup阶段：线性增加
            lr = self.base_lr * (self.current_step / self.warmup_steps)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
        else:
            # 正常调度
            self.base_scheduler.step()

    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']


# 使用示例
print(">>> Warmup + StepLR 示例")
model = nn.Linear(10, 2)
optimizer = optim.SGD(model.parameters(), lr=0.1)
base_scheduler = StepLR(optimizer, step_size=10, gamma=0.1)
warmup_scheduler = WarmupScheduler(optimizer, warmup_steps=5, base_scheduler=base_scheduler)

for epoch in range(20):
    print(f"Epoch {epoch}: lr = {warmup_scheduler.get_lr():.6f}")
    warmup_scheduler.step()

# ==================== 知识点9：完整使用示例 ====================
print("\n知识点9：完整训练中的使用")
print("=" * 50)

print("""
# 完整训练流程
model = MyModel()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=5)

for epoch in range(num_epochs):
    # 训练
    model.train()
    train_loss = 0
    for data, target in train_loader:
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # 验证
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for data, target in val_loader:
            output = model(data)
            loss = criterion(output, target)
            val_loss += loss.item()

    # 更新学习率（传入验证损失）
    scheduler.step(val_loss)

    print(f"Epoch {epoch}: train_loss={train_loss:.4f}, "
          f"val_loss={val_loss:.4f}, lr={optimizer.param_groups[0]['lr']:.6f}")
""")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 实现一个训练循环，使用StepLR每10个epoch衰减0.5
2. 使用CosineAnnealingLR训练50个epoch，观察学习率变化
3. 实现带5个epoch warmup的调度器
4. 对比有学习率调度和没有的学习效果
5. 尝试OneCycleLR，比较收敛速度

推荐组合：
- 图像分类：CosineAnnealingLR 或 OneCycleLR
- 微调预训练模型：Warmup + Linear decay
- 一般任务：ReduceLROnPlateau
""")
