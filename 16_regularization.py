"""
PyTorch 学习 - 第16课：正则化技术
==================================

知识点：
- 过拟合与欠拟合
- L1/L2正则化（权重衰减）
- Dropout
- Batch Normalization
- 早停（Early Stopping）
- 数据增强

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

print("=" * 50)
print("正则化技术")
print("=" * 50)

# ==================== 知识点1：过拟合与欠拟合 ====================
print("""
知识点1：过拟合与欠拟合
========================

欠拟合（Underfitting）：
- 训练损失高
- 模型过于简单，无法捕捉数据模式
- 解决方案：增加模型复杂度，训练更久

过拟合（Overfitting）：
- 训练损失低，但验证损失高
- 模型记住了训练数据，泛化能力差
- 解决方案：正则化

如何判断：
- 训练准确率 >> 验证准确率 → 过拟合
- 训练准确率 ≈ 验证准确率 → 正常
- 两者都很低 → 欠拟合
""")

# ==================== 知识点2：L2正则化（权重衰减）====================
print("\n知识点2：L2正则化（Weight Decay）")
print("=" * 50)

print("""
L2正则化：在损失函数中加入权重的平方和

L_total = L_data + λ * Σ(w²)

效果：
- 惩罚大的权重值
- 使权重趋向于小值
- 减小模型复杂度

在PyTorch中：
- optimizer = SGD(model.parameters(), lr=0.01, weight_decay=1e-4)
- weight_decay 就是 λ
- 只对权重生效，不对偏置生效
""")


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(100, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


# 无正则化
model_no_reg = SimpleModel()
optimizer_no_reg = optim.SGD(model_no_reg.parameters(), lr=0.01)

# 有L2正则化
model_l2 = SimpleModel()
optimizer_l2 = optim.SGD(model_l2.parameters(), lr=0.01, weight_decay=1e-4)

print(f"无正则化优化器: {optimizer_no_reg}")
print(f"有L2正则化优化器: weight_decay=1e-4")

# 权重对比（训练后）
print("\n>>> 训练后的权重对比")

for epoch in range(100):
    # 模拟训练
    x = torch.randn(32, 100)
    y = torch.randint(0, 10, (32,))

    # 无正则化
    optimizer_no_reg.zero_grad()
    out = model_no_reg(x)
    loss = nn.CrossEntropyLoss()(out, y)
    loss.backward()
    optimizer_no_reg.step()

    # 有L2
    optimizer_l2.zero_grad()
    out = model_l2(x)
    loss = nn.CrossEntropyLoss()(out, y)
    loss.backward()
    optimizer_l2.step()

# 比较权重范数
w1_no_reg = model_no_reg.fc1.weight.norm().item()
w1_l2 = model_l2.fc1.weight.norm().item()

print(f"无正则化 - 第一层权重范数: {w1_no_reg:.4f}")
print(f"有L2正则 - 第一层权重范数: {w1_l2:.4f}")
print(f"  → L2正则化使权重更小")

# ==================== 知识点3：Dropout ====================
print("\n知识点3：Dropout（随机失活）")
print("=" * 50)

print("""
Dropout：训练时随机将一部分神经元输出置为0

原理：
- 防止神经元共适应
- 训练多个子网络，集成学习效果
- 测试时自动调整输出比例

参数：
- p: 丢弃概率（如0.5表示50%的神经元会被丢弃）

注意事项：
- 只在训练时生效（model.train()）
- 测试时自动关闭（model.eval()）
- 通常放在全连接层后
""")


class ModelWithDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(100, 50)
        self.dropout = nn.Dropout(p=0.5)  # 50%丢弃率
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)  # 训练时随机丢弃，测试时关闭
        return self.fc2(x)


model_dropout = ModelWithDropout()
print(f"模型结构:\n{model_dropout}")

# 演示Dropout效果
print("\n>>> Dropout效果演示")
x = torch.randn(1, 100)

model_dropout.train()  # 训练模式
out_train = model_dropout.fc1(x)
out_dropped = model_dropout.dropout(out_train)
print(f"输入: {out_train[0, :5]}")
print(f"Dropout后: {out_dropped[0, :5]}")
print(f"被置0的比例: {(out_dropped == 0).float().mean().item():.2%}")

model_dropout.eval()  # 评估模式
out_eval = model_dropout.dropout(out_train)
print(f"\n评估模式: {out_eval[0, :5]}")
print(f"  → 评估时Dropout自动关闭，但输出乘以(1-p)")

# ==================== 知识点4：Batch Normalization ====================
print("\n知识点4：批归一化（Batch Normalization）")
print("=" * 50)

print("""
Batch Normalization：对每个batch的数据进行归一化

公式：
    x̂ = (x - μ_batch) / √(σ²_batch + ε)
    y = γ * x̂ + β

作用：
- 加速收敛
- 允许使用更大学习率
- 减少对初始化的依赖
- 有轻微正则化效果

使用位置：
- 卷积层后：nn.BatchNorm2d(num_features)
- 全连接层后：nn.BatchNorm1d(num_features)
""")


class ModelWithBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(100, 50)
        self.bn1 = nn.BatchNorm1d(50)  # 批归一化
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)  # 批归一化
        x = torch.relu(x)
        return self.fc2(x)


model_bn = ModelWithBN()
print(f"带BN的模型:\n{model_bn}")

# BN的统计数据
print("\n>>> BN的统计量")
print(f"running_mean: {model_bn.bn1.running_mean[:5]}")
print(f"running_var: {model_bn.bn1.running_var[:5]}")
print(f"  → 训练时累积，推理时使用")

# ==================== 知识点5：L1正则化 ====================
print("\n知识点5：L1正则化（稀疏性）")
print("=" * 50)

print("""
L1正则化：
    L_total = L_data + λ * Σ|w|

效果：
- 产生稀疏权重（很多权重变为0）
- 可用于特征选择

PyTorch不直接支持L1，需要手动实现：
""")


class L1Regularization:
    """L1正则化"""

    def __init__(self, lambda_l1=1e-5):
        self.lambda_l1 = lambda_l1

    def __call__(self, model):
        l1_loss = 0
        for param in model.parameters():
            l1_loss += torch.sum(torch.abs(param))
        return self.lambda_l1 * l1_loss


# 使用L1正则化
model_l1 = SimpleModel()
optimizer = optim.SGD(model_l1.parameters(), lr=0.01)
l1_reg = L1Regularization(lambda_l1=1e-5)

# 训练步骤示例
x = torch.randn(32, 100)
y = torch.randint(0, 10, (32,))

optimizer.zero_grad()
output = model_l1(x)
loss = nn.CrossEntropyLoss()(output, y)
loss = loss + l1_reg(model_l1)  # 添加L1正则
loss.backward()
optimizer.step()

print(f"带L1正则的总损失: {loss.item():.4f}")

# ==================== 知识点6：综合正则化策略 ====================
print("\n知识点6：综合正则化策略")
print("=" * 50)


class WellRegularizedModel(nn.Module):
    """
    良好正则化的模型示例
    """

    def __init__(self, input_size, hidden_size, num_classes, dropout=0.5):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, num_classes)

        # 权重初始化
        self._initialize_weights()

    def _initialize_weights(self):
        """He初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


model_regularized = WellRegularizedModel(100, 50, 10, dropout=0.5)
optimizer = optim.Adam(
    model_regularized.parameters(),
    lr=0.001,
    weight_decay=1e-4  # L2正则
)

print(f"正则化模型结构:\n{model_regularized}")
print(f"优化器: Adam with weight_decay=1e-4")

# ==================== 知识点7：早停 ====================
print("\n知识点7：早停（Early Stopping）")
print("=" * 50)

print("""
早停：当验证损失不再下降时，提前结束训练

实现：
- 监控验证损失
- 耐心计数器（patience）
- 保存最佳模型
""")


class EarlyStopping:
    """早停实现"""

    def __init__(self, patience=7, min_delta=0, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, score, model):
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
            return False

        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

    def save_checkpoint(self, model):
        """保存最佳模型"""
        self.best_model_state = model.state_dict().copy()

    def load_best(self, model):
        """加载最佳模型"""
        model.load_state_dict(self.best_model_state)


# 使用示例
print(">>> 早停使用示例")
early_stopping = EarlyStopping(patience=5, mode='min')

# 模拟训练过程
model = SimpleModel()
for epoch in range(20):
    # 模拟验证损失（先降后升）
    val_loss = 1.0 / (epoch + 1) if epoch < 10 else 0.1 + (epoch - 10) * 0.02

    if early_stopping(val_loss, model):
        print(f"早停触发！Epoch {epoch}")
        break

    print(f"Epoch {epoch}: val_loss = {val_loss:.4f}, counter = {early_stopping.counter}")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 比较weight_decay=0和weight_decay=1e-4的权重范数差异
2. 在模型中添加Dropout，比较训练和验证的准确率差距
3. 实现一个使用BatchNorm的CNN，观察收敛速度
4. 尝试不同的dropout率（0.2, 0.5, 0.7），比较效果
5. 实现完整的早停机制并应用到训练中

正则化使用建议：
┌─────────────────────────────────────────┐
│  技巧          │  推荐用法              │
├─────────────────────────────────────────┤
│  Weight Decay  │  一般设为1e-4~1e-5     │
│  Dropout       │  全连接层用0.5         │
│  BatchNorm     │  卷积/全连接层后都加   │
│  Early Stop    │  patience=5~10         │
└─────────────────────────────────────────┘
""")
