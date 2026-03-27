"""
PyTorch 学习 - 第11课：逻辑回归分类实战
========================================

知识点：
- 逻辑回归原理
- Sigmoid激活与决策边界
- 二分类问题
- 多分类问题（Softmax）
- 评估指标（准确率、精确率、召回率）

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print("=" * 50)
print("逻辑回归分类实战")
print("=" * 50)

# ==================== 知识点1：逻辑回归原理 ====================
print("""
知识点1：逻辑回归原理
=====================

逻辑回归不是回归，而是分类算法！

模型：
    z = w·x + b
    p = σ(z) = 1 / (1 + exp(-z))

其中 p 是样本属于正类的概率。

决策规则：
    if p >= 0.5: 预测为类1
    if p < 0.5:  预测为类0

损失函数（二元交叉熵）：
    L = -[y*log(p) + (1-y)*log(1-p)]
""")

# 生成二分类数据
print(">>> 生成二分类数据")
np.random.seed(42)
torch.manual_seed(42)

n_samples = 200

# 类别0：中心在(2, 2)
X_class0 = np.random.randn(n_samples // 2, 2) + np.array([2, 2])
y_class0 = np.zeros(n_samples // 2)

# 类别1：中心在(-2, -2)
X_class1 = np.random.randn(n_samples // 2, 2) + np.array([-2, -2])
y_class1 = np.ones(n_samples // 2)

# 合并数据
X = np.vstack([X_class0, X_class1])
y = np.hstack([y_class0, y_class1])

# 转换为张量
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

print(f"样本数: {n_samples}")
print(f"类别0: {n_samples//2}个")
print(f"类别1: {n_samples//2}个")
print(f"输入形状: {X_tensor.shape}")
print(f"标签形状: {y_tensor.shape}")

# ==================== 知识点2：模型定义 ====================
print("\n知识点2：逻辑回归模型定义")
print("=" * 50)


class LogisticRegression(nn.Module):
    """逻辑回归模型"""

    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        # 直接输出logits，损失函数里会处理sigmoid
        # 或者使用: return torch.sigmoid(self.linear(x))
        return self.linear(x)


model = LogisticRegression(input_dim=2)
criterion = nn.BCEWithLogitsLoss()  # 包含sigmoid和BCE
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

print(f"模型结构: {model}")
print(f"参数量: {sum(p.numel() for p in model.parameters())}")

# ==================== 知识点3：训练 ====================
print("\n知识点3：训练过程")
print("=" * 50)

n_epochs = 100
losses = []

for epoch in range(n_epochs):
    # 前向传播
    outputs = model(X_tensor)
    loss = criterion(outputs, y_tensor)

    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

    if (epoch + 1) % 20 == 0:
        # 计算准确率
        with torch.no_grad():
            probs = torch.sigmoid(outputs)
            predictions = (probs >= 0.5).float()
            accuracy = (predictions == y_tensor).float().mean()
        print(f"Epoch {epoch+1}: Loss={loss.item():.4f}, Acc={accuracy.item():.4f}")

# ==================== 知识点4：决策边界 ====================
print("\n知识点4：决策边界")
print("=" * 50)

print("""
决策边界是模型分类的分界面，满足 w·x + b = 0

对于二维数据：
    w1*x1 + w2*x2 + b = 0
    => x2 = -(w1*x1 + b) / w2
""")

# 提取参数
with torch.no_grad():
    w = model.linear.weight.squeeze().numpy()
    b = model.linear.bias.item()

print(f"学习到的参数:")
print(f"  w = [{w[0]:.4f}, {w[1]:.4f}]")
print(f"  b = {b:.4f}")

# 决策边界: w1*x + w2*y + b = 0 => y = -(w1*x + b) / w2
print(f"\n决策边界方程: {w[0]:.4f}*x1 + {w[1]:.4f}*x2 + {b:.4f} = 0")

# ==================== 知识点5：评估指标 ====================
print("\n知识点5：分类评估指标")
print("=" * 50)

model.eval()
with torch.no_grad():
    outputs = model(X_tensor)
    probs = torch.sigmoid(outputs)
    predictions = (probs >= 0.5).float()

    # 混淆矩阵
    tp = ((predictions == 1) & (y_tensor == 1)).sum().item()  # 真正例
    tn = ((predictions == 0) & (y_tensor == 0)).sum().item()  # 真负例
    fp = ((predictions == 1) & (y_tensor == 0)).sum().item()  # 假正例
    fn = ((predictions == 0) & (y_tensor == 1)).sum().item()  # 假负例

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print(f"混淆矩阵:")
print(f"              预测")
print(f"           0      1")
print(f"实际  0   {tn:3d}    {fp:3d}")
print(f"      1   {fn:3d}    {tp:3d}")

print(f"\n评估指标:")
print(f"  准确率 (Accuracy):  {accuracy:.4f}  = (TP+TN)/(全部)")
print(f"  精确率 (Precision): {precision:.4f}  = TP/(TP+FP)")
print(f"  召回率 (Recall):    {recall:.4f}  = TP/(TP+FN)")
print(f"  F1分数:             {f1:.4f}  = 2*Precision*Recall/(Precision+Recall)")

# ==================== 知识点6：多分类问题 ====================
print("\n知识点6：多分类问题（Softmax）")
print("=" * 50)

print(">>> 三分类问题示例")

# 生成三分类数据
n_samples = 300
n_classes = 3

# 三类数据，每类100个
X_multi = []
y_multi = []

centers = [[0, 0], [5, 0], [2.5, 5]]
for i, center in enumerate(centers):
    X_class = np.random.randn(n_samples // 3, 2) + center
    y_class = np.full(n_samples // 3, i)
    X_multi.append(X_class)
    y_multi.append(y_class)

X_multi = np.vstack(X_multi)
y_multi = np.hstack(y_multi)

X_multi_tensor = torch.tensor(X_multi, dtype=torch.float32)
y_multi_tensor = torch.tensor(y_multi, dtype=torch.long)


class SoftmaxClassifier(nn.Module):
    """Softmax多分类器"""

    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.linear(x)  # 输出logits


# 训练
model_multi = SoftmaxClassifier(input_dim=2, num_classes=3)
criterion_multi = nn.CrossEntropyLoss()
optimizer_multi = torch.optim.SGD(model_multi.parameters(), lr=0.1)

for epoch in range(100):
    outputs = model_multi(X_multi_tensor)
    loss = criterion_multi(outputs, y_multi_tensor)

    optimizer_multi.zero_grad()
    loss.backward()
    optimizer_multi.step()

    if (epoch + 1) % 20 == 0:
        with torch.no_grad():
            _, predicted = outputs.max(1)
            accuracy = (predicted == y_multi_tensor).float().mean()
        print(f"Epoch {epoch+1}: Loss={loss.item():.4f}, Acc={accuracy.item():.4f}")

# 最终评估
model_multi.eval()
with torch.no_grad():
    outputs = model_multi(X_multi_tensor)
    _, predicted = outputs.max(1)
    accuracy = (predicted == y_multi_tensor).float().mean()
    print(f"\n最终准确率: {accuracy.item():.4f}")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 改变两个类别的距离，观察分类效果的变化
2. 实现一个非线性可分数据集的分类（如异或问题）
3. 添加L2正则化，观察对决策边界的影响
4. 计算并绘制ROC曲线和AUC
5. 尝试不同的优化器和学习率

提示：
- 类别越接近，分类越困难
- 对于非线性数据，需要添加隐藏层（变成神经网络）
- 精确率和召回率通常需要权衡
""")
