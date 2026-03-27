"""
PyTorch 学习 - 第6课：损失函数详解
====================================

知识点：
- 损失函数的作用
- MSE（均方误差）
- CrossEntropyLoss（交叉熵）
- BCELoss（二元交叉熵）
- 其他损失函数
- 损失函数的选择

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

print("=" * 50)
print("损失函数详解")
print("=" * 50)

# ==================== 知识点1：什么是损失函数 ====================
print("""
知识点1：什么是损失函数？
=========================

损失函数（Loss Function）衡量模型预测与真实值之间的差距。

训练目标：最小化损失函数
    min_θ L(f(x; θ), y)

其中：
- θ：模型参数
- f(x; θ)：模型预测
- y：真实标签
- L：损失函数

损失函数指导梯度下降的方向，是优化的核心。
""")

# ==================== 知识点2：MSE 均方误差 ====================
print("\n知识点2：MSE（均方误差）")
print("=" * 50)

print("""
MSE = (1/N) * Σ(y_pred - y_true)²

用途：
- 回归问题
- 输出为连续值

特性：
- 对大误差惩罚更重（平方）
- 对异常值敏感
- 梯度随误差线性变化
""")

# 手动计算
y_pred = torch.tensor([1.0, 2.0, 3.0])
y_true = torch.tensor([1.5, 2.5, 2.5])

mse_manual = ((y_pred - y_true) ** 2).mean()
print(f"手动计算 MSE: {mse_manual.item():.4f}")

# 使用 PyTorch
mse_loss = nn.MSELoss()
mse_pytorch = mse_loss(y_pred, y_true)
print(f"PyTorch MSE: {mse_pytorch.item():.4f}")

# 验证
print(f"计算过程:")
print(f"  (1.0-1.5)² = {(1.0-1.5)**2:.4f}")
print(f"  (2.0-2.5)² = {(2.0-2.5)**2:.4f}")
print(f"  (3.0-2.5)² = {(3.0-2.5)**2:.4f}")
print(f"  平均 = {((1.0-1.5)**2 + (2.0-2.5)**2 + (3.0-2.5)**2)/3:.4f}")

# ==================== 知识点3：交叉熵损失 ====================
print("\n知识点3：CrossEntropyLoss（交叉熵）")
print("=" * 50)

print("""
交叉熵损失 = -Σ y_true * log(y_pred)

用途：
- 多分类问题
- 配合 Softmax 使用

在 PyTorch 中：
    nn.CrossEntropyLoss = LogSoftmax + NLLLoss

    注意：输入是 logits（未经过 softmax），不是概率！
    这是数值稳定性的优化。

数学定义：
    loss(x, class) = -log(exp(x[class]) / Σ exp(x[j]))
                   = -x[class] + log(Σ exp(x[j]))
""")

# 重要：输入是 logits，不是概率！
logits = torch.tensor([[2.0, 1.0, 0.1],   # 样本1的预测
                       [0.5, 2.0, 0.3]])  # 样本2的预测

# 真实标签（类别索引）
targets = torch.tensor([0, 1])  # 样本1属于类0，样本2属于类1

# 使用 CrossEntropyLoss
ce_loss = nn.CrossEntropyLoss()
loss = ce_loss(logits, targets)

print(f"Logits:\n{logits}")
print(f"Targets: {targets}")
print(f"CrossEntropyLoss: {loss.item():.4f}")

# 手动验证（带数值稳定性处理）
print(f"\n手动计算验证：")
for i, (logit, target) in enumerate(zip(logits, targets)):
    # 数值稳定性：减去最大值
    logit_stable = logit - logit.max()
    exp_sum = torch.exp(logit_stable).sum()
    log_softmax = logit_stable[target] - torch.log(exp_sum)
    nll = -log_softmax
    print(f"  样本{i+1}: log_softmax = {log_softmax.item():.4f}, NLL = {nll.item():.4f}")

print(f"  平均损失 = {loss.item():.4f}")

# 常见错误
print(f"\n常见错误警告：")
print(f"❌ 不要对 logits 提前做 softmax!")
probs = F.softmax(logits, dim=1)
print(f"  如果用了 softmax: {probs}")
print(f"  再传 CrossEntropyLoss 会错误！")

# ==================== 知识点4：二元交叉熵 ====================
print("\n知识点4：BCELoss / BCEWithLogitsLoss")
print("=" * 50)

print("""
BCE = -[y*log(p) + (1-y)*log(1-p)]

用途：
- 二分类问题
- 多标签分类（每个样本可属于多个类）

两种形式：
1. BCELoss: 输入是概率（sigmoid后的值）
2. BCEWithLogitsLoss: 输入是 logits（推荐，数值更稳定）

推荐：始终使用 BCEWithLogitsLoss
""")

# BCEWithLogitsLoss（推荐）
print(f">>> BCEWithLogitsLoss 示例：")
logits = torch.tensor([0.5, -0.5, 1.0, -1.0])
targets = torch.tensor([1.0, 0.0, 1.0, 0.0])  # 注意是浮点数！

bce_with_logits = nn.BCEWithLogitsLoss()
loss = bce_with_logits(logits, targets)
print(f"Logits: {logits}")
print(f"Targets: {targets}")
print(f"BCEWithLogitsLoss: {loss.item():.4f}")

# 验证
probs = torch.sigmoid(logits)
print(f"\nSigmoid 后概率: {probs}")

# 使用 BCELoss（不推荐单独使用）
bce_loss = nn.BCELoss()
loss2 = bce_loss(probs, targets)
print(f"BCELoss: {loss2.item():.4f}")
print(f"两种方法结果相同: {torch.isclose(loss, loss2)}")

# ==================== 知识点5：其他常用损失函数 ====================
print("\n知识点5：其他常用损失函数")
print("=" * 50)

print("""
1. L1Loss (MAE - 平均绝对误差)
   loss = |y_pred - y_true|
   - 对异常值不敏感
   - 梯度恒定

2. SmoothL1Loss (Huber Loss)
   - 结合 MSE 和 MAE 的优点
   - 小误差用 MSE，大误差用 MAE
   - 常用于目标检测（如 Faster R-CNN）

3. NLLLoss (Negative Log Likelihood)
   - 配合 LogSoftmax 使用
   - 多分类，输入是 log 概率

4. KLDivLoss (KL 散度)
   - 衡量两个分布的差异
   - 常用于知识蒸馏、VAE

5. MarginRankingLoss
   - 排序问题
   - 学习相对顺序而不是绝对值
""")

# L1Loss 示例
print(f"\n>>> L1Loss 示例：")
l1_loss = nn.L1Loss()
y_pred = torch.tensor([1.0, 2.0, 3.0])
y_true = torch.tensor([1.5, 2.0, 4.0])
print(f"L1Loss: {l1_loss(y_pred, y_true).item():.4f}")
print(f"  计算: (|1-1.5| + |2-2| + |3-4|) / 3 = {(abs(1-1.5) + abs(2-2) + abs(3-4))/3:.4f}")

# SmoothL1Loss 示例
print(f"\n>>> SmoothL1Loss 示例：")
smooth_l1 = nn.SmoothL1Loss()
print(f"SmoothL1Loss: {smooth_l1(y_pred, y_true).item():.4f}")

# ==================== 知识点6：损失函数选择指南 ====================
print("\n知识点6：损失函数选择指南")
print("=" * 50)

print("""
┌─────────────────────────────────────────────────────────┐
│                    损失函数选择指南                      │
├─────────────────────────────────────────────────────────┤
│  问题类型         │  输出层激活    │  损失函数          │
├─────────────────────────────────────────────────────────┤
│  回归             │  无            │  MSELoss / L1Loss │
│  二分类           │  Sigmoid       │  BCEWithLogitsLoss│
│  多分类单标签     │  Softmax       │  CrossEntropyLoss │
│  多分类多标签     │  Sigmoid       │  BCEWithLogitsLoss│
│  目标检测         │  -             │  SmoothL1Loss     │
└─────────────────────────────────────────────────────────┘

重要注意事项：
1. CrossEntropyLoss 输入是 logits，不要提前 softmax
2. BCEWithLogitsLoss 输入是 logits，不要提前 sigmoid
3. BCELoss 的 target 需要是 float 类型
4. CrossEntropyLoss 的 target 是类别索引（long 类型）
""")

# ==================== 知识点7：reduction 参数 ====================
print("\n知识点7：reduction 参数")
print("=" * 50)

print("""
所有损失函数都有 reduction 参数：
- 'mean': 默认，返回平均值
- 'sum': 返回总和
- 'none': 不聚合，返回每个样本的损失
""")

x = torch.randn(4, 5)
y = torch.randint(0, 5, (4,))

# reduction='mean'（默认）
loss_mean = nn.CrossEntropyLoss(reduction='mean')(x, y)
print(f"reduction='mean': {loss_mean.item():.4f}")

# reduction='sum'
loss_sum = nn.CrossEntropyLoss(reduction='sum')(x, y)
print(f"reduction='sum': {loss_sum.item():.4f}")

# reduction='none'
loss_none = nn.CrossEntropyLoss(reduction='none')(x, y)
print(f"reduction='none': {loss_none}")
print(f"  mean 验证: {loss_none.mean().item():.4f}")

# ==================== 知识点8：带权重的损失 ====================
print("\n知识点8：类别不平衡处理（加权损失）")
print("=" * 50)

print("""
当类别不平衡时，可以给少数类更高的权重：
    weight = [w1, w2, ..., wC]
    loss = Σ weight[target[i]] * loss_i / Σ weight[target[i]]
""")

# 假设类别0是多数类，类别1是少数类
weights = torch.tensor([0.5, 2.0])  # 类别0权重0.5，类别1权重2.0

logits = torch.tensor([[1.0, 0.5],
                       [0.5, 1.0]])
targets = torch.tensor([0, 1])

# 不加权
loss_unweighted = nn.CrossEntropyLoss()(logits, targets)
print(f"不加权损失: {loss_unweighted.item():.4f}")

# 加权
loss_weighted = nn.CrossEntropyLoss(weight=weights)(logits, targets)
print(f"加权损失: {loss_weighted.item():.4f}")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 手动计算 MSE([1, 2, 3], [1.5, 2.5, 2.5]) 并验证
2. 为什么 CrossEntropyLoss 要求输入 logits 而不是概率？
3. 对于以下场景选择正确的损失函数：
   a) 房价预测（回归）
   b) 判断邮件是否为垃圾邮件（二分类）
   c) 识别手写数字0-9（多分类）
   d) 一张照片可以同时有"猫"和"狗"标签（多标签）
4. 使用 reduction='none' 获取每个样本的损失有什么用途？
5. 实现一个带权重解决类别不平衡的二分类损失计算

答案：
3a) MSELoss
3b) BCEWithLogitsLoss
3c) CrossEntropyLoss
3d) BCEWithLogitsLoss
""")
