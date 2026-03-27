"""
PyTorch 学习 - 第9课：训练循环详解
====================================

知识点：
- 完整的训练流程
- 训练和验证模式
- 损失记录和可视化
- 早停（Early Stopping）
- 检查点保存
- 训练技巧

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

print("=" * 50)
print("训练循环详解")
print("=" * 50)

# ==================== 知识点1：训练流程概览 ====================
print("""
知识点1：完整的训练流程
========================

一个标准的训练循环包含以下步骤：

for epoch in range(num_epochs):
    # ===== 训练阶段 =====
    model.train()  # 设置训练模式
    for batch in train_loader:
        # 1. 前向传播
        # 2. 计算损失
        # 3. 反向传播
        # 4. 参数更新

    # ===== 验证阶段 =====
    model.eval()   # 设置评估模式
    with torch.no_grad():
        for batch in val_loader:
            # 1. 前向传播
            # 2. 计算损失和指标

    # ===== 记录和保存 =====
    # 记录损失
    # 保存最佳模型
""")


# ==================== 知识点2：完整示例 ====================
print("\n知识点2：完整的训练循环示例")
print("=" * 50)

# 创建模拟数据
def create_dummy_data(n_samples=1000, n_features=20, n_classes=5):
    """创建模拟分类数据集"""
    X = torch.randn(n_samples, n_features)
    y = torch.randint(0, n_classes, (n_samples,))
    return X, y


# 定义简单模型
class SimpleClassifier(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# 创建数据
X_train, y_train = create_dummy_data(1000, 20, 5)
X_val, y_val = create_dummy_data(200, 20, 5)

train_dataset = TensorDataset(X_train, y_train)
val_dataset = TensorDataset(X_val, y_val)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

print(f"训练集大小: {len(train_dataset)}")
print(f"验证集大小: {len(val_dataset)}")
print(f"训练批次: {len(train_loader)}")
print(f"验证批次: {len(val_loader)}")

# ----- 2.1 训练函数 -----
print("\n>>> 训练函数实现")


def train_epoch(model, dataloader, criterion, optimizer, device='cpu'):
    """
    训练一个epoch

    返回:
        avg_loss: 平均损失
        accuracy: 准确率
    """
    model.train()  # 设置为训练模式
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, targets) in enumerate(dataloader):
        # 数据转移到设备
        data, targets = data.to(device), targets.to(device)

        # 1. 前向传播
        outputs = model(data)
        loss = criterion(outputs, targets)

        # 2. 反向传播和优化
        optimizer.zero_grad()   # 清零梯度
        loss.backward()         # 计算梯度
        optimizer.step()        # 更新参数

        # 统计
        total_loss += loss.item()
        _, predicted = outputs.max(1)  # 获取预测类别
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total

    return avg_loss, accuracy


def validate(model, dataloader, criterion, device='cpu'):
    """
    验证模型

    返回:
        avg_loss: 平均损失
        accuracy: 准确率
    """
    model.eval()  # 设置为评估模式
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():  # 不计算梯度
        for data, targets in dataloader:
            data, targets = data.to(device), targets.to(device)

            # 前向传播
            outputs = model(data)
            loss = criterion(outputs, targets)

            # 统计
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total

    return avg_loss, accuracy


# ----- 2.2 运行训练 -----
print("\n>>> 运行训练（5个epoch）")

# 初始化
model = SimpleClassifier(input_size=20, hidden_size=64, num_classes=5)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

print(f"使用设备: {device}")

# 训练循环
num_epochs = 5
train_losses = []
val_losses = []
train_accs = []
val_accs = []

for epoch in range(num_epochs):
    # 训练
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)

    # 验证
    val_loss, val_acc = validate(model, val_loader, criterion, device)

    # 记录
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)

    print(f"Epoch [{epoch+1}/{num_epochs}]")
    print(f"  训练: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
    print(f"  验证: Loss={val_loss:.4f}, Acc={val_acc:.2f}%")

# ==================== 知识点3：model.train() vs model.eval() ====================
print("\n知识点3：model.train() vs model.eval()")
print("=" * 50)

print("""
重要区别：

model.train():
- 启用 Dropout（随机丢弃神经元）
- BatchNorm 使用当前batch的统计信息
- 用于训练阶段

model.eval():
- 禁用 Dropout（使用全部神经元）
- BatchNorm 使用训练时积累的统计信息
- 用于验证/测试阶段

忘记调用 model.eval() 会导致验证结果不正确！
""")

# 演示
model.train()
print(f"\n训练模式 Dropout: {model.dropout.training}")  # True

model.eval()
print(f"评估模式 Dropout: {model.dropout.training}")  # False

# ==================== 知识点4：保存最佳模型 ====================
print("\n知识点4：保存最佳模型（Early Stopping）")
print("=" * 50)

print("""
保存最佳模型的策略：
1. 保存验证损失最低的模型
2. 保存验证准确率最高的模型
3. 早停：连续N个epoch不改善则停止训练
""")


class EarlyStopping:
    """早停类"""

    def __init__(self, patience=5, min_delta=0, mode='min'):
        """
        参数:
            patience: 容忍多少个epoch不改善
            min_delta: 改善的最小阈值
            mode: 'min'（损失）或 'max'（准确率）
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        """检查是否应该早停"""
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            print(f"早停计数: {self.counter}/{self.patience}")

        if self.counter >= self.patience:
            self.early_stop = True

        return self.early_stop


# 带早停的训练示例
print("\n>>> 带早停的训练示例")

model = SimpleClassifier(input_size=20, hidden_size=64, num_classes=5)
optimizer = optim.Adam(model.parameters(), lr=0.001)
early_stopping = EarlyStopping(patience=3, mode='min')

best_val_loss = float('inf')
best_model_state = None

for epoch in range(20):  # 最多20个epoch
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc = validate(model, val_loader, criterion)

    # 保存最佳模型
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = model.state_dict().copy()
        print(f"Epoch {epoch+1}: 保存最佳模型，验证损失={val_loss:.4f}")

    # 早停检查
    if early_stopping(val_loss):
        print(f"早停！在第 {epoch+1} 个epoch停止")
        break

# 加载最佳模型
if best_model_state is not None:
    model.load_state_dict(best_model_state)
    print(f"加载最佳模型，验证损失={best_val_loss:.4f}")

# ==================== 知识点5：训练技巧 ====================
print("\n知识点5：训练技巧")
print("=" * 50)

print("""
1. 梯度裁剪（Gradient Clipping）
   防止梯度爆炸：
   torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

2. 混合精度训练（需要GPU）
   from torch.cuda.amp import autocast, GradScaler
   scaler = GradScaler()
   with autocast():
       outputs = model(data)
       loss = criterion(outputs, targets)
   scaler.scale(loss).backward()
   scaler.step(optimizer)
   scaler.update()

3. 学习率预热（Warmup）
   前几个epoch逐渐增大学习率

4. 标签平滑（Label Smoothing）
   criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
""")

# 梯度裁剪示例
print(">>> 梯度裁剪示例")
for batch_idx, (data, targets) in enumerate(train_loader):
    outputs = model(data)
    loss = criterion(outputs, targets)

    optimizer.zero_grad()
    loss.backward()

    # 梯度裁剪
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    optimizer.step()

    if batch_idx == 0:
        print("已应用梯度裁剪 (max_norm=1.0)")
        break

# ==================== 知识点6：完整的训练类 ====================
print("\n知识点6：完整的训练类模板")
print("=" * 50)


class Trainer:
    """训练器类"""

    def __init__(self, model, criterion, optimizer, device='cpu'):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for data, targets in dataloader:
            data, targets = data.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(data)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        return total_loss / len(dataloader), 100. * correct / total

    def validate(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, targets in dataloader:
                data, targets = data.to(self.device), targets.to(self.device)
                outputs = self.model(data)
                loss = self.criterion(outputs, targets)

                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        return total_loss / len(dataloader), 100. * correct / total

    def fit(self, train_loader, val_loader, epochs=10):
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.validate(val_loader)

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)

            print(f"Epoch {epoch+1}/{epochs}: "
                  f"Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, "
                  f"Train Acc={train_acc:.1f}%, Val Acc={val_acc:.1f}%")


# 使用训练器
print("\n>>> 使用 Trainer 类训练")
model = SimpleClassifier(20, 64, 5)
optimizer = optim.Adam(model.parameters(), lr=0.001)
trainer = Trainer(model, nn.CrossEntropyLoss(), optimizer, device)
trainer.fit(train_loader, val_loader, epochs=3)

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 为什么验证时必须调用 model.eval()？
2. 实现一个训练循环，保存验证准确率最高的模型
3. 添加梯度裁剪到训练循环中，max_norm=1.0
4. 实现标签平滑（label_smoothing=0.1）并观察效果
5. 修改代码，每10个批次打印一次训练状态

提示：
- 训练模式启用Dropout和BatchNorm的train统计
- 评估模式禁用Dropout并使用BatchNorm的running统计
- 早停可以防止过拟合
""")
