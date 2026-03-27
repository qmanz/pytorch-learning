"""
PyTorch 学习 - 第17课：迁移学习
=================================

知识点：
- 迁移学习原理
- 特征提取 vs 微调
- 冻结层
- 使用预训练模型
- 学习率差异化
- 实战：图像分类微调

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, datasets, transforms

print("=" * 50)
print("迁移学习")
print("=" * 50)

# ==================== 知识点1：迁移学习原理 ====================
print("""
知识点1：为什么使用迁移学习？
==============================

迁移学习：将在大数据集上预训练的模型用于相关任务

优势：
- 数据效率：小数据集也能训练好模型
- 训练更快：不需要从零开始
- 效果更好：预训练模型已学到通用特征

适用场景：
- 目标任务数据少
- 源任务与目标任务相似

例如：
- ImageNet预训练模型（1000类图像）
  → 用于自定义图像分类（如猫狗识别）
""")

# ==================== 知识点2：预训练模型 ====================
print("\n知识点2：加载预训练模型")
print("=" * 50)

print("""
PyTorch提供多种预训练模型：
- ResNet: 残差网络，经典架构
- VGG: 深度卷积网络
- EfficientNet: 高效网络
- MobileNet: 轻量级网络，适合移动端
""")

# 加载预训练的ResNet18
print(">>> 加载预训练ResNet18")
resnet18 = models.resnet18(pretrained=True)

print(f"模型结构（前5层）:")
for name, module in list(resnet18.named_children())[:5]:
    print(f"  {name}: {module.__class__.__name__}")

print(f"\n输出类别数: {resnet18.fc.out_features}")  # 1000 (ImageNet)

# 查看参数量
total_params = sum(p.numel() for p in resnet18.parameters())
print(f"总参数量: {total_params:,}")

# ==================== 知识点3：特征提取 ====================
print("\n知识点3：特征提取（Feature Extraction）")
print("=" * 50)

print("""
特征提取：冻结预训练层，只训练新分类器

步骤：
1. 加载预训练模型
2. 冻结所有层（requires_grad=False）
3. 替换最后的分类层
4. 只训练分类层
""")

# 创建用于特征提取的模型
print(">>> 创建特征提取模型")

model_feature = models.resnet18(pretrained=True)

# 冻结所有层
for param in model_feature.parameters():
    param.requires_grad = False

# 替换最后的全连接层
# 新任务有10个类别
num_classes = 10
model_feature.fc = nn.Linear(model_feature.fc.in_features, num_classes)

# 检查哪些参数可训练
print("可训练参数:")
for name, param in model_feature.named_parameters():
    if param.requires_grad:
        print(f"  {name}: {param.shape}")

# 统计
trainable = sum(p.numel() for p in model_feature.parameters() if p.requires_grad)
total = sum(p.numel() for p in model_feature.parameters())
print(f"\n可训练参数量: {trainable:,} / {total:,} ({trainable/total*100:.2f}%)")

# 创建优化器（只优化可训练参数）
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model_feature.parameters()),
    lr=0.001
)
print(f"优化器只包含可训练参数")

# ==================== 知识点4：微调（Fine-tuning）====================
print("\n知识点4：微调（Fine-tuning）")
print("=" * 50)

print("""
微调：解冻部分或全部预训练层，用较小的学习率继续训练

策略：
1. 分层微调：越靠近输入层，学习率越小
2. 逐步解冻：先训练顶层，再逐步解冻下层
3. 差异化学习率：不同层使用不同学习率
""")

# 创建微调模型
print(">>> 创建微调模型")

model_finetune = models.resnet18(pretrained=True)

# 替换分类层
model_finetune.fc = nn.Linear(model_finetune.fc.in_features, num_classes)

# 方案1：冻结前5层，微调后几层
for name, param in model_finetune.named_parameters():
    if 'layer1' in name or 'layer2' in name:
        param.requires_grad = False
    else:
        param.requires_grad = True

print("微调策略：冻结layer1和layer2，训练其他层")

# 方案2：差异化学习率
print("\n>>> 差异化学习率")

# 不同层使用不同学习率
optimizer_diff = optim.SGD([
    {'params': model_finetune.fc.parameters(), 'lr': 0.01},  # 新层，大学习率
    {'params': model_finetune.layer4.parameters(), 'lr': 0.001},
    {'params': model_finetune.layer3.parameters(), 'lr': 0.0001},
], momentum=0.9)

print("学习率设置:")
for i, group in enumerate(optimizer_diff.param_groups):
    print(f"  组 {i}: lr = {group['lr']}")

# ==================== 知识点5：完整的微调流程 ====================
print("\n知识点5：完整的微调流程")
print("=" * 50)


class TransferLearningPipeline:
    """迁移学习完整流程"""

    def __init__(self, num_classes, feature_extract=True):
        self.num_classes = num_classes
        self.feature_extract = feature_extract
        self.model = self._create_model()
        self.criterion = nn.CrossEntropyLoss()

    def _create_model(self):
        """创建模型"""
        # 加载预训练模型
        model = models.resnet18(pretrained=True)

        if self.feature_extract:
            # 特征提取模式：冻结所有层
            for param in model.parameters():
                param.requires_grad = False

        # 替换分类层
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, self.num_classes)

        return model

    def get_optimizer(self, lr=0.001):
        """获取优化器"""
        if self.feature_extract:
            # 只优化最后的分类层
            params_to_update = self.model.fc.parameters()
        else:
            # 微调模式：分层学习率
            params_to_update = [
                {'params': self.model.fc.parameters(), 'lr': lr},
                {'params': self.model.layer4.parameters(), 'lr': lr * 0.1},
                {'params': self.model.layer3.parameters(), 'lr': lr * 0.01},
                {'params': self.model.layer2.parameters(), 'lr': lr * 0.001},
                {'params': self.model.layer1.parameters(), 'lr': lr * 0.0001},
            ]

        return optim.Adam(params_to_update, lr=lr if self.feature_extract else 0.001)

    def train_step(self, data, target, optimizer):
        """单步训练"""
        self.model.train()
        optimizer.zero_grad()

        output = self.model(data)
        loss = self.criterion(output, target)

        loss.backward()
        optimizer.step()

        return loss.item()

    def evaluate(self, data, target):
        """评估"""
        self.model.eval()
        with torch.no_grad():
            output = self.model(data)
            loss = self.criterion(output, target)
            _, predicted = output.max(1)
            correct = predicted.eq(target).sum().item()

        return loss.item(), correct, len(target)


# 演示
print(">>> 创建迁移学习管道")
pipeline = TransferLearningPipeline(num_classes=10, feature_extract=True)
print(f"模式: {'特征提取' if pipeline.feature_extract else '微调'}")
print(f"模型输出类别: {pipeline.num_classes}")

optimizer = pipeline.get_optimizer(lr=0.001)
print(f"\n优化器参数组: {len(optimizer.param_groups)}")

# ==================== 知识点6：数据预处理 ====================
print("\n知识点6：数据预处理")
print("=" * 50)

print("""
使用预训练模型时，数据需要相同的预处理：
- ImageNet的均值和标准差
- 输入尺寸匹配
""")

# 数据变换
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),  # 随机裁剪
    transforms.RandomHorizontalFlip(),  # 随机翻转
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],  # ImageNet均值
        std=[0.229, 0.224, 0.225]    # ImageNet标准差
    )
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

print("训练数据变换:")
for t in train_transform.transforms:
    print(f"  {t}")

# ==================== 知识点7：最佳实践 ====================
print("\n知识点7：迁移学习最佳实践")
print("=" * 50)

print("""
1. 何时使用特征提取？
   - 数据集很小
   - 与预训练任务相似
   - 计算资源有限

2. 何时使用微调？
   - 数据集较大
   - 与预训练任务有差异
   - 追求最佳性能

3. 学习率建议：
   ┌─────────────────────────────────────┐
   │  场景              │  学习率        │
   ├─────────────────────────────────────┤
   │  特征提取          │  1e-3 ~ 1e-2  │
   │  微调（新层）      │  1e-3         │
   │  微调（预训练层）  │  1e-5 ~ 1e-4  │
   └─────────────────────────────────────┘

4. 训练策略：
   - 先特征提取训练几轮
   - 然后解冻微调
   - 使用早停防止过拟合

5. 数据增强：
   - 训练时增强
   - 测试时不增强
""")

# 保存和加载微调模型
print(">>> 保存和加载微调模型")

# 保存（注意：保存整个模型或state_dict都可以）
torch.save({
    'model_state_dict': pipeline.model.state_dict(),
    'num_classes': pipeline.num_classes,
    'feature_extract': pipeline.feature_extract,
}, 'fine_tuned_model.pth')
print("已保存微调模型")

# 加载
checkpoint = torch.load('fine_tuned_model.pth')
loaded_pipeline = TransferLearningPipeline(
    num_classes=checkpoint['num_classes'],
    feature_extract=checkpoint['feature_extract']
)
loaded_pipeline.model.load_state_dict(checkpoint['model_state_dict'])
print("已加载微调模型")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 加载不同的预训练模型（ResNet50, VGG16），比较参数量
2. 实现特征提取和微调的完整训练流程
3. 尝试不同的层冻结策略，比较效果
4. 使用差异化学习率微调，观察不同层的学习率
5. 在实际数据集（如CIFAR-10）上应用迁移学习

迁移学习检查清单：
□ 选择合适的预训练模型
□ 数据预处理与预训练时一致
□ 根据数据量选择特征提取或微调
□ 设置合适的学习率
□ 考虑数据增强
□ 使用早停防止过拟合
""")

# 清理
import os
if os.path.exists('fine_tuned_model.pth'):
    os.remove('fine_tuned_model.pth')
    print("\n已清理临时文件")
