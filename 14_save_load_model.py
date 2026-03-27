"""
PyTorch 学习 - 第14课：模型保存与加载
========================================

知识点：
- 保存/加载模型状态字典
- 保存/加载完整模型
- 保存检查点
- 模型导出（ONNX）
- 最佳实践

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import torch.optim as optim
import os

print("=" * 50)
print("模型保存与加载")
print("=" * 50)

# 创建简单模型
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.fc2 = nn.Linear(20, 5)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)


# 初始化模型
model = SimpleNet()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 模拟训练一步
input_data = torch.randn(4, 10)
output = model(input_data)
loss = output.sum()
loss.backward()
optimizer.step()

print("初始模型参数示例:")
print(f"fc1.weight[0,0] = {model.fc1.weight[0, 0].item():.6f}")
print(f"当前epoch = 1 (模拟)")

# ==================== 知识点1：保存/加载状态字典（推荐）====================
print("\n知识点1：保存/加载状态字典（state_dict）")
print("=" * 50)

print("""
推荐做法：只保存模型的参数（state_dict）

优点：
- 更灵活，与模型定义分离
- 文件更小
- 可移植性强
""")

# 创建保存目录
os.makedirs('checkpoints', exist_ok=True)

# ----- 1.1 保存状态字典 -----
print(">>> 保存状态字典")
torch.save(model.state_dict(), 'checkpoints/model_state.pth')
print("已保存到: checkpoints/model_state.pth")
print(f"文件大小: {os.path.getsize('checkpoints/model_state.pth') / 1024:.2f} KB")

# ----- 1.2 加载状态字典 -----
print("\n>>> 加载状态字典")

# 创建新模型
model_new = SimpleNet()
print(f"加载前 fc1.weight[0,0] = {model_new.fc1.weight[0, 0].item():.6f}")

# 加载参数
model_new.load_state_dict(torch.load('checkpoints/model_state.pth'))
print(f"加载后 fc1.weight[0,0] = {model_new.fc1.weight[0, 0].item():.6f}")

# 验证是否相同
print(f"与原模型相同: {torch.allclose(model.fc1.weight, model_new.fc1.weight)}")

# ==================== 知识点2：保存/加载完整模型 ====================
print("\n知识点2：保存/加载完整模型")
print("=" * 50)

print("""
保存整个模型（不推荐用于生产）：
- 包含模型结构和参数
- 依赖特定的类定义
- 文件更大
""")

# 保存完整模型
torch.save(model, 'checkpoints/model_complete.pth')
print("已保存完整模型")

# 加载完整模型
model_loaded = torch.load('checkpoints/model_complete.pth')
print(f"加载后 fc1.weight[0,0] = {model_loaded.fc1.weight[0, 0].item():.6f}")

# ==================== 知识点3：保存检查点 ====================
print("\n知识点3：保存检查点（Checkpoint）")
print("=" * 50)

print("""
检查点包含：
- 模型状态
- 优化器状态（学习率等）
- 当前epoch
- 最佳损失值
- 其他训练信息

用于：
- 训练中断后恢复
- 保存最佳模型
""")

# 模拟更多训练
optimizer.step()
optimizer.step()

current_epoch = 10
best_loss = 0.5

# 保存检查点
checkpoint = {
    'epoch': current_epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'best_loss': best_loss,
    'config': {
        'input_size': 10,
        'hidden_size': 20,
        'num_classes': 5,
        'learning_rate': 0.001
    }
}

torch.save(checkpoint, 'checkpoints/checkpoint_epoch_10.pth')
print(f"已保存检查点（epoch {current_epoch}）")

# 加载检查点
print("\n>>> 从检查点恢复")
checkpoint = torch.load('checkpoints/checkpoint_epoch_10.pth')

# 恢复模型和优化器
model_restored = SimpleNet()
optimizer_restored = optim.Adam(model_restored.parameters(), lr=0.001)

model_restored.load_state_dict(checkpoint['model_state_dict'])
optimizer_restored.load_state_dict(checkpoint['optimizer_state_dict'])

print(f"恢复的epoch: {checkpoint['epoch']}")
print(f"恢复的最佳损失: {checkpoint['best_loss']}")
print(f"配置: {checkpoint['config']}")
print(f"优化器状态中的学习率: {optimizer_restored.param_groups[0]['lr']}")

# ==================== 知识点4：CPU/GPU兼容保存 ====================
print("\n知识点4：CPU/GPU兼容保存和加载")
print("=" * 50)

# 保存为CPU格式（推荐）
print(">>> 保存为CPU格式（推荐）")
torch.save(model.state_dict(), 'checkpoints/model_cpu.pth')

# 加载到任意设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"当前设备: {device}")

model_device = SimpleNet()
model_device.load_state_dict(torch.load('checkpoints/model_cpu.pth', map_location=device))
model_device = model_device.to(device)
print(f"模型已加载到 {device}")

# 如果模型在GPU上，保存前先移到CPU
if torch.cuda.is_available():
    model_cpu = model.to('cpu')
    torch.save(model_cpu.state_dict(), 'checkpoints/model_for_cpu.pth')
    print("已保存CPU版本供其他设备使用")

# ==================== 知识点5：保存最佳模型 ====================
print("\n知识点5：训练时保存最佳模型")
print("=" * 50)


def save_best_model(model, optimizer, epoch, loss, filepath):
    """保存最佳模型"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, filepath)
    print(f"保存最佳模型 (epoch {epoch}, loss {loss:.4f})")


def load_best_model(model, optimizer, filepath):
    """加载最佳模型"""
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']


# 模拟训练中的保存
print(">>> 模拟训练中的模型保存")
model = SimpleNet()
optimizer = optim.Adam(model.parameters(), lr=0.001)

best_loss = float('inf')
for epoch in range(5):
    # 模拟损失变化
    loss = 1.0 / (epoch + 1)

    if loss < best_loss:
        best_loss = loss
        save_best_model(model, optimizer, epoch, loss, 'checkpoints/best_model.pth')

# 加载最佳模型
model_best = SimpleNet()
optimizer_best = optim.Adam(model_best.parameters(), lr=0.001)
epoch, loss = load_best_model(model_best, optimizer_best, 'checkpoints/best_model.pth')
print(f"\n加载最佳模型: epoch {epoch}, loss {loss:.4f}")

# ==================== 知识点6：模型导出（ONNX）====================
print("\n知识点6：导出为ONNX格式")
print("=" * 50)

print("""
ONNX（Open Neural Network Exchange）：
- 跨平台模型格式
- 可用于推理部署
- 支持多种框架转换
""")

# 导出为ONNX
model.eval()
dummy_input = torch.randn(1, 10)

try:
    torch.onnx.export(
        model,
        dummy_input,
        'checkpoints/model.onnx',
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'},
                      'output': {0: 'batch_size'}}
    )
    print("已导出为ONNX: checkpoints/model.onnx")
except Exception as e:
    print(f"ONNX导出需要额外依赖: pip install onnx")

# ==================== 知识点7：最佳实践总结 ====================
print("\n知识点7：保存加载最佳实践")
print("=" * 50)

print("""
推荐做法：

1. 常规保存/加载：
   # 保存
   torch.save(model.state_dict(), 'model.pth')

   # 加载
   model = ModelClass()
   model.load_state_dict(torch.load('model.pth'))
   model.eval()

2. 检查点保存（训练恢复）：
   checkpoint = {
       'epoch': epoch,
       'model_state_dict': model.state_dict(),
       'optimizer_state_dict': optimizer.state_dict(),
       'loss': loss,
   }
   torch.save(checkpoint, 'checkpoint.pth')

3. 多GPU模型保存：
   # 保存前移除DataParallel包装
   torch.save(model.module.state_dict(), 'model.pth')

4. 设备兼容：
   # 使用map_location确保跨设备兼容
   model.load_state_dict(torch.load('model.pth', map_location='cpu'))

常见错误：
- 忘记 model.eval() 进入评估模式
- 保存完整模型而不是state_dict
- 没有保存优化器状态导致训练无法恢复
""")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 创建一个模型，保存其状态字典，然后在新实例上加载
2. 实现一个保存检查点的函数，包含epoch、loss和优化器状态
3. 尝试导出你的模型为ONNX格式
4. 实现从检查点恢复训练的功能
5. 对比state_dict和完整模型保存的文件大小差异

提示：
- 始终使用 state_dict 方式保存（更灵活）
- 保存检查点时包含足够信息以便恢复训练
- 使用 map_location 处理跨设备加载
""")

# 清理
import shutil
if os.path.exists('checkpoints'):
    shutil.rmtree('checkpoints')
    print("\n已清理临时文件")
