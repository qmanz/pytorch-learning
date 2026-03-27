"""
PyTorch 学习 - 第1课：张量（Tensor）基础
==========================================

知识点：
- 什么是张量
- 创建张量的多种方式
- 张量的属性（shape, dtype, device）
- 张量与NumPy数组的转换

作者：PyTorch学习项目
"""

import torch
import numpy as np

# ==================== 知识点1：什么是张量 ====================
#
# 张量（Tensor）是PyTorch中最基本的数据结构，可以理解为多维数组：
# - 0维张量：标量（Scalar）- 一个数字
# - 1维张量：向量（Vector）- 一维数组
# - 2维张量：矩阵（Matrix）- 二维数组
# - 3维及以上：高维张量（Tensor）- 多维数组
#
# 张量可以存储在CPU或GPU上，这是PyTorch高效计算的关键

print("=" * 50)
print("1. 创建张量的多种方式")
print("=" * 50)

# ----- 1.1 从数据直接创建 -----
# torch.tensor() 从Python列表或NumPy数组创建张量
print("\n>>> 从列表创建张量")
data = [[1, 2], [3, 4]]
x_data = torch.tensor(data)
print(f"从列表创建：\n{x_data}")
print(f"数据类型：{x_data.dtype}")  # 自动推断为int64

# ----- 1.2 创建特殊类型的张量 -----
print("\n>>> 创建特殊张量")

# 全0张量 - 常用于初始化偏置或掩码
zeros_tensor = torch.zeros(3, 4)  # 3行4列的全0矩阵
print(f"全0张量 (3x4)：\n{zeros_tensor}")

# 全1张量 - 常用于权重初始化中的单位矩阵概念
ones_tensor = torch.ones(2, 3, dtype=torch.float32)  # 指定数据类型
print(f"\n全1张量 (2x3)，float32：\n{ones_tensor}")

# 随机张量 - 神经网络权重初始化的常用方式
rand_tensor = torch.rand(2, 2)  # 0-1均匀分布
print(f"\n随机张量 [0,1)均匀分布：\n{rand_tensor}")

# 标准正态分布随机张量 - 更常用的权重初始化
randn_tensor = torch.randn(2, 3)  # 均值为0，标准差为1的正态分布
print(f"\n标准正态分布随机张量：\n{randn_tensor}")

# ----- 1.3 创建序列张量 -----
print("\n>>> 创建序列")
# arange - 类似于Python的range
arange_tensor = torch.arange(0, 10, 2)  # 从0到10，步长为2
print(f"arange(0, 10, 2)：{arange_tensor}")

# linspace - 线性等分，在指定区间均匀取点
linspace_tensor = torch.linspace(0, 1, 5)  # 0到1之间均匀取5个点
print(f"linspace(0, 1, 5)：{linspace_tensor}")

# ==================== 知识点2：张量的属性 ====================
print("\n" + "=" * 50)
print("2. 张量的三个重要属性")
print("=" * 50)

tensor = torch.randn(3, 4, 5)  # 创建一个3x4x5的三维张量

print(f"\n张量形状 (shape)：{tensor.shape}")
print(f"  → 解释：这是一个{len(tensor.shape)}维张量")
print(f"  → 第0维大小：{tensor.shape[0]}（可以理解为batch大小）")
print(f"  → 第1维大小：{tensor.shape[1]}（可以理解为特征维度）")
print(f"  → 第2维大小：{tensor.shape[2]}（可以理解为序列长度）")

print(f"\n数据类型 (dtype)：{tensor.dtype}")
print(f"  → 常用类型：torch.float32（默认）、torch.float64、torch.int64")

print(f"\n存储设备 (device)：{tensor.device}")
print(f"  → cpu：存储在内存中")
print(f"  → cuda:0：存储在GPU显存中")

# ==================== 知识点3：张量与NumPy的转换 ====================
print("\n" + "=" * 50)
print("3. 张量与NumPy数组的相互转换")
print("=" * 50)

# ----- 3.1 NumPy 转 PyTorch -----
print("\n>>> NumPy 转 PyTorch")
np_array = np.array([[1, 2, 3], [4, 5, 6]])
print(f"NumPy数组：\n{np_array}")
print(f"NumPy数组类型：{type(np_array)}")

tensor_from_np = torch.from_numpy(np_array)  # 共享内存，不复制数据
print(f"\n转换后的张量：\n{tensor_from_np}")
print(f"张量类型：{type(tensor_from_np)}")

# ----- 3.2 PyTorch 转 NumPy -----
print("\n>>> PyTorch 转 NumPy")
tensor = torch.tensor([[10, 20], [30, 40]])
np_from_tensor = tensor.numpy()  # CPU张量才能直接转NumPy
print(f"张量：\n{tensor}")
print(f"转换后的NumPy数组：\n{np_from_tensor}")

# ----- 3.3 重要：共享内存特性 -----
print("\n>>> 重要：共享内存特性")
np_array = np.array([1, 2, 3])
tensor_shared = torch.from_numpy(np_array)

print(f"原始NumPy：{np_array}")
print(f"原始张量：{tensor_shared}")

np_array[0] = 999  # 修改NumPy数组
print(f"\n修改NumPy后：{np_array}")
print(f"张量也变了：{tensor_shared}")  # 也会变成999！
print("  → 提示：如果不想共享内存，使用 torch.tensor(np_array) 进行复制")

# ==================== 知识点4：张量的设备转移 ====================
print("\n" + "=" * 50)
print("4. 张量的设备转移（CPU <-> GPU）")
print("=" * 50)

# 检查是否有GPU可用
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n可用设备：{device}")

tensor_cpu = torch.tensor([1.0, 2.0, 3.0])
print(f"原始设备：{tensor_cpu.device}")

# 转移到GPU（如果有的话）
if torch.cuda.is_available():
    tensor_gpu = tensor_cpu.to('cuda')
    print(f"GPU设备：{tensor_gpu.device}")

# 更通用的写法（推荐）
tensor_device = tensor_cpu.to(device)
print(f"转移到{device}后的设备：{tensor_device.device}")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 创建一个形状为 (4, 3, 2) 的全1张量
2. 创建一个从 0 到 100，步长为 5 的序列张量
3. 创建一个 3x3 的单位矩阵（对角线为1，其余为0）
4. 将随机种子设为42，创建一个2x2的随机张量
5. 尝试将CPU张量转移到GPU（如果有GPU的话）

答案参考：
""")

# 练习答案参考
print("练习1：", torch.ones(4, 3, 2).shape)
print("练习2：", torch.arange(0, 101, 5))
print("练习3：", torch.eye(3))
torch.manual_seed(42)
print("练习4：", torch.rand(2, 2))
