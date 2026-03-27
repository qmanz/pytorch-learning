"""
PyTorch 学习 - 第2课：张量运算与变形
======================================

知识点：
- 张量的基本运算（加减乘除）
- 矩阵乘法
- 张量的变形（reshape, view, squeeze, unsqueeze）
- 索引与切片
- 广播机制

作者：PyTorch学习项目
"""

import torch

# ==================== 知识点1：基本运算 ====================
print("=" * 50)
print("1. 张量的基本运算")
print("=" * 50)

a = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
b = torch.tensor([[5, 6], [7, 8]], dtype=torch.float32)

print(f"张量 a：\n{a}")
print(f"张量 b：\n{b}")

# ----- 1.1 逐元素运算 -----
print("\n>>> 逐元素运算（Element-wise）")
print(f"a + b = \n{a + b}")  # 逐元素相加
print(f"a - b = \n{a - b}")  # 逐元素相减
print(f"a * b = \n{a * b}")  # 逐元素相乘（Hadamard积）
print(f"a / b = \n{a / b}")  # 逐元素相除
print(f"a ** 2 = \n{a ** 2}")  # 逐元素平方

# ----- 1.2 内置函数形式 -----
print("\n>>> 使用torch函数形式")
print(f"torch.add(a, b) = \n{torch.add(a, b)}")
print(f"torch.mul(a, b) = \n{torch.mul(a, b)}")
print(f"torch.sqrt(a) = \n{torch.sqrt(a)}")  # 开方

# ----- 1.3 原地操作（in-place）-----
print("\n>>> 原地操作（节省内存，后缀带_）")
c = a.clone()
print(f"原始c：{c}")
c.add_(5)  # 原地加5，等价于 c = c + 5，但更高效
print(f"c.add_(5)后：{c}")
print("  → 注意：原地操作会改变原张量的值，在求导时要注意！")

# ==================== 知识点2：矩阵乘法 ====================
print("\n" + "=" * 50)
print("2. 矩阵乘法（非常重要！）")
print("=" * 50)

# ----- 2.1 矩阵乘法的定义 -----
# 如果 A 的形状是 (m, n)，B 的形状是 (n, p)
# 那么 A @ B 的结果是 (m, p)

x = torch.randn(3, 4)  # 3行4列
y = torch.randn(4, 5)  # 4行5列

print(f"x 形状：{x.shape}")
print(f"y 形状：{y.shape}")

# 方法1：使用 @ 运算符（推荐，简洁）
z1 = x @ y
print(f"\nx @ y 形状：{z1.shape}")  # 应该是 (3, 5)

# 方法2：使用 torch.matmul()
z2 = torch.matmul(x, y)
print(f"torch.matmul(x, y) 形状：{z2.shape}")

# 方法3：使用 torch.mm()（仅适用于2D矩阵）
z3 = torch.mm(x, y)
print(f"torch.mm(x, y) 形状：{z3.shape}")

# ----- 2.2 批量矩阵乘法（Batch Matrix Multiplication）-----
print("\n>>> 批量矩阵乘法")
# 形状为 (batch, m, n) @ (batch, n, p) = (batch, m, p)
batch_a = torch.randn(10, 3, 4)  # 10个3x4矩阵
batch_b = torch.randn(10, 4, 5)  # 10个4x5矩阵
batch_result = torch.bmm(batch_a, batch_b)
print(f"batch_a: {batch_a.shape}")
print(f"batch_b: {batch_b.shape}")
print(f"batch_result: {batch_result.shape}")

# ==================== 知识点3：张量的变形 ====================
print("\n" + "=" * 50)
print("3. 张量的变形操作")
print("=" * 50)

# ----- 3.1 view vs reshape -----
print("\n>>> view 与 reshape")
original = torch.arange(24)  # 0到23的24个元素
print(f"原始张量：{original}")
print(f"原始形状：{original.shape}")

# view: 改变张量的视图，要求数据在内存中连续
# reshape: 更灵活，必要时可以复制数据
reshaped = original.reshape(2, 3, 4)  # 变为2x3x4
print(f"\nreshape(2, 3, 4) 后：\n{reshaped}")
print(f"新形状：{reshaped.shape}")

# ----- 3.2 squeeze 与 unsqueeze -----
print("\n>>> squeeze 与 unsqueeze（处理维度为1的轴）")

# unsqueeze: 在指定位置插入一个维度为1的轴
# 常用于匹配神经网络的输入维度
flat = torch.tensor([1, 2, 3, 4, 5])
print(f"原始：{flat.shape}")

unsqueezed_0 = flat.unsqueeze(0)  # 在第0维插入
print(f"unsqueeze(0)：{unsqueezed_0.shape}")  # (1, 5)

unsqueezed_1 = flat.unsqueeze(1)  # 在第1维插入
print(f"unsqueeze(1)：{unsqueezed_1.shape}")  # (5, 1)

# squeeze: 移除所有大小为1的维度
squeezed = unsqueezed_0.squeeze()
print(f"squeeze()：{squeezed.shape}")  # (5,)

# ----- 3.3 flatten 与 permute -----
print("\n>>> flatten 与 permute")
img = torch.randn(3, 28, 28)  # 3通道28x28图像
print(f"图像形状（通道x高x宽）：{img.shape}")

# flatten: 展平指定维度
flat_img = img.flatten()  # 展平所有维度
print(f"完全展平：{flat_img.shape}")

# permute: 交换维度顺序
# 常用于图像处理：(C, H, W) -> (H, W, C)
img_hwc = img.permute(1, 2, 0)
print(f"permute(1,2,0)后（高x宽x通道）：{img_hwc.shape}")

# ==================== 知识点4：索引与切片 ====================
print("\n" + "=" * 50)
print("4. 索引与切片")
print("=" * 50)

matrix = torch.arange(16).reshape(4, 4)
print(f"4x4矩阵：\n{matrix}")

# ----- 4.1 基本索引 -----
print("\n>>> 基本索引")
print(f"第0行：{matrix[0]}")
print(f"第0列：{matrix[:, 0]}")
print(f"第1行第2列的元素：{matrix[1, 2]}")

# ----- 4.2 切片 -----
print("\n>>> 切片操作")
print(f"前2行：\n{matrix[:2]}")
print(f"后2列：\n{matrix[:, -2:]}")
print(f"子矩阵[1:3, 1:3]：\n{matrix[1:3, 1:3]}")

# ----- 4.3 高级索引 -----
print("\n>>> 高级索引（使用布尔掩码）")
# 获取所有大于5的元素
mask = matrix > 5
print(f"大于5的掩码：\n{mask}")
print(f"大于5的元素：{matrix[mask]}")

# 使用where
indices = torch.where(matrix > 5)
print(f"大于5的索引：{indices}")

# ==================== 知识点5：广播机制 ====================
print("\n" + "=" * 50)
print("5. 广播机制（Broadcasting）")
print("=" * 50)

# ----- 5.1 广播规则 -----
# 1. 从最后一个维度开始比较
# 2. 两个维度相等，或其中一个为1，则可以广播
# 3. 否则报错

print("\n>>> 广播示例")

# 示例1: (3, 1) + (1, 3) -> (3, 3)
a = torch.tensor([[1], [2], [3]])  # 形状 (3, 1)
b = torch.tensor([[10, 20, 30]])  # 形状 (1, 3)
print(f"a 形状：{a.shape}")
print(f"b 形状：{b.shape}")
print(f"a + b = \n{a + b}")  # 形状 (3, 3)

# 示例2: (3, 4) + (4,) -> (3, 4)
matrix = torch.ones(3, 4)
vector = torch.tensor([1, 2, 3, 4])
print(f"\n矩阵 (3,4) + 向量 (4,)：\n{matrix + vector}")

# 示例3: 实际应用 - 批标准化
batch_data = torch.randn(10, 3, 32, 32)  # 10张3通道32x32图像
mean = torch.randn(3, 1, 1)  # 每个通道的均值
result = batch_data + mean  # 广播到所有图像和空间位置
print(f"\n批数据形状：{batch_data.shape}")
print(f"均值形状：{mean.shape}")
print(f"广播后结果形状：{result.shape}")

# ==================== 知识点6：聚合操作 ====================
print("\n" + "=" * 50)
print("6. 聚合操作（求和、平均、最大最小值）")
print("=" * 50)

x = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
print(f"张量 x：\n{x}")

# 求和
print(f"\n所有元素之和：{x.sum()}")
print(f"沿维度0求和（压缩行）：{x.sum(dim=0)}")  # [1+4, 2+5, 3+6] = [5, 7, 9]
print(f"沿维度1求和（压缩列）：{x.sum(dim=1)}")  # [1+2+3, 4+5+6] = [6, 15]

# 平均值
print(f"\n平均值：{x.mean()}")
print(f"沿维度0平均：{x.mean(dim=0)}")

# 最大最小值
print(f"\n最大值：{x.max()}")
print(f"最小值：{x.min()}")

# 带索引的最大值
max_val, max_idx = x.max(dim=1)
print(f"\n每行最大值：{max_val}")
print(f"每行最大值的位置：{max_idx}")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 创建一个形状为 (4, 5) 的随机张量，计算每列的平均值
2. 将形状 (2, 3, 4) 的张量 reshape 为 (6, 4)
3. 使用广播机制计算：一个 (5, 1) 的向量与一个 (1, 5) 的向量相加
4. 从一个 (3, 224, 224) 的图像张量中提取中心 (3, 112, 112) 区域
5. 实现矩阵乘法：(2, 3, 4) @ (2, 4, 5) = (2, 3, 5)
""")
