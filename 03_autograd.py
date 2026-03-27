"""
PyTorch 学习 - 第3课：自动求导（Autograd）
============================================

知识点：
- 计算图的概念
- requires_grad 属性
- 反向传播（backward）
- 梯度计算
- 阻止梯度跟踪
- 梯度清零的重要性

作者：PyTorch学习项目
"""

import torch

# ==================== 知识点1：计算图基础 ====================
print("=" * 50)
print("1. 计算图与自动求导")
print("=" * 50)

# ----- 1.1 什么是计算图 -----
#
# 计算图是一种有向无环图（DAG），用于表示数学运算：
# - 叶子节点：输入张量（数据）
# - 内部节点：运算操作（如加减乘除）
# - 边：数据流动的方向
#
# PyTorch使用动态计算图，每次前向传播时重新构建

print("""
计算图示例：y = (x + 2) * 3

    x(输入) ----> [+ 2] ----> [× 3] ----> y(输出)
                  ↑              ↑
               常数2          常数3
""")

# ----- 1.2 创建需要梯度的张量 -----
print(">>> 创建需要梯度的张量")

# requires_grad=True 表示PyTorch需要跟踪对此张量的所有操作
# 这样才能在反向传播时计算梯度
x = torch.tensor([2.0, 3.0], requires_grad=True)
print(f"x = {x}")
print(f"x.requires_grad = {x.requires_grad}")
print(f"x.grad = {x.grad}")  # 初始时没有梯度
print(f"x.grad_fn = {x.grad_fn}")  # 叶子节点没有grad_fn

# ==================== 知识点2：前向传播与反向传播 ====================
print("\n" + "=" * 50)
print("2. 前向传播与反向传播")
print("=" * 50)

# ----- 2.1 简单示例 -----
print(">>> 简单示例：y = x^2")
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2  # y = 9

print(f"x = {x}")
print(f"y = x^2 = {y}")
print(f"y.grad_fn = {y.grad_fn}")  # 记录创建y的操作

# 反向传播
y.backward()  # 计算梯度 dy/dx

print(f"\n反向传播后：")
print(f"x.grad = {x.grad}")  # dy/dx = 2x = 6
print(f"  → 解释：y = x² 的导数是 2x，当x=3时，2*3=6")

# ----- 2.2 多变量链式法则 -----
print("\n>>> 链式法则示例：z = 2*x + y")
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)

z = 2 * x + y  # z = 7
print(f"x = {x}, y = {y}")
print(f"z = 2x + y = {z}")

z.backward()

print(f"\nx.grad = {x.grad}")  # dz/dx = 2
print(f"y.grad = {y.grad}")  # dz/dy = 1
print("  → 解释：z对x的偏导数是2，对y的偏导数是1")

# ==================== 知识点3：复杂计算图 ====================
print("\n" + "=" * 50)
print("3. 复杂计算图")
print("=" * 50)

# ----- 3.1 多层计算 -----
print(">>> 多层计算示例")
x = torch.tensor(2.0, requires_grad=True)

# 前向传播
a = x + 2       # a = 4
b = a ** 2      # b = 16
c = b * 3       # c = 48
d = c / 2       # d = 24
y = d.sin()     # y = sin(24)

print(f"x = {x}")
print(f"a = x + 2 = {a}")
print(f"b = a² = {b}")
print(f"c = b * 3 = {c}")
print(f"d = c / 2 = {d}")
print(f"y = sin(d) = {y}")

# 反向传播
y.backward()

print(f"\nx.grad = {x.grad}")
print("  → 计算过程：dy/dx = dy/dd * dd/dc * dc/db * db/da * da/dx")
print("         = cos(d) * 1/2 * 3 * 2a * 1")
print("         = cos(24) * 1/2 * 3 * 2*4 * 1")
print(f"         = {torch.cos(torch.tensor(24.0)) * 0.5 * 3 * 8}")

# ==================== 知识点4：向量/矩阵梯度 ====================
print("\n" + "=" * 50)
print("4. 向量与矩阵的梯度")
print("=" * 50)

# ----- 4.1 向量输入 -----
print(">>> 向量梯度")
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2  # y = [1, 4, 9]

print(f"x = {x}")
print(f"y = x² = {y}")

# 如果y是向量，需要传入gradient参数
# 这相当于计算 y 与某个向量的点积，然后求梯度
v = torch.tensor([1.0, 1.0, 1.0])  # 梯度权重
y.backward(gradient=v)

print(f"\nx.grad = {x.grad}")
print("  → 解释：对每个元素求导，dy/dx = [2x1, 2x2, 2x3] = [2, 4, 6]")

# ----- 4.2 标量输出（推荐做法）-----
print("\n>>> 标量输出（更常见）")
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x ** 2).sum()  # 求和后变成标量

print(f"y = sum(x²) = {y}")
y.backward()  # 标量可以直接backward()

print(f"x.grad = {x.grad}")

# ==================== 知识点5：控制梯度计算 ====================
print("\n" + "=" * 50)
print("5. 控制梯度计算")
print("=" * 50)

# ----- 5.1 阻止梯度跟踪 -----
print(">>> 阻止梯度跟踪的几种方法")

x = torch.tensor(2.0, requires_grad=True)

# 方法1：使用 torch.no_grad()
print("\n方法1：with torch.no_grad()")
with torch.no_grad():
    y_no_grad = x * 2
print(f"y_no_grad.requires_grad = {y_no_grad.requires_grad}")

# 方法2：使用 detach()
print("\n方法2：使用 detach()")
y_detached = (x * 2).detach()
print(f"y_detached.requires_grad = {y_detached.requires_grad}")
print(f"y_detached = {y_detached}")

# 应用场景：
# - 模型推理时不需要梯度，节省内存
# - 冻结部分网络参数
# - 将张量转为NumPy数组

# ----- 5.2 梯度清零 -----
print("\n>>> 梯度清零的重要性")
x = torch.tensor(2.0, requires_grad=True)

# 第一次反向传播
y1 = x ** 2
y1.backward()
print(f"第一次backward后：x.grad = {x.grad}")  # 4

# 第二次反向传播（不清零梯度）
y2 = x ** 3
y2.backward()
print(f"第二次backward后（不清零）：x.grad = {x.grad}")  # 4 + 12 = 16

print("  → 警告：梯度被累加了！这在训练循环中是常见错误")

# 正确的做法：每次反向传播前清零梯度
x.grad.zero_()  # 清零梯度
y3 = x ** 2
y3.backward()
print(f"清零后重新计算：x.grad = {x.grad}")  # 4

# ==================== 知识点6：实际应用 ====================
print("\n" + "=" * 50)
print("6. 实际应用：简单的梯度下降")
print("=" * 50)

# 目标：找到函数 f(x) = (x - 5)^2 的最小值
# 初始值 x = 0，学习率 lr = 0.1

x = torch.tensor(0.0, requires_grad=True)
lr = 0.1

print("优化目标：最小化 f(x) = (x - 5)²")
print(f"初始值：x = {x.item():.4f}")

for step in range(20):
    # 前向传播
    loss = (x - 5) ** 2

    # 反向传播
    loss.backward()

    # 梯度下降更新（在no_grad环境下）
    with torch.no_grad():
        x -= lr * x.grad

    # 清零梯度
    x.grad.zero_()

    if step % 5 == 0:
        print(f"Step {step:2d}: x = {x.item():.4f}, loss = {loss.item():.4f}")

print(f"\n最终值：x = {x.item():.4f}")
print("  → 可以看到x逐渐接近5，这是函数的最小值点")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 计算 f(x) = sin(x) 在 x = π/4 处的导数，并与理论值比较
2. 设 z = x² + y³，计算在 x=2, y=3 时的梯度
3. 解释为什么反向传播后需要清零梯度
4. 用梯度下降法找到 f(x, y) = (x-3)² + (y+2)² 的最小值
5. 使用 torch.no_grad() 计算一个模型的输出，比较内存使用情况

答案参考：
""")

# 练习1答案
import math
x = torch.tensor(math.pi / 4, requires_grad=True)
y = torch.sin(x)
y.backward()
print(f"练习1：sin'(π/4) = {x.grad.item():.6f}")
print(f"理论值：cos(π/4) = {math.cos(math.pi/4):.6f}")

# 练习2答案
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)
z = x**2 + y**3
z.backward()
print(f"\n练习2：∂z/∂x = {x.grad.item()}, ∂z/∂y = {y.grad.item()}")
