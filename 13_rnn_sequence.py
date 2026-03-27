"""
PyTorch 学习 - 第13课：RNN循环神经网络
======================================

知识点：
- RNN基础原理
- LSTM长短期记忆网络
- 序列数据处理
- 字符级语言模型
- 文本生成

作者：PyTorch学习项目
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

print("=" * 50)
print("RNN循环神经网络")
print("=" * 50)

# ==================== 知识点1：RNN原理 ====================
print("""
知识点1：RNN原理
===============

RNN（Recurrent Neural Network）处理序列数据：
- 输入：序列 x1, x2, x3, ..., xT
- 输出：序列 y1, y2, y3, ..., yT
- 特点：有"记忆"，当前输出依赖之前的输入

基本RNN公式：
    h_t = tanh(W_ih * x_t + W_hh * h_{t-1} + b)
    y_t = W_hy * h_t + b_y

其中：
- h_t: 隐藏状态（记忆）
- x_t: 当前输入
- y_t: 当前输出

问题：梯度消失/爆炸，难以学习长距离依赖
""")

# ==================== 知识点2：LSTM ====================
print("\n知识点2：LSTM长短期记忆网络")
print("=" * 50)

print("""
LSTM（Long Short-Term Memory）解决RNN的梯度问题：

三个门控：
1. 遗忘门（Forget Gate）：决定丢弃什么信息
   f_t = σ(W_f · [h_{t-1}, x_t] + b_f)

2. 输入门（Input Gate）：决定存储什么新信息
   i_t = σ(W_i · [h_{t-1}, x_t] + b_i)
   C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C)

3. 输出门（Output Gate）：决定输出什么
   o_t = σ(W_o · [h_{t-1}, x_t] + b_o)

细胞状态更新：
   C_t = f_t * C_{t-1} + i_t * C̃_t

隐藏状态：
   h_t = o_t * tanh(C_t)

优势：可以学习长期依赖关系
""")

# ==================== 知识点3：PyTorch中的RNN ====================
print("\n知识点3：PyTorch中的RNN/LSTM")
print("=" * 50)

# RNN示例
print(">>> nn.RNN 示例")
rnn = nn.RNN(
    input_size=10,   # 输入特征维度
    hidden_size=20,  # 隐藏层维度
    num_layers=2,    # RNN层数
    batch_first=True  # 输入格式为 (batch, seq, feature)
)

# 输入: (batch, seq_len, input_size)
x = torch.randn(5, 15, 10)  # batch=5, seq=15, feature=10
output, hidden = rnn(x)

print(f"输入形状: {x.shape}")
print(f"输出形状: {output.shape}")  # (5, 15, 20)
print(f"隐藏状态: {hidden.shape}")  # (2, 5, 20)，2层

# LSTM示例
print("\n>>> nn.LSTM 示例")
lstm = nn.LSTM(
    input_size=10,
    hidden_size=20,
    num_layers=2,
    batch_first=True
)

output, (hidden, cell) = lstm(x)
print(f"输出形状: {output.shape}")
print(f"隐藏状态: {hidden.shape}")
print(f"细胞状态: {cell.shape}")

# ==================== 知识点4：序列预测示例 ====================
print("\n知识点4：正弦波序列预测")
print("=" * 50)

# 生成正弦波数据

def generate_sine_data(seq_length, n_samples):
    """生成正弦波序列数据"""
    X = []
    y = []
    for _ in range(n_samples):
        # 随机起始点
        start = np.random.rand() * 2 * np.pi
        # 生成序列
        seq = np.sin(np.linspace(start, start + seq_length * 0.1, seq_length + 1))
        X.append(seq[:-1])
        y.append(seq[-1])
    return np.array(X), np.array(y)


seq_length = 20
n_train = 1000
n_test = 200

X_train, y_train = generate_sine_data(seq_length, n_train)
X_test, y_test = generate_sine_data(seq_length, n_test)

# 转换为张量
X_train = torch.FloatTensor(X_train).unsqueeze(-1)  # (n, seq, 1)
y_train = torch.FloatTensor(y_train).unsqueeze(-1)  # (n, 1)
X_test = torch.FloatTensor(X_test).unsqueeze(-1)
y_test = torch.FloatTensor(y_test).unsqueeze(-1)

print(f"序列长度: {seq_length}")
print(f"训练样本: {n_train}")
print(f"输入形状: {X_train.shape}")  # (1000, 20, 1)
print(f"输出形状: {y_train.shape}")  # (1000, 1)


class SinePredictor(nn.Module):
    """正弦波预测器"""

    def __init__(self, input_size=1, hidden_size=50, num_layers=2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (batch, seq, input_size)
        lstm_out, (hidden, cell) = self.lstm(x)

        # 使用最后一个时间步的隐藏状态
        # lstm_out: (batch, seq, hidden_size)
        last_hidden = lstm_out[:, -1, :]  # (batch, hidden_size)

        output = self.fc(last_hidden)  # (batch, 1)
        return output


# 创建模型
model = SinePredictor(input_size=1, hidden_size=50, num_layers=2)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print(f"\n模型结构:\n{model}")

# 训练
print("\n开始训练...")
n_epochs = 50
batch_size = 32

train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

for epoch in range(n_epochs):
    model.train()
    total_loss = 0

    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        output = model(batch_X)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if (epoch + 1) % 10 == 0:
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.6f}")

# 测试
model.eval()
with torch.no_grad():
    predictions = model(X_test)
    test_loss = criterion(predictions, y_test)
    print(f"\n测试损失: {test_loss.item():.6f}")

# ==================== 知识点5：字符级语言模型 ====================
print("\n知识点5：字符级语言模型")
print("=" * 50)

print("""
字符级语言模型：
给定前面的字符，预测下一个字符
例如：输入 "Hell"，预测 "o"
""")

# 示例文本
text = "hello world! hello pytorch! this is a simple character level language model."

# 创建字符映射
chars = sorted(list(set(text)))
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

vocab_size = len(chars)
print(f"字符表大小: {vocab_size}")
print(f"字符表: {chars}")

# 准备训练数据
seq_length = 10

def prepare_data(text, seq_length):
    """准备序列数据"""
    X = []
    y = []
    for i in range(len(text) - seq_length):
        seq = text[i:i + seq_length]
        target = text[i + seq_length]
        X.append([char_to_idx[ch] for ch in seq])
        y.append(char_to_idx[target])
    return torch.LongTensor(X), torch.LongTensor(y)


X, y = prepare_data(text, seq_length)
print(f"训练序列数: {len(X)}")


class CharRNN(nn.Module):
    """字符级RNN"""

    def __init__(self, vocab_size, embed_size=50, hidden_size=128, num_layers=2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.vocab_size = vocab_size

        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        # x: (batch, seq)
        embedded = self.embedding(x)  # (batch, seq, embed)

        if hidden is None:
            lstm_out, hidden = self.lstm(embedded)
        else:
            lstm_out, hidden = self.lstm(embedded, hidden)

        output = self.fc(lstm_out[:, -1, :])  # (batch, vocab_size)
        return output, hidden

    def init_hidden(self, batch_size):
        """初始化隐藏状态"""
        return (torch.zeros(self.num_layers, batch_size, self.hidden_size),
                torch.zeros(self.num_layers, batch_size, self.hidden_size))


# 训练字符模型（简化的训练）
char_model = CharRNN(vocab_size)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(char_model.parameters(), lr=0.01)

print("\n训练字符模型...")
n_epochs = 100

for epoch in range(n_epochs):
    optimizer.zero_grad()
    output, _ = char_model(X)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}")

# 生成文本
print("\n>>> 生成文本")

def generate_text(model, start_str, length=50):
    """生成文本"""
    model.eval()
    input_seq = torch.LongTensor([char_to_idx[ch] for ch in start_str]).unsqueeze(0)

    generated = start_str
    hidden = None

    # 预热
    with torch.no_grad():
        for i in range(len(start_str) - seq_length):
            _, hidden = model(input_seq[:, i:i+seq_length], hidden)

    input_seq = input_seq[:, -seq_length:]

    with torch.no_grad():
        for _ in range(length):
            output, hidden = model(input_seq, hidden)
            _, top_idx = torch.topk(torch.softmax(output, dim=1), 1)
            predicted_char = idx_to_char[top_idx.item()]
            generated += predicted_char

            # 更新输入序列
            input_seq = torch.cat([input_seq[:, 1:], top_idx], dim=1)

    return generated


start = "hello worl"
generated = generate_text(char_model, start, length=20)
print(f"起始: '{start}'")
print(f"生成: '{generated}'")

# ==================== 知识点6：GRU ====================
print("\n知识点6：GRU（门控循环单元）")
print("=" * 50)

print("""
GRU是LSTM的简化版本：
- 只有两个门：更新门和重置门
- 参数量更少，计算更快
- 在很多任务上和LSTM效果相当

GRU公式：
    z_t = σ(W_z · [h_{t-1}, x_t])  # 更新门
    r_t = σ(W_r · [h_{t-1}, x_t])  # 重置门
    h̃_t = tanh(W · [r_t * h_{t-1}, x_t])  # 候选状态
    h_t = (1 - z_t) * h_{t-1} + z_t * h̃_t  # 更新状态
""")

# GRU示例
gru = nn.GRU(
    input_size=10,
    hidden_size=20,
    num_layers=2,
    batch_first=True
)

x = torch.randn(5, 15, 10)
output, hidden = gru(x)
print(f"GRU输出: {output.shape}")
print(f"GRU隐藏: {hidden.shape}")

# ==================== 课后练习 ====================
print("\n" + "=" * 50)
print("课后练习")
print("=" * 50)
print("""
1. 修改正弦波预测器，使用GRU替代LSTM，比较效果
2. 增加序列长度，观察LSTM对长序列的建模能力
3. 实现一个多对多的序列到序列模型（如机器翻译）
4. 添加Dropout到LSTM中，观察对过拟合的影响
5. 使用双向LSTM（nn.LSTM中的bidirectional=True）

提示：
- LSTM适合学习长期依赖
- GRU参数量更少，计算更快
- 双向RNN可以同时利用过去和未来的信息
""")
