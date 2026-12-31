# 实验八：自编码器（Autoencoder）
202410315009 人工智能241 孙昭

## 一、实验目的

本次实验基于 PyTorch，在 MNIST 手写数字数据集上构建并训练一个全连接自编码器（Autoencoder）。实验通过编码器把 28×28 的灰度图像压缩为 64 维潜在表示，再由解码器将潜在表示还原为图像，并以输入图像本身作为监督信号、以均方误差（MSE）作为重构损失。通过本次实验，旨在加深对自编码器“编码—瓶颈—解码”结构、无标签重构学习以及潜在表示压缩作用的理解，同时观察训练轮数对损失收敛的影响。

## 二、实验环境

| 项目 | 说明 |
| --- | --- |
| Python | 3.10.21（本次 Notebook 实际内核） |
| 深度学习框架 | PyTorch + torchvision |
| 数值与绘图 | Matplotlib |
| 运行设备 | CPU（代码未显式指定 GPU 设备） |
| 数据集 | MNIST，由 torchvision 自动下载并保存在 `./data` |

```bash
pip install torch torchvision matplotlib
```

## 三、实验内容

### 1. 导入必要的库

| 库 / 模块 | 作用 |
| --- | --- |
| `torch` | PyTorch 核心，张量运算、自动求导与随机种子设置 |
| `torch.nn` | 网络层、激活函数、损失函数与模型定义 |
| `torch.optim` | 优化器（本实验使用 Adam） |
| `torchvision.datasets` | 加载 MNIST 数据集 |
| `torchvision.transforms` | 图像预处理，本实验使用 `ToTensor()` |
| `torch.utils.data.DataLoader` | 按批次加载、打乱训练数据 |
| `matplotlib.pyplot` | 绘制原图与重建图像 |

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 固定随机种子，便于复现实验结果
torch.manual_seed(42)
```

### 2. 设置超参数与随机种子

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `SEED` | 42 | 固定随机种子，保证参数初始化与训练过程尽量可复现 |
| `num_epochs` | **50** | 参考代码为 20 轮；本实验增加到 50 轮，使模型得到更充分的训练并观察损失是否收敛 |
| `batch_size` | 64 | 每次迭代处理 64 张图像，兼顾训练速度与梯度稳定性 |
| `learning_rate` | `1e-3` | Adam 优化器的学习率 |
| 优化器 | Adam | 为各参数自适应调整更新步长 |
| 损失函数 | MSELoss | 计算原图与重建图之间的均方误差 |
| 潜在表示维度 | 64 | 编码器输出的瓶颈层维度 |

本实验最重要的改动是训练轮数。Notebook 中实际执行的训练配置为 `num_epochs = 50`，训练日志也从 `Epoch [1/50]` 一直记录到 `Epoch [50/50]`。除训练轮数外，网络结构、批大小、学习率和优化器等均与参考代码保持一致。

```python
torch.manual_seed(42)   # 固定随机种子

num_epochs = 50         # 参考代码为 20，本实验增加到 50 轮
```

### 3. 加载数据与预处理

MNIST 训练集包含 60,000 张 28×28 的灰度手写数字图像。`transforms.ToTensor()` 会把 PIL 图像转换为浮点张量，并把像素值从 0～255 线性缩放到 0～1；此时单张图像的形状为 `[1, 28, 28]`。`DataLoader` 按 64 张一批组织数据，并在每个 epoch 开始时打乱顺序。

```python
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
```

要点：

- 输入像素范围为 0～1，与解码器末尾 Sigmoid 的输出范围一致；
- 每个 epoch 约有 938 个 batch，50 个 epoch 约进行 46,900 次参数更新；
- 本实验只使用 MNIST 训练集，没有另外划分验证集或测试集。

### 4. 构建自编码器模型

模型由编码器和解码器两部分组成：

- **编码器**：`Linear(784, 128) → ReLU → Linear(128, 64) → ReLU`，将展平后的 784 维图像压缩为 64 维潜在表示；
- **解码器**：`Linear(64, 128) → ReLU → Linear(128, 784) → Sigmoid`，从 64 维潜在表示重建 784 维图像；
- 隐藏层使用 ReLU 提供非线性表达能力；输出层使用 Sigmoid，把重建像素限制在 0～1 之间，以匹配归一化后的输入。

```python
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # 编码层
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        # 解码层
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()  # 使用Sigmoid函数以确保输出在0到1之间，适合像素值
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
```

整个网络可概括为：

`784 → 128 → 64（潜在表示）→ 128 → 784`

其中 64 维层是信息瓶颈。模型必须把输入的主要笔画与轮廓信息压缩到这 64 个数值中，再由解码器恢复出整张图像。

### 5. 定义损失函数与优化器

采用均方误差作为重构损失，并使用 Adam 优化器更新参数，学习率设为 `1e-3`。

```python
model = Autoencoder()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
```

`nn.MSELoss()` 默认对所有元素取平均，因此损失可表示为：

`L = (1 / (N × 784)) × Σ (x̂ᵢ − xᵢ)²`

其中 `x` 是原始展平图像，`x̂` 是模型的重建结果，`N` 为批次大小。该损失越小，说明重建像素整体上越接近原图。

### 6. 训练模型

训练时不需要使用数字类别标签，每个 batch 读取图像后直接忽略标签，将 `[64, 1, 28, 28]` 展平为 `[64, 784]`。随后依次完成前向传播、计算损失、清空梯度、反向传播和参数更新。

```python
num_epochs = 50
for epoch in range(num_epochs):
    for data in train_loader:
        inputs, _ = data
        inputs = inputs.view(inputs.size(0), -1)  # 展平图片

        # 前向传播
        outputs = model(inputs)
        loss = criterion(outputs, inputs)

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
```

训练过程说明：

1. 外层循环控制训练轮数，本实验为 **50 个 epoch**；
2. 内层循环逐批读取 `inputs` 和标签，但标签用 `_` 接收，不参与损失计算；
3. `inputs.view(inputs.size(0), -1)` 将每张图像展平成 784 维向量；
4. `outputs = model(inputs)` 得到重建结果，`criterion(outputs, inputs)` 比较重建图与原图；
5. `optimizer.zero_grad()` 清空上一批次的梯度，`loss.backward()` 反向传播，`optimizer.step()` 更新权重。

> 注意：`print` 位于内层 `for data in train_loader` 循环之外，因此每轮输出的是该 epoch **最后一个 batch** 的损失，而不是整轮所有 batch 的平均损失。由于 `shuffle=True`，每个 epoch 的最后一个 batch 都不同，日志数值会出现正常的批次波动。

### 7. 可视化重建结果

训练结束后调用 `visualize_reconstruction`，在一个随机训练批次中取前 5 张图像，比较原始图像与模型重建图像。

```python
def visualize_reconstruction(model, images, rows=10):
    model.eval()  # 将模型设置为评估模式
    images = images.view(images.size(0), -1)  # 展平图片
    with torch.no_grad():
        reconstructions = model(images)

    # 将重建的图像转换回图片格式
    reconstructions = reconstructions.view(reconstructions.size(0), 1, 28, 28)
    plt.figure(figsize=(15, 5))
    for i in range(rows):
        plt.subplot(2, rows, i+1)
        plt.imshow(images[i].reshape(28, 28), cmap='gray')
        plt.axis('off')
        plt.subplot(2, rows, rows+i+1)
        plt.imshow(reconstructions[i].reshape(28, 28), cmap='gray')
        plt.axis('off')
    plt.tight_layout()
    plt.show()
```

```python
images, _ = next(iter(train_loader))
visualize_reconstruction(model, images, rows=5)
```

`model.eval()` 将模型切换到评估模式，`torch.no_grad()` 关闭梯度记录以降低推理开销。由于潜在表示和重建结果都是 784 维向量，需要分别用 `reshape(28, 28)` 和 `view(-1, 1, 28, 28)` 还原为图像形式后显示。

---

## 四、实验结果与分析

### 1. 模型结构与参数量

按各全连接层的权重和偏置计算，模型参数量如下（`B` 表示 `batch_size`）：

| 阶段 | 层 / 操作 | 输出形状 | 参数量 |
| --- | --- | --- | ---: |
| 输入 | 图像展平 | [B, 784] | 0 |
| 编码器 | Linear(784, 128) | [B, 128] | 100,480 |
| 编码器 | ReLU | [B, 128] | 0 |
| 编码器 | Linear(128, 64) | [B, 64] | 8,256 |
| 编码器 | ReLU | [B, 64] | 0 |
| 解码器 | Linear(64, 128) | [B, 128] | 8,256 |
| 解码器 | ReLU | [B, 128] | 0 |
| 解码器 | Linear(128, 784) | [B, 784] | 101,136 |
| 解码器 | Sigmoid | [B, 784] | 0 |
| **合计** |  |  | **218,128** |

分析：

- 输入由 784 维压缩到 64 维，潜在表示的维度仅为原来的约 **8.2%**，相当于约 12.25 倍的维度压缩，迫使模型学习图像中最主要的笔画与轮廓信息；
- 参数量主要集中在编码器第一层（100,480）和解码器最后一层（101,136），二者合计占全模型约 92.4%；
- 模型共有约 21.8 万个可训练参数，规模较小，适合在 CPU 上完成 50 轮训练；
- 全连接网络需要先把二维图像展平，忽略了像素之间的空间邻域与平移不变性，这是该结构的主要局限。

### 2. 训练日志与收敛分析

本次实验将 `num_epochs` 从参考代码的 20 改为 **50**。50 轮训练日志截图如下（中间部分在截图中以省略号折叠）：

<img width="430" alt="50轮训练日志截图" src="images/training_log.png" />

根据 Notebook 完整输出绘制的损失曲线如下（浅色为每轮最后一个 batch 的日志损失，深色为 5 轮滑动平均）：

<img width="1000" alt="50轮训练损失曲线" src="images/training_loss_curve.png" />

日志中部分代表性数值如下：

| Epoch | 1 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Loss | 0.0043 | 0.0052 | 0.0053 | 0.0042 | 0.0041 | 0.0053 | 0.0043 | 0.0044 | 0.0044 | 0.0039 | 0.0046 |

为了更清楚地观察后期是否收敛，将 50 轮日志按 10 轮一组统计：

| 训练阶段 | 平均 Loss | 最小 Loss | 最大 Loss |
| --- | ---: | ---: | ---: |
| 第 1～10 轮 | 0.00473 | 0.0040 | 0.0053 |
| 第 11～20 轮 | 0.00476 | 0.0041 | 0.0062 |
| 第 21～30 轮 | 0.00434 | 0.0035 | 0.0053 |
| 第 31～40 轮 | 0.00436 | 0.0038 | 0.0047 |
| 第 41～50 轮 | 0.00430 | 0.0039 | 0.0047 |

观察与结论：

- **整体趋势**：第 1 轮 Loss 为 0.0043，全过程最低值为第 29 轮的 0.0035，最高值为第 11 轮的 0.0062，最终第 50 轮为 0.0046。由于 MNIST 大部分像素是黑色背景，而输入输出均在 0～1 之间，MSE 很快就能降到约 0.005 的量级。
- **50 轮训练后的收敛表现**：第 1～20 轮的平均 Loss 为 0.004745，第 21～50 轮的平均 Loss 为 0.004333，后半程较前 20 轮降低约 **8.7%**；最后 20 轮的日志值标准差约为 0.00027，而前 20 轮约为 0.00055，波动明显收窄。最后 10 轮的 Loss 全部落在 0.0039～0.0047 之间，均值为 0.00430，说明增加至 50 轮后模型进入了较稳定的收敛平台，不再出现持续的明显下降。
- **为何曲线不是单调下降**：代码每轮只取最后一个 batch 的 `loss.item()`，且 `shuffle=True` 会让每轮最后一批样本不同，因此单轮数值存在正常抖动，不能把某一次回升误判为训练发散。若以整轮平均损失或固定验证集上的重构误差为指标，曲线会更平稳。
- **继续增加轮数的收益有限**：第 21～30、31～40、41～50 轮的平均 Loss 分别为 0.00434、0.00436、0.00430，已基本持平。因此就本次日志而言，50 轮足以让损失收敛；继续增加到更多轮数预计难以带来显著改善。

### 3. 重建结果分析

第 50 轮训练后，从训练集中随机取出的 5 张图像及其重建结果如下（**上排为原始图像，下排为重建图像**）：

<img width="1000" alt="autoencoder_reconstruction" src="images/autoencoder_reconstruction.png" />

观察与结论：

- **整体轮廓保持较好**：下排重建图能够辨认出上排对应的数字形状，数字 4 的交叉与斜笔画、数字 2 的弯曲轮廓、数字 0 的闭合环形等主要结构均被保留，说明 64 维潜在表示已编码了重建所需的关键形状信息。
- **细节出现一定模糊**：重建图整体比原图更平滑，细笔画（例如第二列的细长数字 1）边缘不够锐利，局部灰度分布也与原图略有差异。这是 64 维瓶颈压缩与 MSE 重构共同作用的结果：模型倾向于给出较平滑、平均意义上的笔画，而难以完全保留高频边缘细节。
- **损失低不等于所有细节都完美**：MNIST 图像的黑色背景占绝大多数像素，MSE 对每个像素等权平均，因此损失主要由数量多且容易拟合的背景像素决定。约 0.004～0.005 的整体损失较小（对应 RMSE 约为 0.066～0.068），但前景笔画宽度、边缘等细节仍可能存在可见偏差，需要结合重建图定性判断。
- **评估范围有限**：本实验只在训练集的随机批次上展示了 5 个样本，没有在独立测试集上计算重构误差或 PSNR、SSIM 等指标，因此该图主要反映模型对训练样本的压缩与还原效果，尚不能完全代表泛化性能。

## 五、实验心得与总结

通过本次实验，我掌握了使用 PyTorch 构建自编码器的完整流程：用 `nn.Module` 定义编码器和解码器，将图像展平后以自身为重构目标，用 MSELoss 计算误差，再通过 Adam 完成反向传播与参数更新。实验让我直观理解了“编码器压缩、瓶颈层约束、解码器还原”的思想：64 维潜在表示在保留数字主要形状的同时，也不可避免地损失了部分细节，因此重建图会出现轻微模糊。

本次实验重点将训练轮数由参考代码的 20 轮增加到了 **50 轮**。日志显示，后半程的平均 Loss 从前期约 0.00475 降至约 0.00433，最后 10 轮稳定在 0.0039～0.0047 之间，最终 Loss 为 0.0046，说明延长训练使损失进入了更稳定的收敛平台。与此同时，我也认识到每轮打印的只是最后一个 batch 的损失，`shuffle=True` 带来的样本变化会使日志上下波动；今后可以记录每轮平均损失，并在独立测试集上评估重构误差，以更严谨地判断收敛和泛化。后续还可以尝试卷积自编码器以利用图像的空间结构，或对 64 维潜在空间进行可视化，进一步理解模型学到的特征表示。运行过程中，MNIST 的原始下载地址返回 404，torchvision 自动回退到备用镜像后成功下载，这也提醒我要关注在线数据源和运行环境的变化。

---
