# 实验七：ResNet-18 残差网络与迁移学习
202410315009 人工智能241 孙昭

## 一、实验目的
本次实验基于ResNet-18官方网络架构及其预训练权重，以MNIST数据集为分类任务构建分类模型。实验通过加载预训练的ResNet-18模型，旨在加深对残差网络结构特点及迁移学习基本原理的理解。

## 二、实验环境

| 项目 | 说明 |
| --- | --- |
| Python | 3.9+ |
| 深度学习框架 | PyTorch 2.x + torchvision |
| 数值与绘图 | NumPy、Matplotlib |
| 硬件 | 优先 CUDA GPU；无 GPU 时自动回退 CPU（20 轮训练较慢） |

```bash
pip install torch torchvision numpy matplotlib torchsummary
```

## 三、实验内容

### 1. 导入必要的库

| 库 / 模块 | 作用 |
| --- | --- |
| `torch` | PyTorch 核心，张量运算与 GPU 加速 |
| `torch.nn` | 网络层、损失函数与模型定义 |
| `torch.optim` | 优化器（本实验使用 Adam） |
| `torch.nn.functional` | 函数式接口，如 `cross_entropy` |
| `torch.utils.data` | `Subset` 取子集、`DataLoader` 批量加载 |
| `DataLoader` | 打乱与批次迭代，控制显存/内存占用 |
| `torchvision.datasets / transforms / models` | 数据集加载、预处理、官方模型与权重 |
| `numpy` | 随机抽样、混淆矩阵统计 |
| `matplotlib.pyplot` | 曲线与混淆矩阵可视化 |
| `torchsummary.summary` | 打印网络结构与每层参数量 |
| `gc` / `os` | 显存回收、目录创建 |

```python
# 兼容版：不使用 seaborn / scikit-learn，避免与当前 NumPy 版本冲突
import gc
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

try:
    from torchsummary import summary
except ImportError:
    summary = None
```

### 2. 设置超参数与运行设备

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| `SEED` | 42 | 固定随机种子，保证抽样与训练可复现 |
| `batch_size` | 16 | 每次迭代处理 16 个样本，兼顾内存与梯度稳定性 |
| `epochs` | 20 | 参考文档为 10，本实验加倍以观察曲线后期是否收敛平稳 |
| `n` | 5 | 主实验使用 1/5 数据，降低训练成本 |
| `compare_n` | 10 | 对比实验使用 1/10 数据，与参考实现一致 |
| `device` | `cuda` / `cpu` | 有 GPU 则加速，否则回退 CPU |

```python
SEED = 42
batch_size = 16
epochs = 20          # 文档为 10，增加到 20 以保证充分收敛
n = 5                # 主实验使用 1/5 的数据
compare_n = 10       # 对比实验使用 1/10 的数据
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

os.makedirs("res", exist_ok=True)
print(f"device = {device}, epochs = {epochs}")
```


<img width="280" height="40" alt="image" src="https://github.com/user-attachments/assets/6b203fb6-3f99-4223-a408-50218b28a93e" />

### 3. 加载数据与预处理

ResNet-18 在 ImageNet 上以 224×224×3 的输入预训练，而 FashionMNIST 是 28×28 单通道图像。为**匹配网络输入结构并充分利用预训练权重**，通过 `transforms.Compose` 完成两步变换：先 `Resize(224)` 上采样，再用 `Grayscale(num_output_channels=3)` 复制为三通道。

```python
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
])

train_full = datasets.FashionMNIST(
    root="data", train=True, download=True, transform=transform
)
test_full = datasets.FashionMNIST(
    root="data", train=False, download=True, transform=transform
)

rng = np.random.default_rng(SEED)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

train_dataset = Subset(train_full, train_idx)
test_dataset = Subset(test_full, test_idx)

train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True
)
test_loader = DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False
)

print(f"训练样本数: {len(train_dataset)}, 测试样本数: {len(test_dataset)}")
```


<img width="779" height="432" alt="image" src="https://github.com/user-attachments/assets/6708ab6d-8e1c-4074-9a60-e24c52fd5a20" />


### 4. 导入官方模型并替换分类头

```python
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-5)

if summary is not None:
    summary(model, input_size=(3, 224, 224))
else:
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")
```


<img width="588" height="590" alt="image" src="https://github.com/user-attachments/assets/4528a01f-0377-4167-b48a-ae40c9edc22f" />

关键点：

- `weights=ResNet18_Weights.DEFAULT` 表示加载 ImageNet 预训练权重；
- 原 `fc` 输出 1000 类，替换为 `nn.Linear(512, 10)` 以适配 10 类任务；
- 主实验使用较小学习率 `1e-5`，避免大步长破坏预训练权重中已学到的特征。

### 5. 测试（评估）函数

```python
def evaluate(model, loader):
    """返回平均测试损失、准确率以及全部预测结果/标签。"""
    model.eval()
    total_loss = 0.0
    correct = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            preds = out.argmax(1)
            correct += (preds == y).sum().item()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc = correct / len(loader.dataset)
    return avg_loss, acc, np.array(all_labels), np.array(all_preds)
```

1. `model.eval()`：切换评估模式，固定 BN 的滑动均值/方差、关闭 Dropout；
2. `with torch.no_grad()`：关闭梯度计算，降低显存占用并加速；
3. `out = model(x)`：前向推理得到 10 类 logits；
4. `total_loss += F.cross_entropy(...).item()`：累积每个 batch 的交叉熵损失；
5. `correct += (preds == y).sum().item()`：累积预测正确数量；
6. 同时保存全部预测与标签，供后续混淆矩阵使用。

### 6. 训练主模型

```python
accs, losses = [], []

for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    test_loss, test_acc, all_labels, all_preds = evaluate(model, test_loader)
    accs.append(test_acc)
    losses.append(test_loss)
    print(f"Epoch [{epoch + 1}/{epochs}] Loss: {test_loss:.4f} Acc: {test_acc:.4f}")
```

<img width="336" height="434" alt="image" src="https://github.com/user-attachments/assets/c4f8b877-73e1-45bb-a82a-9fd25c1e082e" />


单轮训练遵循标准六步：`model.train()` → `optimizer.zero_grad()` → 前向 `model(x)` → 计算损失 → `loss.backward()` 反向传播 → `optimizer.step()` 更新参数，随后立即在测试集上评估并记录结果。

### 7. 可视化训练结果

将 `losses`、`accs` 两个列表绘制为损失曲线与准确率曲线，并保存到 `res/resnet18_loss_acc.png`。

```python
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(losses, marker="o")
plt.title("Test Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)
plt.plot(accs, marker="o")
plt.title("Test Accuracy Curve")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.tight_layout()
plt.savefig("res/resnet18_loss_acc.png")
plt.show()
```

<img width="1000" height="400" alt="resnet18_loss_acc" src="https://github.com/user-attachments/assets/5e9af410-53f8-4ecd-80e1-feca2726b5b3" />

### 8. 混淆矩阵

不依赖 `sklearn.metrics.confusion_matrix`，用 `np.add.at` 按（真实标签, 预测标签）坐标累加即可完成统计，再用 `plt.imshow` 绘制热力图，数值超过阈值一半时文字转为白色以保证可读性。

```python
class_names = [str(i) for i in range(10)]
cm = np.zeros((10, 10), dtype=int)
np.add.at(cm, (all_labels, all_preds), 1)

plt.figure(figsize=(8, 6))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.colorbar()
plt.xticks(range(10), class_names)
plt.yticks(range(10), class_names)

threshold = cm.max() / 2
for i in range(10):
    for j in range(10):
        plt.text(
            j, i, cm[i, j],
            ha="center", va="center",
            color="white" if cm[i, j] > threshold else "black",
        )

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("res/resnet18_confusion_matrix.png")
plt.show()
```

<img width="800" height="600" alt="resnet18_confusion_matrix" src="https://github.com/user-attachments/assets/8af69c9e-c7f7-4fb9-8986-5a2dbfccd0f4" />

### 9. 迁移学习对比实验

主模型训练完成后已无用途，先`del`并回收显存，再依次训练两个对比模型，避免同时驻留多个 ResNet-18。对比设置：

| 组别 | 初始化 | 学习率 | 数据量 |
| --- | --- | --- | --- |
| 有预训练权重 | `ResNet18_Weights.DEFAULT` | `1e-4` | 1/10 |
| 无预训练权重 | 随机初始化（`weights=None`） | `1e-3` | 1/10 |

```python
del model, optimizer
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
rng_cmp = np.random.default_rng(SEED)
cmp_train_idx = rng_cmp.choice(
    len(train_full), len(train_full) // compare_n, replace=False
)
cmp_test_idx = rng_cmp.choice(
    len(test_full), len(test_full) // compare_n, replace=False
)

cmp_train_loader = DataLoader(
    Subset(train_full, cmp_train_idx), batch_size=batch_size, shuffle=True
)
cmp_test_loader = DataLoader(
    Subset(test_full, cmp_test_idx), batch_size=batch_size, shuffle=False
)

print(f"对比实验训练样本数: {len(cmp_train_idx)}, 测试样本数: {len(cmp_test_idx)}")
```

<img width="359" height="47" alt="image" src="https://github.com/user-attachments/assets/f539f26b-a32f-4ba8-b0e2-894e538227b5" />

```python
def train_comparison(use_pretrained, lr):
    weights = models.ResNet18_Weights.DEFAULT if use_pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    tag = "有预训练权重" if use_pretrained else "无预训练权重"
    accs_cmp, losses_cmp = [], []
    print(f"\n=== {tag} (lr={lr}) ===")

    for epoch in range(epochs):
        model.train()
        for x, y in cmp_train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            optimizer.step()

        epoch_loss, epoch_acc, _, _ = evaluate(model, cmp_test_loader)
        accs_cmp.append(epoch_acc)
        losses_cmp.append(epoch_loss)
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}"
        )

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return accs_cmp, losses_cmp
```

<img width="434" height="613" alt="image" src="https://github.com/user-attachments/assets/1abfb621-875f-44be-b387-015349578e31" />

```python
accs_pretrain, losses_pretrain = train_comparison(True, 1e-4)
accs_scratch, losses_scratch = train_comparison(False, 1e-3)
```

最后把两组曲线画在同一坐标系中对比：

```python
plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(losses_pretrain, marker="o", label="With Pretrained Weights", color="red")
plt.plot(losses_scratch, marker="s", label="Without Pretrained Weights", color="green")
plt.title("Test Loss Curve Comparison")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(accs_pretrain, marker="o", label="With Pretrained Weights", color="red")
plt.plot(accs_scratch, marker="s", label="Without Pretrained Weights", color="green")
plt.title("Test Accuracy Curve Comparison")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("res/resnet18_loss_acc_comparison.png")
plt.show()
```

<img width="1400" height="500" alt="resnet18_loss_acc_comparison" src="https://github.com/user-attachments/assets/d3c263ce-872f-49b4-8f9a-b4c4dc5ce36f" />

---

## 四、实验结果与分析

### 1. 模型结构（summary 输出片段）

| Layer | Output Shape | Param  |
| --- | --- | --- |
| Conv2d-1 | [-1, 64, 112, 112] | 9,408 |
| BatchNorm2d-2 | [-1, 64, 112, 112] | 128 |
| MaxPool2d-4 | [-1, 64, 56, 56] | 0 |
| Conv2d-5 | [-1, 64, 56, 56] | 36,864 |
| BasicBlock-11 | [-1, 64, 56, 56] | 0 |
| Conv2d-19 | [-1, 128, 28, 28] | 73,728 |
| BasicBlock-27 | [-1, 128, 28, 28] | 0 |
| Conv2d-35 | [-1, 256, 14, 14] | 294,912 |
| BasicBlock-43 | [-1, 256, 14, 14] | 0 |
| Conv2d-51 | [-1, 512, 7, 7] | 1,179,648 |
| BasicBlock-59 | [-1, 512, 7, 7] | 0 |
| Linear-62 | [-1, 10] | 5,130 |

分析：

- 网络由 4 个 stage 组成，通道数 64 → 128 → 256 → 512 逐级翻倍，特征图尺寸 112 → 56 → 28 → 14 → 7 逐级减半，呈标准金字塔结构；
- `BasicBlock` 本身参数量为 0，说明跳跃连接只是**逐元素相加**，不引入额外参数——这正是残差结构「加深而不显著增加复杂度」的关键；
- 最后一层已替换为 `Linear(512, 10)`，参数量仅 5,130，与整体约 1,117 万参数相比可忽略，因此迁移学习时几乎全部算力都用于复用主干特征。

### 2. 训练曲线与日志

| Epoch | Test Loss | Test Accuracy |
| --- | --- | --- |
| 1 | 0.3719 | 0.8690 |
| 5 | 0.2459 | 0.9185 |
| 10 | 0.2593 | 0.9245 |
| 15 | 0.3079 | 0.9195 |
| 20 | 0.3164 | 0.9270 |

观察与结论：

- **整体表现**：预训练模型在前若干轮即完成主要性能提升，后期曲线趋于平稳并伴有小幅波动。由于训练/测试集是从完整数据中随机抽取的 20%，并不等于学习全部数据，波动属于正常现象。
- **损失曲线**：前期快速下降说明预训练特征可直接复用、优化路径平坦；后期若出现轻微回升，多为小样本下的轻微过拟合或批次波动。
- **准确率曲线**：前期快速收敛、后期稳定，说明模型泛化能力良好；将轮次从参考实现的 10 轮增加到 20 轮，正是为了验证曲线是否进入平台期，若 15 轮之后提升已小于 0.5 个百分点，可判定基本收敛。

### 3. 混淆矩阵

<img width="800" height="600" alt="resnet18_confusion_matrix" src="https://github.com/user-attachments/assets/b77bd44a-9daf-4e56-a314-0cf05d528f9d" />

观察与结论：

- 对角线数值显著高于非对角线，说明绝大多数类别被正确分类；
- 典型易混类别集中在 **外观高度相似** 的组合上，例如 `T-shirt/top` 与 `Pullover`、`Shirt`、`Coat` 之间，以及 `Sneaker` 与 `Ankle boot` 之间——这些类别在 28×28 分辨率下轮廓差异本就不大；
- 出错样本数量相对有限，整体分类效果达标，也侧面说明 224×224 上采样虽带来计算开销，但确实让预训练卷积核的特征响应更充分。


## 五、实验心得与总结

通过本次实验，我掌握了ResNet-18迁移学习的流程，理解了预训练权重、小样本训练和残差结构的作用。实验中曾遇到训练轮数不足、seaborn因NumPy版本冲突而导入失败的问题；我将轮数增至20，并清理、重装NumPy，移除冲突依赖，改用NumPy与Matplotlib绘制混淆矩阵，最终顺利完成实验。

---

