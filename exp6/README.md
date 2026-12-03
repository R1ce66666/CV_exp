# 实验六：Inception网络
202410315009 人工智能241 孙昭
## 一、实验目的
本次实验在基于Inception-v3官方网络架构及官方权重，通过训练Fashion-MNIST数据集去做分类模型，旨在通过这次实验理解Inception网络的构建和结构等知识。并且这次是直接调用官方的Inceptionv3权重，所以这更是一次迁移学习的实验，帮助我从这次迁移学习的实验中理解迁移学习的理论知识。

## 二、实验内容
### 1.导入必要库
1. `torch`：PyTorch 核心库，提供张量运算、自动微分、GPU 加速等基础功能，是整个深度学习代码的底层支撑。
2. `torch.nn as nn`：神经网络模块，内置卷积、线性层、激活函数等网络组件，用来搭建模型。
3. `torch.nn.functional as F`：函数式接口，提供交叉熵损失、池化等无状态运算，灵活调用。
4. `torch.optim as optim`：优化器模块，包含 Adam、SGD 等算法，负责更新模型参数、反向传播优化。
5. `torchvision`：计算机视觉配套库，`datasets` 提供 FashionMNIST 等数据集；`transforms` 做图像预处理；`models` 提供 Inception-v3 等预训练模型。
6. `torch.utils.data.Subset`：数据集子集工具，可以从完整数据集中抽取一部分样本，用于缩小训练规模。
7. `torchsummary`：模型结构可视化工具，打印网络参数量、每层输出形状，方便查看模型结构。
8. `numpy as np`：数值计算库，这里用来随机采样划分训练、测试子集，生成随机索引。
<img width="954" height="343" alt="image" src="https://github.com/user-attachments/assets/20ff3fee-69fe-43f8-92eb-107ea8d0a149" />

### 2.创建全局变量
1. `batch_size = 16`：批次大小，一次送入模型 16 张图片进行计算，平衡显存占用和训练稳定性。
2. `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`：自动选择运算设备，如果电脑支持 CUDA 就使用 GPU 加速训练，否则回退到 CPU 运行。
<img width="619" height="50" alt="image" src="https://github.com/user-attachments/assets/d1dae65b-d9fb-466b-8c0f-ea0f258009ff" />

### 3.加载MNIST数据集
1. `transforms.Compose` 串联预处理：把图片缩放到 299×299、灰度图转为 3 通道、转为张量，适配 Inception-v3 的输入要求；
2. 加载 FashionMNIST 完整训练集和测试集，自动下载；
3. 设置随机种子，无放回抽样，从中选出部分样本，用 `Subset` 构造子集；
4. 通过 `DataLoader` 封装，训练集打乱顺序，测试集不打乱，按 batch_size 分批读取数据，供后续训练。
<img width="806" height="396" alt="image" src="https://github.com/user-attachments/assets/14beae0a-7e67-4b90-b132-7e8c94c3591c" />

### 4.导入模型
加载预训练 Inception‑v3 模型，替换最后的全连接层，输出改为 10 类以适配 FashionMNIST；将模型迁移到指定设备；使用 Adam 优化器，学习率设置为 0.0001，用于更新模型参数。</br>
<img width="635" height="134" alt="image" src="https://github.com/user-attachments/assets/7eab5ad7-6ad3-4e90-a44b-75a75f0409d6" /></br>
然后用summary函数输出整个模型的详细数据：</br>
<img width="674" height="631" alt="image" src="https://github.com/user-attachments/assets/149d2b44-0b09-4cc7-8cef-a7fa36cfc7d7" />

### 5.模型测试与评估
共训练10个epoch。`model.train()`开启训练模式，读取批次数据，`optimizer.zero_grad()`清空梯度，模型前向输出logits，用`F.cross_entropy`计算损失，`loss.backward()`反向求导，`optimizer.step()`更新参数；随后`model.eval()`和`torch.no_grad()`关闭梯度，在测试集上计算损失、统计预测正确数量，算出准确率与平均损失，存入列表并打印每轮结果。
<img width="709" height="575" alt="image" src="https://github.com/user-attachments/assets/7d1cd4e6-7ada-4135-b7c1-0b6f72eccc94" /></br>
输出：</br>
<img width="290" height="225" alt="image" src="https://github.com/user-attachments/assets/650cea14-54a9-431d-80cc-94895bae204c" />

### 6.模型评估可视化
#### 1）损失曲线、准确率曲线
使用 `matplotlib.pyplot` 绘图，先设置中文参数避免乱码。训练阶段得到的损失列表 `losses`、准确率列表 `accs` 作为绘图数据；`np.argmin` 找到最小损失下标，`np.argmax` 找到最高准确率下标。`subplots` 生成两个子图，`plot` 绘制曲线，`scatter` 标记最优值点，配置坐标轴标签、标题、网格与图例；`tight_layout` 自动排版，`savefig` 保存图像，`show` 展示图。损失和准确率由前面训练循环在测试集上计算、存入列表。
<img width="760" height="607" alt="image" src="https://github.com/user-attachments/assets/59c3bbc1-98a4-4513-a8b1-2176d5218626" /></br>
输出：</br>
<img width="920" height="314" alt="image" src="https://github.com/user-attachments/assets/ca1fbe87-1144-46a2-8df9-b6eca67283b4" />

#### 2）混淆矩阵
加载完整测试集，初始化混淆矩阵 `cm`。`model.eval()`、`torch.no_grad()` 关闭梯度，遍历样本，用 `argmax` 获取预测类别，累加填充混淆矩阵；计算各类召回率 `cm_ratio`。通过 `imshow` 绘制混淆矩阵热力图，标注各类样本数量，设置类别名称、色条。利用混淆矩阵对角线算出整体准确率与每一类准确率；将对角线置零后用 `torch.topk` 找出最容易混淆的类别对，最后打印结果并保存图像。
<img width="594" height="638" alt="image" src="https://github.com/user-attachments/assets/22d26f83-a2fb-4361-8b3c-cd7e24590291" /></br>
输出：</br>
<img width="673" height="592" alt="image" src="https://github.com/user-attachments/assets/523f8ea3-3d0a-46df-a216-cf25842997ef" />
<img width="469" height="412" alt="image" src="https://github.com/user-attachments/assets/e18f74a5-7884-4c80-8a9e-d08f91d08216" />

## 三、实验结果与分析
测试损失前 6 轮从 0.543 降到 0.335，第 13 轮最低 0.277 后微升至 0.285，而训练损失仍降到 0.215，说明已收敛并轻微过拟合，最优轮次约 13–14。测试准确率同步由 80.0% 升到第 14 轮最高 90.1%，末轮 89.4%，全程平稳。混淆矩阵整体 89.4%，类间差异大：包 98.2%、裤 97.5% 最好，衬衫仅 58.9%、外套 81.1% 最差；错误几乎都出在几类上装之间（衬衫→T恤 15.4%、衬衫→套头衫 12.0%、外套→套头衫 11.9%），它们轮廓、纹理相近而分辨率仅 28×28，是主要瓶颈。

## 四、实验心得与总结
本次实验以预训练 Inception-v3 为基础，对 FashionMNIST 做迁移学习：把 28×28 灰度图放大到 299×299 并复制成三通道，仅将最后一层全连接层替换为 10 类输出，用 Adam、学习率 1e-4 微调 10 轮。每轮记录测试损失与准确率；训练结束后，再绘制测试损失曲线和测试准确率曲线，并用完整测试集绘制混淆矩阵，从数值与可视化两方面评估模型。结果显示，整体准确率约 81%，裤子、运动鞋可达 96%，而外套、衬衫常被误判成同类上装，说明小样本下细粒度特征还没学好。这次实验让我走通了迁移学习的完整流程，也体会到样本量、学习率对收敛的影响：训练集只取 1% 时曲线抖动明显，后续可扩大样本、做数据增强，并尝试分层微调与学习率衰减来提升性能。














