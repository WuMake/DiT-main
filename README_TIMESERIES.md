# 时间序列条件扩散模型 (DiT for Time Series)

## 项目概述

这是对原始DiT (Diffusion Transformer) 模型的改进，用于处理**多变量时间序列的条件生成**。相比原始的图像生成模型，本框架针对时间序列数据进行了以下优化：

- **数据结构**：处理形如 `(k维目标, p个时间步)` + `(l维条件, p个时间步)` 的时间序列
- **模型架构**：采用Cross-Attention机制融合条件信息，实现灵活的条件控制
- **条件处理**：条件变量不参与扩散过程，仅作为已知上下文辅助生成
- **参数化配置**：通过PS1脚本轻松配置所有超参数

### 应用场景

- 电力系统时间序列预测（光伏、风电、负荷、电价等）
- 金融时间序列生成
- 天气预报数据生成
- 传感器数据合成
- 任何多变量时间序列的条件生成任务

---

## 文件结构

```
DiT-main/
├── data_processor.py          # 数据处理模块
├── models_timeseries.py       # 模型架构（DiT + Cross-Attention）
├── train_timeseries.py        # 训练脚本
├── sample_timeseries.py       # 采样/推理脚本
├── run_training.ps1           # PowerShell配置脚本
├── diffusion/                 # 扩散过程模块
├── models.py                  # 原始DiT模型定义
└── README_TIMESERIES.md       # 本文档
```

---

## 安装和环境配置

### 1. 克隆或复制项目

```bash
cd path/to/DiT-main
```

### 2. 安装依赖

```bash
# 使用conda创建环境（推荐）
conda create -n dit-timeseries python=3.10
conda activate dit-timeseries
conda install pytorch::pytorch torchvision torchaudio -c pytorch
conda install pandas scikit-learn tqdm

# 或使用pip
pip install torch torchvision torchaudio
pip install pandas scikit-learn tqdm
```

### 3. 验证安装

```bash
python -c "import torch; print(f'PyTorch版本: {torch.__version__}'); print(f'GPU可用: {torch.cuda.is_available()}')"
```

---

## 数据准备

### 数据格式要求

模型需要**两个独立的CSV文件**：

#### 1. 目标变量CSV (`targets.csv`)

包含需要生成的目标变量。例如电力系统：

```csv
datetime,solar_power,wind_power,load,price
2024-01-01 00:00,10.5,20.3,500.2,45.6
2024-01-01 01:00,11.2,21.1,510.5,46.2
...
```

- **第一列**必须是时间戳，默认列名为 `datetime`
- **其他列**为目标变量，列数即为 `k`（目标变量维度）
- 变量名将被自动保存用于结果输出

#### 2. 条件变量CSV (`conditions.csv`)

包含条件特征。例如气象数据：

```csv
datetime,temperature,wind_speed,cloudiness
2024-01-01 00:00,15.2,3.5,0.3
2024-01-01 01:00,15.1,3.6,0.35
...
```

- **时间戳列**必须与目标CSV对齐
- **其他列**为条件变量，列数即为 `l`（条件维度）
- 脚本会自动进行时间戳交集对齐

### 数据要求

- **时间对齐**：两个CSV的时间戳必须相同（脚本自动处理交集）
- **无缺失值**：数据应该完整（可使用 `fillna()` 预处理）
- **数据量**：至少 `seq_len × 2` 行数据才能进行训练（通常需要更多）

### 数据示例

已提供示例数据生成脚本（可选）：

```python
# 生成示例数据
import pandas as pd
import numpy as np

# 创建时间戳
dates = pd.date_range('2024-01-01', periods=1000, freq='H')

# 生成目标变量（合成）
targets_data = pd.DataFrame({
    'datetime': dates,
    'solar_power': np.random.uniform(0, 100, 1000),
    'wind_power': np.random.uniform(0, 50, 1000),
    'load': np.random.uniform(400, 600, 1000),
    'price': np.random.uniform(30, 100, 1000)
})

# 生成条件变量（合成）
conditions_data = pd.DataFrame({
    'datetime': dates,
    'temperature': np.random.uniform(10, 30, 1000),
    'wind_speed': np.random.uniform(0, 10, 1000),
    'cloudiness': np.random.uniform(0, 1, 1000)
})

targets_data.to_csv('data/targets.csv', index=False)
conditions_data.to_csv('data/conditions.csv', index=False)
print("示例数据已生成")
```

---

## 使用指南

### 方式一：使用PowerShell脚本（推荐）

最简单的方式，所有参数集中在一个脚本中：

#### 1. 编辑 `run_training.ps1`

打开PowerShell脚本，修改关键参数：

```powershell
$target_csv = "data/targets.csv"          # 修改为你的数据路径
$condition_csv = "data/conditions.csv"    # 修改为你的数据路径
$seq_len = 48                             # 序列长度
$batch_size = 32                          # 批大小
$model_type = "DiT-S"                     # 模型类型
$epochs = 500                             # 训练轮数
$device = "cuda:0"                        # GPU设备
```

#### 2. 运行脚本

```powershell
# 在PowerShell中运行
.\run_training.ps1
```

### 方式二：直接命令行调用

如果偏好命令行，可以直接调用Python脚本：

```bash
python train_timeseries.py \
  --target_csv "data/targets.csv" \
  --condition_csv "data/conditions.csv" \
  --seq_len 48 \
  --batch_size 32 \
  --model_type "DiT-S" \
  --epochs 500 \
  --device "cuda:0"
```

---

## 参数说明

### 数据参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `target_csv` | str | 必需 | 目标变量CSV路径 |
| `condition_csv` | str | 必需 | 条件变量CSV路径 |
| `timestamp_col` | str | "datetime" | 时间戳列名 |
| `seq_len` | int | 48 | 序列长度（时间步数） |
| `train_split` | float | 0.8 | 训练集比例 |
| `batch_size` | int | 32 | 批大小 |
| `num_workers` | int | 4 | 数据加载线程数 |

### 模型参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `model_type` | str | "DiT-S" | 模型大小 (DiT-S/B/L/XL) |
| `hidden_size` | int | 384 | 隐藏维度 |
| `depth` | int | 12 | Transformer层数 |
| `num_heads` | int | 6 | 多头注意力头数 |
| `learn_sigma` | bool | True | 是否学习方差 |

### 训练参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `epochs` | int | 500 | 训练轮数 |
| `learning_rate` | float | 1e-4 | 学习率 |
| `weight_decay` | float | 0.0 | L2正则化系数 |
| `warmup_steps` | int | 5000 | 学习率预热步数 |

### 硬件参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `device` | str | "cuda:0" | GPU设备（"cuda:0"或"cpu"） |
| `seed` | int | 42 | 随机种子 |

---

## 训练过程

### 1. 数据加载和预处理

```
原始CSV → 时间戳对齐 → 归一化 → 滑动窗口序列化
```

- 自动推断k（目标维度）和l（条件维度）
- 每个变量独立使用MinMax归一化到[0, 1]
- 滑动窗口生成形如(k, p)和(l, p)的序列对

### 2. 模型架构

```
加噪目标 (B, k, p)
    ↓
[Embedding层] → (B, D, p)
    ↓
[自注意块] × depth
    + [交叉注意块] × depth  ← 条件融合
    + [MLP层] × depth
    ↓
[输出层] → (B, k, p)
```

### 3. 训练循环

每个epoch中：
1. **前向加噪**：在目标上随机添加高斯噪声
2. **模型预测**：预测所添加的噪声
3. **损失计算**：MSE损失
4. **反向传播**：更新模型参数
5. **验证**：在验证集上评估

### 4. 日志和检查点

- **日志**：保存在 `results_timeseries/training.log`
- **检查点**：保存在 `checkpoints/` 目录
  - `checkpoint_step_XXXXX.pt`：定期保存
  - `model_best.pt`：最佳验证损失的模型

---

## 推理和采样

训练完成后，使用 `sample_timeseries.py` 生成新的时间序列：

### 1. 基本用法

```bash
python sample_timeseries.py \
  --checkpoint checkpoints/model_best.pt \
  --metadata checkpoints/metadata.pkl \
  --condition_csv data/conditions.csv \
  --num_samples 10 \
  --output_dir samples
```

### 2. 输出

结果保存在 `samples/` 目录：
- `mean_samples.csv`：所有样本的平均值
- `std_samples.csv`：所有样本的标准差
- `sample_000.csv`, `sample_001.csv`, ...：单个样本

### 3. 采样参数

| 参数 | 说明 |
|------|------|
| `num_samples` | 生成的样本数量 |
| `sample_steps` | 去噪步数（更多=更高质量但更慢） |

---

## 常见问题和故障排除

### Q1：数据准备时出现"时间戳不对齐"错误

**原因**：两个CSV文件的时间戳列不完全相同

**解决**：
- 检查CSV中是否有缺失或重复的时间戳
- 使用 `--timestamp_col` 参数指定正确的列名
- 确保时间格式相同

### Q2：训练时显存不足

**解决方案**：
1. 减小 `batch_size`（如32→16）
2. 减小 `seq_len`（如48→24）
3. 使用更小的模型（`DiT-S`）
4. 启用梯度累积

```powershell
$batch_size = 16
$seq_len = 24
$model_type = "DiT-S"
$gradient_accumulation_steps = 2
```

### Q3：损失不下降

**可能原因**：
- 学习率过大或过小，尝试 `1e-3` 到 `1e-5`
- 数据规模太小（需要至少数百个时间序列）
- 检查数据是否正确归一化

### Q4：生成的样本不现实

**改进方向**：
- 增加训练轮数（如500→1000）
- 使用更大的模型（`DiT-B` 或 `DiT-L`）
- 验证条件变量是否正确提供
- 增加训练数据量

---

## 高级用法

### 自定义数据处理

可以修改 `data_processor.py` 中的 `normalize()` 方法改用其他归一化方式：

```python
# 改为StandardScaler
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
```

### 使用自定义模型配置

在 `run_training.ps1` 中设置自定义参数：

```powershell
# 使用全新的配置
$model_type = "DiT-Custom"  # 自动使用hidden_size等参数
$hidden_size = 512
$depth = 24
$num_heads = 8
```

### 多GPU分布式训练（未实现）

当前版本支持单GPU。多GPU支持需要使用PyTorch DDP（可参考原始train.py）。

---

## 引用和致谢

本项目基于以下工作：

- **DiT**: Diffusion Transformers by Meta AI
  - 论文：[Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)
  - 原始仓库：https://github.com/facebookresearch/DiT

---

## 许可证

遵循原始DiT项目的许可证。

---

## 更新日志

### v1.0 (2024-05)
- 初始版本
- 实现数据处理、模型架构、训练和采样脚本
- 支持Cross-Attention条件融合
- PS1配置脚本

---

## 支持和反馈

如有问题或建议，请通过以下方式联系：
- GitHub Issues（如果有）
- 直接代码注释中提出改进意见
