# ============================================
# 时间序列扩散模型训练配置脚本
# ============================================
# 这个脚本配置所有超参数并启动训练
# 修改下面的参数进行自定义

# ============================================
# 1. 数据配置
# ============================================

# CSV文件路径 - 修改为你的数据路径
$target_csv = "data/targets.csv"          # 目标变量CSV文件
$condition_csv = "data/conditions.csv"    # 条件变量CSV文件
$timestamp_col = "datetime"               # 时间戳列名

# ============================================
# 2. 数据处理参数
# ============================================

$seq_len = 48                # 序列长度（时间步数）
$train_split = 0.8          # 训练集比例（0.8表示80%训练，20%验证）
$batch_size = 32            # 批大小（每次处理的样本数）
$num_workers = 4            # 数据加载线程数

# ============================================
# 3. 模型配置
# ============================================

# 模型类型选项: DiT-S, DiT-B, DiT-L, DiT-XL
# 越大的模型参数越多，性能可能越好但训练更慢
$model_type = "DiT-S"       # DiT-S: 最小，最快
                             # DiT-B: 中等
                             # DiT-L: 较大
                             # DiT-XL: 最大，最强

$hidden_size = 384          # 隐藏维度（如果model_type指定则被覆盖）
$depth = 12                 # Transformer层数
$num_heads = 6              # 多头注意力头数
$learn_sigma = $true        # 是否学习方差参数

# ============================================
# 4. 训练参数
# ============================================

$epochs = 500               # 训练轮数
$learning_rate = 1e-4       # 学习率
$weight_decay = 0.0         # 权重衰减（L2正则化）
$warmup_steps = 5000        # 学习率预热步数
$gradient_accumulation_steps = 1  # 梯度累积步数（用于模拟更大的批大小）

# ============================================
# 5. 扩散过程配置
# ============================================

$noise_schedule = "linear"  # 噪声调度方式
$num_timesteps = 1000       # 总时间步数
$loss_type = "MSE"          # 损失函数类型

# ============================================
# 6. 采样/推理配置
# ============================================

$num_samples = 10           # 生成的样本数
$sample_steps = 250         # 采样步数（越多越高质量但越慢）
$cfg_scale = 1.0            # Classifier-Free Guidance scale

# ============================================
# 7. 输出和日志
# ============================================

$results_dir = "results_timeseries"    # 结果保存目录
$checkpoint_dir = "checkpoints"        # 检查点保存目录
$log_every = 100                       # 每N步输出一次日志
$save_every = 5000                     # 每N步保存一次检查点
$seed = 42                             # 随机种子

# ============================================
# 8. 硬件配置
# ============================================

$device = "cuda:0"          # GPU设备（"cuda:0" 或 "cuda:1" 等）
                             # 如果没有GPU使用 "cpu"（但会很慢）

# ============================================
# 启动训练脚本
# ============================================

Write-Host "==========================================" -ForegroundColor Green
Write-Host "时间序列扩散模型训练" -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Green
Write-Host "配置参数: " -ForegroundColor Yellow
Write-Host "  目标CSV: $target_csv"
Write-Host "  条件CSV: $condition_csv"
Write-Host "  序列长度: $seq_len"
Write-Host "  模型类型: $model_type"
Write-Host "  批大小: $batch_size"
Write-Host "  学习率: $learning_rate"
Write-Host "  设备: $device"
Write-Host "==========================================" -ForegroundColor Green

# 检查数据文件是否存在
if (-not (Test-Path $target_csv)) {
    Write-Host "错误: 未找到目标CSV文件 $target_csv" -ForegroundColor Red
    Exit 1
}

if (-not (Test-Path $condition_csv)) {
    Write-Host "错误: 未找到条件CSV文件 $condition_csv" -ForegroundColor Red
    Exit 1
}

# 执行训练
python train_timeseries.py `
  --target_csv $target_csv `
  --condition_csv $condition_csv `
  --timestamp_col $timestamp_col `
  --seq_len $seq_len `
  --train_split $train_split `
  --batch_size $batch_size `
  --num_workers $num_workers `
  --model_type $model_type `
  --hidden_size $hidden_size `
  --depth $depth `
  --num_heads $num_heads `
  --learn_sigma $learn_sigma `
  --epochs $epochs `
  --learning_rate $learning_rate `
  --weight_decay $weight_decay `
  --warmup_steps $warmup_steps `
  --gradient_accumulation_steps $gradient_accumulation_steps `
  --noise_schedule $noise_schedule `
  --num_timesteps $num_timesteps `
  --loss_type $loss_type `
  --results_dir $results_dir `
  --checkpoint_dir $checkpoint_dir `
  --log_every $log_every `
  --save_every $save_every `
  --seed $seed `
  --device $device

Write-Host "==========================================" -ForegroundColor Green
Write-Host "训练脚本执行完成" -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Green

# 可选: 执行采样
Write-Host ""
Write-Host "如果需要生成样本，请运行以下命令:" -ForegroundColor Yellow
Write-Host "python sample_timeseries.py ``" -ForegroundColor Cyan
Write-Host "  --checkpoint checkpoints/model_best.pt ``" -ForegroundColor Cyan
Write-Host "  --metadata checkpoints/metadata.pkl ``" -ForegroundColor Cyan
Write-Host "  --condition_csv $condition_csv ``" -ForegroundColor Cyan
Write-Host "  --num_samples $num_samples ``" -ForegroundColor Cyan
Write-Host "  --sample_steps $sample_steps" -ForegroundColor Cyan
