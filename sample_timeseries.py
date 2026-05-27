"""
时间序列扩散模型采样/推理脚本
"""

import argparse
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import pickle
from tqdm import tqdm

from models_timeseries import DiTTimeSeries
from diffusion import create_diffusion
from data_processor import TimeSeriesDataProcessor


def load_checkpoint(checkpoint_path: str, device: torch.device):
    """加载检查点"""
    print(f"加载检查点: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint


def load_metadata(metadata_path: str):
    """加载元数据"""
    print(f"加载元数据: {metadata_path}")
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    return metadata


@torch.no_grad()
def sample(
    model: DiTTimeSeries,
    diffusion,
    conditions: torch.Tensor,
    num_samples: int = 1,
    device: torch.device = torch.device('cpu')
) -> torch.Tensor:
    """
    采样生成时间序列

    Args:
        model: 训练好的模型
        diffusion: 扩散过程
        conditions: (B, l, p) 条件变量
        num_samples: 生成样本数
        device: 设备

    Returns:
        samples: (B, k, p) 生成的目标变量
    """
    model.eval()
    B, l, p = conditions.shape
    k = model.num_targets

    # 初始化为高斯噪声
    samples = torch.randn(B, k, p, device=device)

    print("采样过程...")
    indices = list(range(diffusion.num_timesteps))[::-1]  # 从999到0

    for i in tqdm(indices, desc="Denoising"):
        t = torch.full((B,), i, dtype=torch.long, device=device)

        # 模型预测
        model_output = model(samples, t, conditions)

        # 采样过程（简化版，使用确定性或随机采样）
        if model.learn_sigma:
            # 分离均值和方差预测
            B_size = model_output.shape[0]
            model_output = model_output[:, :k, :]

        # 单步去噪（使用DDPM采样公式）
        if i > 0:
            noise = torch.randn_like(samples)
            # 简化：直接用模型输出作为下一步
            samples = model_output
        else:
            samples = model_output

    return samples


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="时间序列扩散模型采样")

    parser.add_argument("--checkpoint", type=str, required=True, help="模型检查点路径")
    parser.add_argument("--metadata", type=str, required=True, help="元数据路径")
    parser.add_argument("--condition_csv", type=str, required=True, help="条件变量CSV路径")
    parser.add_argument("--num_samples", type=int, default=10, help="生成样本数")
    parser.add_argument("--sample_steps", type=int, default=250, help="采样步数")
    parser.add_argument("--output_dir", type=str, default="samples", help="输出目录")
    parser.add_argument("--device", type=str, default="cuda:0", help="设备")

    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    # 创建输出目录
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # 加载元数据
    metadata = load_metadata(args.metadata)
    k = metadata['k']
    l = metadata['l']
    seq_len = metadata['seq_len']
    scalers_c = metadata['scaler_c']
    scalers_t = metadata['scaler_t']
    target_cols = metadata['target_cols']
    condition_cols = metadata['condition_cols']

    print(f"目标变量数: {k}, 条件变量数: {l}, 序列长度: {seq_len}")

    # 创建模型
    print("创建模型...")
    model = DiTTimeSeries(
        seq_len=seq_len,
        num_targets=k,
        num_conditions=l,
        hidden_size=384,
        depth=12,
        num_heads=6,
        learn_sigma=True
    ).to(device)

    # 加载检查点
    checkpoint = load_checkpoint(args.checkpoint, device)
    model.load_state_dict(checkpoint['model'])
    model.eval()

    print(f"模型加载完成，参数数: {sum(p.numel() for p in model.parameters()):,}")

    # 加载条件数据
    print(f"加载条件数据: {args.condition_csv}")
    condition_data = pd.read_csv(args.condition_csv)

    # 选择最后seq_len个样本作为条件
    condition_values = condition_data[condition_cols].iloc[-seq_len:].values  # (p, l)
    condition_values = condition_values.T  # (l, p)

    # 归一化条件变量
    condition_norm = condition_values.copy()
    for i, col_name in enumerate(condition_cols):
        if col_name in scalers_c:
            scaler = scalers_c[col_name]
            col_data = condition_values[i:i+1, :].T  # (p, 1)
            col_norm = scaler.transform(col_data)
            condition_norm[i:i+1, :] = col_norm.T

    # 转换为张量
    # (l, p) -> (1, l, p)
    conditions = torch.tensor(condition_norm[np.newaxis, ...], dtype=torch.float32).to(device)

    print(f"条件数据形状: {conditions.shape}")

    # 创建扩散过程
    diffusion = create_diffusion(
        timestep_respacing=f"{args.sample_steps}",
        noise_schedule="linear",
        learn_sigma=True,
        diffusion_steps=1000
    )

    # 采样
    print(f"生成 {args.num_samples} 个样本...")
    all_samples = []

    for sample_idx in range(args.num_samples):
        print(f"\n生成样本 {sample_idx+1}/{args.num_samples}")

        samples = sample(
            model=model,
            diffusion=diffusion,
            conditions=conditions,
            num_samples=1,
            device=device
        )  # (1, k, p)

        # 反归一化
        samples_np = samples.cpu().numpy()[0]  # (k, p)
        samples_denorm = samples_np.T.copy()  # (p, k)

        for i, col_name in enumerate(target_cols):
            if col_name in scalers_t:
                scaler = scalers_t[col_name]
                col_data = samples_denorm[:, i:i+1]
                col_denorm = scaler.inverse_transform(col_data)
                samples_denorm[:, i:i+1] = col_denorm

        all_samples.append(samples_denorm)

    # 保存结果
    print(f"\n保存结果到 {args.output_dir}")

    # 平均样本
    mean_samples = np.mean(all_samples, axis=0)
    std_samples = np.std(all_samples, axis=0)

    # 转换为DataFrame
    mean_df = pd.DataFrame(mean_samples, columns=target_cols)
    std_df = pd.DataFrame(std_samples, columns=target_cols)

    # 保存CSV
    mean_df.to_csv(Path(args.output_dir) / "mean_samples.csv", index=False)
    std_df.to_csv(Path(args.output_dir) / "std_samples.csv", index=False)

    # 保存所有样本
    for sample_idx, sample in enumerate(all_samples):
        sample_df = pd.DataFrame(sample, columns=target_cols)
        sample_df.to_csv(Path(args.output_dir) / f"sample_{sample_idx:03d}.csv", index=False)

    print(f"采样完成! 结果保存到 {args.output_dir}")
    print(f"生成的均值: {mean_samples.mean(axis=0)}")
    print(f"生成的标准差: {std_samples.mean(axis=0)}")


if __name__ == "__main__":
    main()
