"""
时间序列扩散模型训练脚本
"""

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import pickle
import numpy as np
from datetime import datetime
from tqdm import tqdm

from data_processor import TimeSeriesDataProcessor, save_processor_metadata
from models_timeseries import DiTTimeSeries, DiTTimeSeriesConfig
from diffusion import create_diffusion, LossType


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="时间序列扩散模型训练")

    # 数据参数
    parser.add_argument("--target_csv", type=str, required=True, help="目标变量CSV路径")
    parser.add_argument("--condition_csv", type=str, required=True, help="条件变量CSV路径")
    parser.add_argument("--timestamp_col", type=str, default="datetime", help="时间戳列名")
    parser.add_argument("--seq_len", type=int, default=48, help="序列长度")
    parser.add_argument("--train_split", type=float, default=0.8, help="训练集比例")
    parser.add_argument("--batch_size", type=int, default=32, help="批大小")
    parser.add_argument("--num_workers", type=int, default=4, help="数据加载线程数")

    # 模型参数
    parser.add_argument("--model_type", type=str, default="DiT-S", help="模型类型")
    parser.add_argument("--hidden_size", type=int, default=384, help="隐藏维度")
    parser.add_argument("--depth", type=int, default=12, help="Transformer深度")
    parser.add_argument("--num_heads", type=int, default=6, help="多头数")
    parser.add_argument("--learn_sigma", type=bool, default=True, help="是否学习方差")

    # 训练参数
    parser.add_argument("--epochs", type=int, default=500, help="训练轮数")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="学习率")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="权重衰减")
    parser.add_argument("--warmup_steps", type=int, default=5000, help="预热步数")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="梯度累积步数")

    # 扩散参数
    parser.add_argument("--noise_schedule", type=str, default="linear", help="噪声调度")
    parser.add_argument("--num_timesteps", type=int, default=1000, help="总时间步数")
    parser.add_argument("--loss_type", type=str, default="MSE", help="损失类型")

    # 输出参数
    parser.add_argument("--results_dir", type=str, default="results_timeseries", help="结果目录")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="检查点目录")
    parser.add_argument("--log_every", type=int, default=100, help="日志间隔")
    parser.add_argument("--save_every", type=int, default=5000, help="保存间隔")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--device", type=str, default="cuda:0", help="设备")

    return parser.parse_args()


class Trainer:
    """训练器"""

    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.global_step = 0

        # 创建目录
        Path(args.results_dir).mkdir(parents=True, exist_ok=True)
        Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)

        # 设置随机种子
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        # 初始化日志
        self.log_file = Path(args.results_dir) / "training.log"
        self.log_file.touch()

    def log(self, msg: str):
        """记录日志"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{timestamp}] {msg}"
        print(log_msg)
        with open(self.log_file, 'a') as f:
            f.write(log_msg + '\n')

    def load_data(self):
        """加载数据"""
        self.log(f"加载数据...")
        processor = TimeSeriesDataProcessor(
            target_csv_path=self.args.target_csv,
            condition_csv_path=self.args.condition_csv,
            seq_len=self.args.seq_len,
            timestamp_col=self.args.timestamp_col,
            normalization='minmax'
        )

        train_loader, val_loader, metadata = processor.get_dataloaders(
            batch_size=self.args.batch_size,
            train_val_split=self.args.train_split,
            num_workers=self.args.num_workers
        )

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.metadata = metadata

        self.log(f"数据加载完成: k={metadata['k']}, l={metadata['l']}, seq_len={metadata['seq_len']}")

        # 保存元数据
        metadata_path = Path(self.args.checkpoint_dir) / "metadata.pkl"
        save_processor_metadata(metadata, str(metadata_path))

        return train_loader, val_loader, metadata

    def create_model(self, k: int, l: int):
        """创建模型"""
        self.log(f"创建模型: {self.args.model_type}")

        config = DiTTimeSeriesConfig(
            seq_len=self.args.seq_len,
            num_targets=k,
            num_conditions=l,
            model_type=self.args.model_type
        )

        model = DiTTimeSeries(
            seq_len=config.seq_len,
            num_targets=config.num_targets,
            num_conditions=config.num_conditions,
            hidden_size=config.hidden_size,
            depth=config.depth,
            num_heads=config.num_heads,
            learn_sigma=self.args.learn_sigma
        ).to(self.device)

        self.log(f"模型配置: hidden_size={config.hidden_size}, depth={config.depth}, num_heads={config.num_heads}")
        self.log(f"模型参数数: {sum(p.numel() for p in model.parameters()):,}")

        return model, config

    def create_diffusion(self):
        """创建扩散过程"""
        self.log(f"创建扩散过程: timesteps={self.args.num_timesteps}, schedule={self.args.noise_schedule}")

        diffusion = create_diffusion(
            timestep_respacing="",
            noise_schedule=self.args.noise_schedule,
            learn_sigma=self.args.learn_sigma,
            loss_type=LossType.MSE,
            diffusion_steps=self.args.num_timesteps
        )

        return diffusion

    def train_one_epoch(self, epoch: int, model: nn.Module, diffusion, optimizer: optim.Optimizer):
        """训练一个epoch"""
        model.train()
        total_loss = 0
        num_steps = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.args.epochs}")

        for targets, conditions in pbar:
            targets = targets.to(self.device)
            conditions = conditions.to(self.device)

            # 随机采样时间步
            t = torch.randint(
                0, diffusion.num_timesteps,
                (targets.shape[0],),
                device=self.device
            )

            # 前向加噪
            noise = torch.randn_like(targets)
            x_t = diffusion.q_sample(targets, t, noise=noise)

            # 模型前向传播
            model_output = model(x_t, t, conditions)

            # 计算损失
            # 目标是预测噪声
            loss_dict = diffusion.training_losses(
                model,
                targets,
                t,
                model_kwargs={'condition': conditions}
            )
            loss = loss_dict["loss"].mean()

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            num_steps += 1
            self.global_step += 1

            # 更新进度条
            avg_loss = total_loss / num_steps
            pbar.set_postfix({'loss': f'{avg_loss:.6f}'})

            # 定期日志
            if self.global_step % self.args.log_every == 0:
                self.log(f"Step {self.global_step}: loss={avg_loss:.6f}")

            # 定期保存检查点
            if self.global_step % self.args.save_every == 0:
                self.save_checkpoint(model, optimizer, epoch)

        avg_epoch_loss = total_loss / num_steps
        self.log(f"Epoch {epoch+1} 平均损失: {avg_epoch_loss:.6f}")

        return avg_epoch_loss

    @torch.no_grad()
    def validate(self, model: nn.Module, diffusion):
        """验证"""
        model.eval()
        total_loss = 0
        num_steps = 0

        for targets, conditions in tqdm(self.val_loader, desc="Validation"):
            targets = targets.to(self.device)
            conditions = conditions.to(self.device)

            t = torch.randint(
                0, diffusion.num_timesteps,
                (targets.shape[0],),
                device=self.device
            )

            noise = torch.randn_like(targets)
            x_t = diffusion.q_sample(targets, t, noise=noise)

            model_output = model(x_t, t, conditions)

            loss_dict = diffusion.training_losses(
                model,
                targets,
                t,
                model_kwargs={'condition': conditions}
            )
            loss = loss_dict["loss"].mean()

            total_loss += loss.item()
            num_steps += 1

        avg_val_loss = total_loss / num_steps
        self.log(f"验证损失: {avg_val_loss:.6f}")

        return avg_val_loss

    def save_checkpoint(self, model: nn.Module, optimizer: optim.Optimizer, epoch: int):
        """保存检查点"""
        checkpoint_path = Path(self.args.checkpoint_dir) / f"checkpoint_step_{self.global_step:07d}.pt"

        checkpoint = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'global_step': self.global_step,
            'args': self.args,
        }

        torch.save(checkpoint, checkpoint_path)
        self.log(f"检查点已保存: {checkpoint_path}")

    def train(self):
        """主训练函数"""
        self.log("=" * 80)
        self.log("开始训练时间序列扩散模型")
        self.log(f"设备: {self.device}")
        self.log(f"参数: {vars(self.args)}")
        self.log("=" * 80)

        # 加载数据
        train_loader, val_loader, metadata = self.load_data()

        # 创建模型
        k = metadata['k']
        l = metadata['l']
        model, config = self.create_model(k, l)

        # 创建扩散过程
        diffusion = self.create_diffusion()

        # 创建优化器
        optimizer = optim.AdamW(
            model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay
        )

        # 训练循环
        best_val_loss = float('inf')

        for epoch in range(self.args.epochs):
            self.log(f"\n开始第 {epoch+1} 轮训练...")

            # 训练
            train_loss = self.train_one_epoch(epoch, model, diffusion, optimizer)

            # 验证
            val_loss = self.validate(model, diffusion)

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_checkpoint_path = Path(self.args.checkpoint_dir) / "model_best.pt"
                torch.save({
                    'model': model.state_dict(),
                    'epoch': epoch,
                    'global_step': self.global_step,
                    'best_val_loss': best_val_loss,
                }, best_checkpoint_path)
                self.log(f"最佳模型已保存: {best_checkpoint_path}")

            self.log(f"Epoch {epoch+1} 完成: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}\n")

        self.log("=" * 80)
        self.log("训练完成!")
        self.log("=" * 80)


def main():
    args = parse_args()
    trainer = Trainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
