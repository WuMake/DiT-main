"""
时间序列数据处理模块
支持多个CSV的加载、时间戳对齐、归一化和序列化
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from pathlib import Path
import pickle
from typing import Tuple, Dict, List, Optional


class TimeSeriesDataset(Dataset):
    """时间序列数据集"""

    def __init__(self, sequences: List[Tuple[np.ndarray, np.ndarray]]):
        """
        Args:
            sequences: [(targets, conditions), ...] 列表
                targets: (k, p) numpy数组
                conditions: (l, p) numpy数组
        """
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        targets, conditions = self.sequences[idx]
        return (
            torch.tensor(targets, dtype=torch.float32),  # (k, p)
            torch.tensor(conditions, dtype=torch.float32)  # (l, p)
        )


class TimeSeriesDataProcessor:
    """时间序列数据处理器"""

    def __init__(
        self,
        target_csv_path: str,
        condition_csv_path: str,
        seq_len: int = 48,
        timestamp_col: str = 'datetime',
        normalization: str = 'minmax'
    ):
        """
        初始化数据处理器

        Args:
            target_csv_path: 目标变量CSV路径
            condition_csv_path: 条件变量CSV路径
            seq_len: 序列长度（时间步数）
            timestamp_col: 时间戳列名
            normalization: 归一化方式 ('minmax' 或 'standard')
        """
        self.target_csv_path = target_csv_path
        self.condition_csv_path = condition_csv_path
        self.seq_len = seq_len
        self.timestamp_col = timestamp_col
        self.normalization = normalization

        self.k = None  # 目标变量数
        self.l = None  # 条件变量数

        self.scalers_t = {}  # 目标变量缩放器
        self.scalers_c = {}  # 条件变量缩放器

        self.targets = None
        self.conditions = None

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, int, int]:
        """
        加载两个CSV并通过时间戳对齐

        Returns:
            targets: 目标数据框 (T, k)
            conditions: 条件数据框 (T, l)
            k: 目标变量数
            l: 条件变量数
        """
        print(f"[INFO] 加载目标CSV: {self.target_csv_path}")
        targets = pd.read_csv(self.target_csv_path, index_col=self.timestamp_col)

        print(f"[INFO] 加载条件CSV: {self.condition_csv_path}")
        conditions = pd.read_csv(self.condition_csv_path, index_col=self.timestamp_col)

        # 时间戳对齐（交集）
        common_index = targets.index.intersection(conditions.index)
        print(f"[INFO] 原始目标行数: {len(targets)}, 原始条件行数: {len(conditions)}")

        targets = targets.loc[common_index].sort_index()
        conditions = conditions.loc[common_index].sort_index()
        print(f"[INFO] 对齐后行数: {len(targets)}")

        # 自动推断k和l
        k = targets.shape[1]
        l = conditions.shape[1]

        print(f"[INFO] 目标变量数(k): {k}, 条件变量数(l): {l}")
        print(f"[INFO] 目标变量: {list(targets.columns)}")
        print(f"[INFO] 条件变量: {list(conditions.columns)}")

        self.targets = targets
        self.conditions = conditions
        self.k = k
        self.l = l

        return targets, conditions, k, l

    def normalize(self, data: pd.DataFrame, per_variable: bool = True) -> Tuple[pd.DataFrame, Dict]:
        """
        每个变量独立归一化

        Args:
            data: 数据框
            per_variable: 是否按变量独立归一化

        Returns:
            normalized: 归一化后的数据框
            scalers: 缩放器字典 {列名: scaler对象}
        """
        scalers = {}
        normalized = data.copy()

        if self.normalization == 'minmax':
            ScalerClass = MinMaxScaler
        elif self.normalization == 'standard':
            ScalerClass = StandardScaler
        else:
            raise ValueError(f"Unknown normalization: {self.normalization}")

        for col in data.columns:
            scaler = ScalerClass()
            # shape (T,) -> (T, 1) for scaler
            values = data[[col]].values
            normalized_values = scaler.fit_transform(values)
            normalized[col] = normalized_values.squeeze()
            scalers[col] = scaler

        return normalized, scalers

    def create_sequences(
        self,
        targets: pd.DataFrame,
        conditions: pd.DataFrame,
        seq_len: Optional[int] = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        滑动窗口生成序列对

        Args:
            targets: 目标数据框 (T, k)
            conditions: 条件数据框 (T, l)
            seq_len: 序列长度

        Returns:
            sequences: [(targets_seq, conds_seq), ...]
                targets_seq: (k, p) - 转置后的目标序列
                conds_seq: (l, p) - 转置后的条件序列
        """
        if seq_len is None:
            seq_len = self.seq_len

        sequences = []
        total_windows = len(targets) - seq_len + 1

        print(f"[INFO] 创建序列窗口，总数: {total_windows}")

        for i in range(total_windows):
            t_seq = targets.iloc[i:i+seq_len].values  # (p, k)
            c_seq = conditions.iloc[i:i+seq_len].values  # (p, l)

            # 转置为 (k, p) 和 (l, p)
            sequences.append((t_seq.T, c_seq.T))

        return sequences

    def get_dataloaders(
        self,
        batch_size: int = 32,
        train_val_split: float = 0.8,
        num_workers: int = 4,
        shuffle_train: bool = True
    ) -> Tuple[DataLoader, DataLoader, Dict]:
        """
        返回训练/验证数据加载器和元数据

        Args:
            batch_size: 批大小
            train_val_split: 训练集比例
            num_workers: 数据加载线程数
            shuffle_train: 是否打乱训练集

        Returns:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            metadata: {k, l, scaler_t, scaler_c, ...}
        """
        # 加载数据
        targets, conditions, k, l = self.load_data()

        # 归一化
        print("[INFO] 对目标变量进行归一化...")
        targets_norm, scalers_t = self.normalize(targets)
        self.scalers_t = scalers_t

        print("[INFO] 对条件变量进行归一化...")
        conditions_norm, scalers_c = self.normalize(conditions)
        self.scalers_c = scalers_c

        # 创建序列
        print("[INFO] 创建序列...")
        sequences = self.create_sequences(targets_norm, conditions_norm, self.seq_len)

        # 分割数据集
        split_idx = int(len(sequences) * train_val_split)
        train_seqs = sequences[:split_idx]
        val_seqs = sequences[split_idx:]

        print(f"[INFO] 训练序列数: {len(train_seqs)}, 验证序列数: {len(val_seqs)}")

        # 创建数据加载器
        train_loader = DataLoader(
            TimeSeriesDataset(train_seqs),
            batch_size=batch_size,
            shuffle=shuffle_train,
            num_workers=num_workers,
            pin_memory=True
        )

        val_loader = DataLoader(
            TimeSeriesDataset(val_seqs),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

        metadata = {
            'k': k,
            'l': l,
            'seq_len': self.seq_len,
            'scaler_t': scalers_t,
            'scaler_c': scalers_c,
            'target_cols': list(targets.columns),
            'condition_cols': list(conditions.columns),
            'normalization': self.normalization
        }

        return train_loader, val_loader, metadata

    def inverse_normalize(
        self,
        data: np.ndarray,
        scalers: Dict,
        col_names: List[str]
    ) -> np.ndarray:
        """
        反归一化数据

        Args:
            data: (k, p) 或 (p, k) 数组
            scalers: 缩放器字典
            col_names: 列名列表

        Returns:
            反归一化后的数据
        """
        # 假设输入是 (p, k) 的形状
        data_denorm = data.copy()

        for i, col_name in enumerate(col_names):
            if col_name in scalers:
                scaler = scalers[col_name]
                # 提取该列 (p,) -> (p, 1)
                col_data = data_denorm[:, i:i+1]
                # 反归一化
                col_denorm = scaler.inverse_transform(col_data)
                data_denorm[:, i:i+1] = col_denorm

        return data_denorm


def load_processor_metadata(checkpoint_path: str) -> Dict:
    """从检查点加载处理器元数据（缩放器等）"""
    with open(checkpoint_path, 'rb') as f:
        metadata = pickle.load(f)
    return metadata


def save_processor_metadata(metadata: Dict, save_path: str):
    """保存处理器元数据到文件"""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(metadata, f)
