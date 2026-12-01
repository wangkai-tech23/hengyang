from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class NodeStateMemory:
    """
    全局节点状态缓存。

    用于在 target_node 训练/验证/测试模式下维护一份可持续演化的
    global_node_features，从而让模型在时间顺序上逐步吸收历史上下文。
    """

    num_nodes: int
    hidden_dim: int
    device: torch.device
    dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        self.features = torch.zeros(
            self.num_nodes,
            self.hidden_dim,
            dtype=self.dtype,
            device=self.device,
        )

    def reset(self) -> None:
        self.features.zero_()

    def clone_features(self) -> Tensor:
        return self.features.clone()

    def update(self, new_features: Tensor) -> None:
        if new_features.shape != self.features.shape:
            raise ValueError(
                "new_features 与 memory.features 形状不一致，"
                f"expected={tuple(self.features.shape)}, got={tuple(new_features.shape)}"
            )
        """
        训练时只把图状态作为时序上下文缓存，不让这份缓存跨 batch 反向传播。
        因此这里显式 detach，避免显存和计算图无限增长。
        """
        self.features = new_features.detach()
