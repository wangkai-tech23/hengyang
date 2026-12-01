from __future__ import annotations

from typing import Iterable, Sequence

import torch


def ensure_rank(tensor: torch.Tensor, expected_rank: int, name: str) -> None:
    if tensor.dim() != expected_rank:
        raise ValueError(
            f"{name} 的维度错误，期望 rank={expected_rank}，实际 rank={tensor.dim()}，"
            f"shape={tuple(tensor.shape)}"
        )


def ensure_last_dim(tensor: torch.Tensor, expected_last_dim: int, name: str) -> None:
    if tensor.size(-1) != expected_last_dim:
        raise ValueError(
            f"{name} 的最后一维错误，期望 {expected_last_dim}，实际 {tensor.size(-1)}，"
            f"shape={tuple(tensor.shape)}"
        )


def ensure_same_shape(tensors: Sequence[torch.Tensor], names: Iterable[str]) -> None:
    names = list(names)
    base_shape = tuple(tensors[0].shape)
    for tensor, name in zip(tensors[1:], names[1:]):
        if tuple(tensor.shape) != base_shape:
            raise ValueError(
                f"张量形状不一致。基准 shape={base_shape}，"
                f"{name} shape={tuple(tensor.shape)}"
            )
