from __future__ import annotations

from dataclasses import dataclass
from typing import List

import pandas as pd
import torch

from vehicular_ids.data.schemas import CANMessage, GraphBatchData


@dataclass
class SlidingGraphConfig:
    window_size: int = 32
    connect_temporal: bool = True
    connect_same_id: bool = True


class DynamicGraphBuilder:
    """
    将时序 CAN 报文窗口转换为动态图输入。

    构图策略：
    1. 时间邻接边：相邻时刻的报文互连
    2. 同 ID 边：窗口内 CAN ID 相同的报文互连
    """

    def __init__(self, config: SlidingGraphConfig) -> None:
        self.config = config

    def build_from_messages(self, messages: List[CANMessage]) -> GraphBatchData:
        if len(messages) == 0:
            raise ValueError("messages 不能为空。")

        window_messages = messages[-self.config.window_size :]
        payload = torch.stack([msg.payload.float() for msg in window_messages], dim=0)
        payload = payload.view(-1, 8)

        timestamps = torch.tensor(
            [msg.timestamp for msg in window_messages],
            dtype=torch.float32,
        )
        delta_t = self._build_delta_t(timestamps)
        edge_index = self._build_edges(window_messages)
        batch = torch.zeros(payload.size(0), dtype=torch.long)

        labels = None
        if all(msg.label is not None for msg in window_messages):
            labels = torch.tensor([int(msg.label) for msg in window_messages], dtype=torch.long)

        return GraphBatchData(
            payload=payload,
            delta_t=delta_t,
            edge_index=edge_index,
            batch=batch,
            labels=labels,
        )

    def build_from_dataframe(self, df: pd.DataFrame) -> GraphBatchData:
        required_cols = {"timestamp", "can_id", "payload"}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"DataFrame 必须包含列: {required_cols}")

        messages: List[CANMessage] = []
        for row in df.itertuples(index=False):
            payload_tensor = torch.tensor(list(row.payload), dtype=torch.float32)
            label = getattr(row, "label", None)
            messages.append(
                CANMessage(
                    timestamp=float(row.timestamp),
                    can_id=int(row.can_id),
                    payload=payload_tensor,
                    label=label,
                )
            )
        return self.build_from_messages(messages)

    def _build_delta_t(self, timestamps: torch.Tensor) -> torch.Tensor:
        """
        返回 shape = [N, 1] 的时间间隔张量。

        注意：
        - 第一条报文没有前驱，因此其 delta_t 置为 0
        - 必须显式 reshape 成 [N, 1]，不能只保留 [N]
          否则后续线性层和阈值比较中非常容易触发错误广播
        """

        delta = torch.zeros_like(timestamps)
        if timestamps.numel() > 1:
            delta[1:] = timestamps[1:] - timestamps[:-1]
        return delta.unsqueeze(-1)

    def _build_edges(self, messages: List[CANMessage]) -> torch.Tensor:
        edge_pairs = []

        if self.config.connect_temporal:
            for idx in range(len(messages) - 1):
                edge_pairs.append((idx, idx + 1))
                edge_pairs.append((idx + 1, idx))

        if self.config.connect_same_id:
            for i in range(len(messages)):
                for j in range(i + 1, len(messages)):
                    if messages[i].can_id == messages[j].can_id:
                        edge_pairs.append((i, j))
                        edge_pairs.append((j, i))

        if not edge_pairs:
            edge_pairs.append((0, 0))

        return torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
