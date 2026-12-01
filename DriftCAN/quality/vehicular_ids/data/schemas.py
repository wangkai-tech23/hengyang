from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class CANMessage:
    """
    单条 CAN 报文结构。

    Attributes:
        timestamp: 报文到达时间戳，单位秒。
        can_id: 报文标识符。
        payload: 8 字节原始负载，shape = [8]。
        label: 可选标签，0 表示正常，其它值表示攻击类别。
    """

    timestamp: float
    can_id: int
    payload: torch.Tensor
    label: Optional[int] = None


@dataclass
class GraphBatchData:
    """
    图模型输入批结构。

    这里显式约束每个张量的形状，避免下游模型隐式广播。
    """

    payload: torch.Tensor
    delta_t: torch.Tensor
    edge_index: torch.Tensor
    batch: torch.Tensor
    labels: Optional[torch.Tensor] = None
