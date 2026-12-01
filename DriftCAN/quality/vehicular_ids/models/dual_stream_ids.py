from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import SAGEConv, global_max_pool

from vehicular_ids.utils.tensor_checks import ensure_last_dim, ensure_rank


@dataclass
class DualStreamIDSConfig:
    payload_channels: int = 16
    payload_hidden_dim: int = 32
    time_hidden_dim: int = 16
    gnn_hidden_dim: int = 32
    fusion_hidden_dim: int = 64
    num_classes: int = 2
    dropout: float = 0.1


class PayloadCNNEncoder(nn.Module):
    """
    用于编码 8 字节 Payload 的 1D-CNN 分支。
    """

    def __init__(self, config: DualStreamIDSConfig) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(1, config.payload_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(config.payload_channels, config.payload_hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )

    def forward(self, payload: Tensor) -> Tensor:
        ensure_rank(payload, 2, "payload")
        ensure_last_dim(payload, 8, "payload")

        x = payload / 255.0
        x = x.unsqueeze(1)
        x = self.feature_extractor(x)
        return x.squeeze(-1)


class DeltaTimeEncoder(nn.Module):
    """
    用于编码时间间隔 delta_t 的线性流。
    """

    def __init__(self, config: DualStreamIDSConfig) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(1, config.time_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.time_hidden_dim, config.time_hidden_dim),
            nn.ReLU(),
        )

    def forward(self, delta_t: Tensor) -> Tensor:
        ensure_rank(delta_t, 2, "delta_t")
        ensure_last_dim(delta_t, 1, "delta_t")
        return self.encoder(delta_t)


class MaxSAGEGraphEncoder(nn.Module):
    """
    使用 max 聚合的 GraphSAGE 全局图编码器。
    """

    def __init__(self, config: DualStreamIDSConfig) -> None:
        super().__init__()
        input_dim = config.payload_hidden_dim + config.time_hidden_dim
        self.conv1 = SAGEConv(input_dim, config.gnn_hidden_dim, aggr="max")
        self.conv2 = SAGEConv(config.gnn_hidden_dim, config.gnn_hidden_dim, aggr="max")
        self.activation = nn.ReLU()

    def forward(self, node_features: Tensor, edge_index: Tensor, batch: Tensor) -> Tensor:
        ensure_rank(node_features, 2, "node_features")
        ensure_rank(edge_index, 2, "edge_index")
        ensure_rank(batch, 1, "batch")

        x = self.activation(self.conv1(node_features, edge_index))
        x = self.activation(self.conv2(x, edge_index))
        graph_feature = global_max_pool(x, batch)
        return graph_feature


class DualStreamIDS(nn.Module):
    """
    训练阶段模型：
    - 局部内容感知：Payload CNN
    - 时间动态感知：Delta t Encoder
    - 全局结构感知：GraphSAGE + max pooling
    """

    def __init__(self, config: DualStreamIDSConfig) -> None:
        super().__init__()
        self.config = config
        self.payload_encoder = PayloadCNNEncoder(config)
        self.time_encoder = DeltaTimeEncoder(config)
        self.graph_encoder = MaxSAGEGraphEncoder(config)

        fusion_input_dim = (
            config.payload_hidden_dim + config.time_hidden_dim + config.gnn_hidden_dim
        )
        self.classifier = nn.Sequential(
            nn.Linear(fusion_input_dim, config.fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.fusion_hidden_dim, config.num_classes),
        )

    def encode_streams(
        self,
        payload: Tensor,
        delta_t: Tensor,
        edge_index: Tensor,
        batch: Tensor,
    ) -> Dict[str, Tensor]:
        payload_feature = self.payload_encoder(payload)
        time_feature = self.time_encoder(delta_t)
        node_feature = torch.cat([payload_feature, time_feature], dim=-1)
        graph_feature = self.graph_encoder(node_feature, edge_index, batch)

        """
        graph_feature 的 shape = [B, Dg]
        当前任务中常见的是单图输入，因此 B=1。

        为了给每个节点拼接图级上下文，必须根据 batch 索引显式映射成 [N, Dg]。
        这里不能偷懒直接做广播相加或 unsqueeze 后拼接，
        否则在多图 batch 场景下会将错误的图特征分配到节点上。
        """
        expanded_graph_feature = graph_feature[batch]

        return {
            "payload_feature": payload_feature,
            "time_feature": time_feature,
            "node_feature": node_feature,
            "graph_feature": graph_feature,
            "expanded_graph_feature": expanded_graph_feature,
        }

    def forward(
        self,
        payload: Tensor,
        delta_t: Tensor,
        edge_index: Tensor,
        batch: Tensor,
    ) -> Dict[str, Tensor]:
        features = self.encode_streams(payload, delta_t, edge_index, batch)
        fused = torch.cat(
            [
                features["payload_feature"],
                features["time_feature"],
                features["expanded_graph_feature"],
            ],
            dim=-1,
        )
        logits = self.classifier(fused)
        features["fused_feature"] = fused
        features["logits"] = logits
        return features
