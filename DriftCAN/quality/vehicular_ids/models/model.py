from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.nn import SAGEConv


@dataclass
class DualStreamIDSConfig:
    """
    DualStreamIDS 配置。

    Attributes:
        cnn_channels: 1D-CNN 的输出通道数。
        hidden_dim: Payload 流、时间流、融合层和 GNN 的统一隐藏维度。
        num_classes: 分类类别数，当前任务为二分类。
    """

    cnn_channels: int = 16
    hidden_dim: int = 32
    num_classes: int = 2


class DualStreamIDS(nn.Module):
    """
    双流时空感知 GNN 模型。

    模型结构：
    1. payload_encoder: 1D-CNN 提取 8 字节 Payload 局部模式
    2. time_encoder: 线性层编码 delta_t
    3. fusion_layer: 拼接后映射回 hidden_dim
    4. gnn: 使用 aggr='max' 的 GraphSAGE 建模全局拓扑关系
    5. classifier: 两层 MLP 输出二分类 logits
    """

    def __init__(self, config: Optional[DualStreamIDSConfig] = None) -> None:
        super().__init__()
        self.config = config or DualStreamIDSConfig()

        self.payload_encoder = nn.Sequential(
            nn.Conv1d(
                in_channels=1,
                out_channels=self.config.cnn_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(self.config.cnn_channels * 8, self.config.hidden_dim),
            nn.ReLU(),
        )

        self.time_encoder = nn.Linear(1, self.config.hidden_dim)

        self.fusion_layer = nn.Sequential(
            nn.Linear(self.config.hidden_dim * 2, self.config.hidden_dim),
            nn.ReLU(),
        )

        self.gnn = SAGEConv(
            in_channels=self.config.hidden_dim,
            out_channels=self.config.hidden_dim,
            aggr="max",
        )

        self.classifier = nn.Sequential(
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.config.hidden_dim, self.config.num_classes),
        )

    def encode_node_features(self, payload_raw: Tensor, delta_t: Tensor) -> Dict[str, Tensor]:
        """
        抽取单节点或多节点的局部特征，并完成双流融合。

        Returns:
            {
                "payload_input": [B, 1, 8],
                "delta_t_input": [B, 1],
                "h_payload": [B, hidden_dim],
                "h_time": [B, hidden_dim],
                "h_node_fused": [B, hidden_dim],
            }
        """
        payload_input = self._normalize_payload_input(payload_raw)
        delta_t_input = self._normalize_delta_t_input(delta_t)

        h_payload = self.payload_encoder(payload_input)
        h_time = torch.relu(self.time_encoder(delta_t_input))
        h_node_fused = self.fusion_layer(torch.cat([h_payload, h_time], dim=-1))

        return {
            "payload_input": payload_input,
            "delta_t_input": delta_t_input,
            "h_payload": h_payload,
            "h_time": h_time,
            "h_node_fused": h_node_fused,
        }

    def run_gnn(self, node_features: Tensor, global_edge_index: Tensor) -> Tensor:
        """
        对当前图节点特征执行一轮 GraphSAGE。
        """
        if node_features.dim() != 2:
            raise ValueError(
                f"node_features 必须为 [N, hidden_dim]，当前 shape={tuple(node_features.shape)}"
            )
        edge_index = self._normalize_edge_index(
            global_edge_index=global_edge_index,
            num_nodes=node_features.size(0),
            device=node_features.device,
        )
        return self.gnn(node_features, edge_index)

    def classify_embeddings(self, node_embeddings: Tensor) -> Tensor:
        """
        对 GNN 输出的节点嵌入执行分类。
        """
        if node_embeddings.dim() != 2:
            raise ValueError(
                f"node_embeddings 必须为 [B, hidden_dim]，当前 shape={tuple(node_embeddings.shape)}"
            )
        return self.classifier(node_embeddings)

    def forward_with_node_context(
        self,
        node_idx: Tensor,
        payload_raw: Tensor,
        delta_t: Tensor,
        global_edge_index: Tensor,
        global_node_features: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        更贴近 intro 描述的“目标节点式”前向接口。

        输入语义：
        - node_idx: 当前待判别节点索引，shape = [B]
        - payload_raw: 目标节点对应的当前帧 payload，shape = [B, 1, 8]
        - delta_t: 目标节点对应的时间间隔，shape = [B, 1] 或 [B, 1, 1]
        - global_edge_index: 全局静态拓扑
        - global_node_features: 可选的全局节点特征缓存，shape = [N, hidden_dim]

        输出语义：
        - logits: shape = [B, num_classes]
        - h_node_fused: shape = [B, hidden_dim]
        - gnn_output: shape = [N, hidden_dim]
        - target_embeddings: shape = [B, hidden_dim]
        - updated_global_node_features: shape = [N, hidden_dim]

        设计目的：
        - 训练阶段也尽量与部署阶段共享“目标节点 + 全局图”这套语义
        - 避免把一个 batch 粗暴视作独立小图，导致训练/推理假设脱节
        """
        encoded = self.encode_node_features(payload_raw=payload_raw, delta_t=delta_t)
        target_node_idx = self._normalize_node_idx(node_idx)
        num_nodes = self._infer_num_nodes_from_edge_index(global_edge_index)

        if global_node_features is None:
            working_node_features = torch.zeros(
                num_nodes,
                self.config.hidden_dim,
                dtype=encoded["h_node_fused"].dtype,
                device=encoded["h_node_fused"].device,
            )
        else:
            if global_node_features.dim() != 2 or global_node_features.size(1) != self.config.hidden_dim:
                raise ValueError(
                    "global_node_features 必须为 [N, hidden_dim]，"
                    f"当前 shape={tuple(global_node_features.shape)}"
                )
            if global_node_features.size(0) != num_nodes:
                raise ValueError(
                    "global_node_features 的节点数必须与 global_edge_index 对应，"
                    f"edge 推断 N={num_nodes}, feature N={global_node_features.size(0)}"
                )
            working_node_features = global_node_features.clone()

        pooled_target_feature = self._pool_duplicate_targets(
            node_idx=target_node_idx,
            target_features=encoded["h_node_fused"],
            num_nodes=num_nodes,
        )

        update_mask = pooled_target_feature["update_mask"]
        """
        这里显式用 update_mask 挑出当前 batch 中实际出现过的节点，再写回全局缓存。
        这样可以避免默认零向量把“本 batch 未出现”的节点状态覆盖掉。
        """
        working_node_features[update_mask] = pooled_target_feature["pooled_features"][update_mask]

        gnn_output = self.run_gnn(
            node_features=working_node_features,
            global_edge_index=global_edge_index,
        )
        target_embeddings = gnn_output[target_node_idx]
        logits = self.classify_embeddings(target_embeddings)

        return {
            "logits": logits,
            "h_node_fused": encoded["h_node_fused"],
            "gnn_output": gnn_output,
            "target_embeddings": target_embeddings,
            "updated_global_node_features": working_node_features,
        }

    def forward(
        self,
        payload_raw: Tensor,
        delta_t: Tensor,
        global_edge_index: Tensor,
    ) -> Tensor:
        """
        Args:
            payload_raw:
                - 单样本时可为 [1, 8]
                - Batch 时可为 [B, 1, 8]
            delta_t:
                - 单样本时可为 [1, 1]
                - Batch 时可为 [B, 1] 或 [B, 1, 1]
            global_edge_index:
                - shape = [2, E]

        Returns:
            logits: shape = [B, num_classes]

        这里约定一个 batch 内的样本视为当前图中的若干节点。
        因此 batch_size 也是当前 GNN 的节点数。
        """
        encoded = self.encode_node_features(payload_raw=payload_raw, delta_t=delta_t)
        gnn_feature = self.run_gnn(
            node_features=encoded["h_node_fused"],
            global_edge_index=global_edge_index,
        )
        return self.classify_embeddings(gnn_feature)

    def _normalize_payload_input(self, payload_raw: Tensor) -> Tensor:
        """
        将 payload 统一整理为 [B, 1, 8]。

        支持输入：
        - [1, 8]：单样本 Dataset 输出
        - [B, 1, 8]：DataLoader batch 输出

        这里严格校验 shape，避免后续 Conv1d 因维度错位而静默广播或报错。
        """
        if payload_raw.dim() == 2:
            if payload_raw.size(0) == 1 and payload_raw.size(1) == 8:
                payload_raw = payload_raw.unsqueeze(0)
            else:
                raise ValueError(
                    f"payload_raw 二维输入仅支持 [1, 8]，当前 shape={tuple(payload_raw.shape)}"
                )
        elif payload_raw.dim() != 3:
            raise ValueError(
                f"payload_raw 必须是 [1, 8] 或 [B, 1, 8]，当前 shape={tuple(payload_raw.shape)}"
            )

        if payload_raw.size(1) != 1 or payload_raw.size(2) != 8:
            raise ValueError(
                f"payload_raw 归一化后必须为 [B, 1, 8]，当前 shape={tuple(payload_raw.shape)}"
            )
        return payload_raw.float()

    def _normalize_delta_t_input(self, delta_t: Tensor) -> Tensor:
        """
        将 delta_t 统一整理为 [B, 1]。

        支持输入：
        - [1, 1]：单样本 Dataset 输出
        - [B, 1]：标准 batch 形式
        - [B, 1, 1]：由 collate_fn 堆叠后的 batch 形式
        """
        if delta_t.dim() == 3:
            if delta_t.size(1) != 1 or delta_t.size(2) != 1:
                raise ValueError(
                    f"delta_t 三维输入必须为 [B, 1, 1]，当前 shape={tuple(delta_t.shape)}"
                )
            delta_t = delta_t.squeeze(-1)
        elif delta_t.dim() == 2:
            if delta_t.size(1) != 1:
                raise ValueError(
                    f"delta_t 二维输入必须为 [B, 1]，当前 shape={tuple(delta_t.shape)}"
                )
        else:
            raise ValueError(
                f"delta_t 必须是 [1, 1]、[B, 1] 或 [B, 1, 1]，当前 shape={tuple(delta_t.shape)}"
            )
        return delta_t.float()

    def _normalize_edge_index(
        self,
        global_edge_index: Tensor,
        num_nodes: int,
        device: torch.device,
    ) -> Tensor:
        """
        规范化 edge_index。

        正常情况下，global_edge_index 应该满足：
        - shape = [2, E]
        - 所有节点索引都落在 [0, num_nodes - 1]

        但在实际 DataLoader 场景中，dataset 返回的全局拓扑可能对应“全集节点数”，
        而当前 batch 只包含其中一部分样本。此时如果直接使用原 edge_index，
        SAGEConv 会因为索引越界而失败。

        因此这里采用保守策略：
        - 如果 edge_index 与当前 batch 节点数兼容，则直接使用
        - 否则回退为“当前 batch 内节点的全连接图”

        这样可以保证 forward 在单样本和 batch 样本下都稳定工作。
        """
        if global_edge_index.dim() != 2 or global_edge_index.size(0) != 2:
            raise ValueError(
                f"global_edge_index 必须为 [2, E]，当前 shape={tuple(global_edge_index.shape)}"
            )

        edge_index = global_edge_index.to(device=device, dtype=torch.long)
        if edge_index.numel() == 0:
            return self._build_full_edge_index(num_nodes, device)

        max_index = int(edge_index.max().item())
        min_index = int(edge_index.min().item())
        if min_index < 0 or max_index >= num_nodes:
            return self._build_full_edge_index(num_nodes, device)
        return edge_index

    def _build_full_edge_index(self, num_nodes: int, device: torch.device) -> Tensor:
        """
        为当前 batch 动态构建带自环的全连接图。

        特别是单样本时，必须至少保留一个自环边 [0 -> 0]，
        否则消息传递层没有可用邻接关系。
        """
        node_range = torch.arange(num_nodes, device=device, dtype=torch.long)
        src = node_range.repeat_interleave(num_nodes)
        dst = node_range.repeat(num_nodes)
        return torch.stack([src, dst], dim=0)

    def _normalize_node_idx(self, node_idx: Tensor) -> Tensor:
        if node_idx.dim() != 1:
            raise ValueError(f"node_idx 必须为 [B]，当前 shape={tuple(node_idx.shape)}")
        return node_idx.long().to(node_idx.device)

    def _infer_num_nodes_from_edge_index(self, global_edge_index: Tensor) -> int:
        if global_edge_index.dim() != 2 or global_edge_index.size(0) != 2:
            raise ValueError(
                f"global_edge_index 必须为 [2, E]，当前 shape={tuple(global_edge_index.shape)}"
            )
        if global_edge_index.numel() == 0:
            raise ValueError("global_edge_index 不能为空。")
        return int(global_edge_index.max().item()) + 1

    def _pool_duplicate_targets(
        self,
        node_idx: Tensor,
        target_features: Tensor,
        num_nodes: int,
    ) -> Dict[str, Tensor]:
        """
        当一个 batch 中同一个 node_idx 出现多次时，先对其融合特征做均值合并。

        原因：
        - 训练 batch 可能含有同一 CAN ID 的多条报文
        - 若直接按出现顺序覆盖写入，会让结果依赖样本顺序
        - 用均值聚合更稳妥，也更符合“该节点当前上下文状态”的近似构造
        """
        pooled = torch.zeros(
            num_nodes,
            target_features.size(-1),
            dtype=target_features.dtype,
            device=target_features.device,
        )
        counts = torch.zeros(num_nodes, 1, dtype=target_features.dtype, device=target_features.device)

        pooled.index_add_(0, node_idx, target_features)
        counts.index_add_(
            0,
            node_idx,
            torch.ones(node_idx.size(0), 1, dtype=target_features.dtype, device=target_features.device),
        )

        update_mask = counts.squeeze(-1) > 0
        pooled[update_mask] = pooled[update_mask] / counts[update_mask]

        return {
            "pooled_features": pooled,
            "update_mask": update_mask,
        }
