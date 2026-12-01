from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import torch
from torch import Tensor

from vehicular_ids.models.model import DualStreamIDS


Number = Union[float, int]


@dataclass
class InferenceResult:
    logits: Tensor
    payload_drift: Tensor
    time_drift: Tensor
    used_cached_gnn: bool
    used_local_update: bool
    used_full_recompute: bool
    in_warmup: bool
    current_step: int


class GatedInkStreamEngine:
    """
    GatedInkStream 近似推理引擎。

    这是对训练后 DualStreamIDS 的部署态包装，核心目标是：
    1. 为每个节点维护独立的 EMA 基线
    2. 在低漂移时直接复用历史 GNN 输出缓存，减少全图计算开销
    3. 在高漂移时触发全图重计算，同时严格禁止风险样本污染 EMA 基线
    """

    def __init__(
        self,
        model: DualStreamIDS,
        threshold_p_tensor: Tensor,
        threshold_t_tensor: Tensor,
        num_nodes: int,
        warmup_steps: int = 1000,
        alpha: float = 0.1,
        lambda_gate: float = 1.0,
        enable_local_update: bool = True,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.device = device or torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

        self.num_nodes = int(num_nodes)
        self.hidden_dim = int(self.model.config.hidden_dim)
        self.warmup_steps = int(warmup_steps)
        self.alpha = float(alpha)
        self.lambda_gate = float(lambda_gate)
        self.enable_local_update = bool(enable_local_update)

        self.threshold_p_tensor = self._normalize_threshold_tensor(
            threshold_p_tensor,
            name="threshold_p_tensor",
        )
        self.threshold_t_tensor = self._normalize_threshold_tensor(
            threshold_t_tensor,
            name="threshold_t_tensor",
        )

        """
        全局状态缓存说明：
        - global_node_features: [num_nodes, hidden_dim]
          保存每个节点最近一次确认可用的融合特征
        - gnn_output_cache: [num_nodes, hidden_dim]
          保存最近一次全图 GraphSAGE 输出
        - ema_baseline_payload: [num_nodes, hidden_dim]
          保存每个节点 payload 表征的 EMA 基线
        - ema_baseline_time: [num_nodes, 1]
          保存每个节点时间间隔 delta_t 的 EMA 基线
        - last_timestamp: [num_nodes, 1]
          保存每个节点上一次到达的真实时间戳

        特别注意：
        time 是标量，不应该硬塞成 [num_nodes, hidden_dim]。
        如果为了“统一维度”把它扩成 hidden_dim，再做阈值或 EMA 更新，
        既浪费显存，也容易在比较时误触发 broadcasting 错误。
        """
        self.global_node_features = torch.zeros(
            self.num_nodes,
            self.hidden_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self.gnn_output_cache = torch.zeros(
            self.num_nodes,
            self.hidden_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self.ema_baseline_payload = torch.zeros(
            self.num_nodes,
            self.hidden_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self.ema_baseline_time = torch.zeros(
            self.num_nodes,
            1,
            dtype=torch.float32,
            device=self.device,
        )
        self.last_timestamp = torch.zeros(
            self.num_nodes,
            1,
            dtype=torch.float64,
            device=self.device,
        )
        self.seen_mask = torch.zeros(
            self.num_nodes,
            1,
            dtype=torch.bool,
            device=self.device,
        )

        self.current_step = 0
        self._global_max_feature_cache = torch.zeros(
            self.hidden_dim,
            dtype=torch.float32,
            device=self.device,
        )
        self._global_max_count_cache = torch.zeros(
            self.hidden_dim,
            dtype=torch.long,
            device=self.device,
        )

    @torch.no_grad()
    def process_frame(
        self,
        node_idx: Union[int, Tensor],
        payload_raw: Tensor,
        current_time: Union[Number, Tensor],
        global_edge_index: Tensor,
        delta_t_override: Optional[Tensor] = None,
    ) -> InferenceResult:
        node_idx_int = self._normalize_node_idx(node_idx)
        payload_input = self._normalize_single_payload(payload_raw)
        current_time_tensor = self._normalize_current_time(current_time)
        delta_t = (
            self._normalize_delta_t_override(delta_t_override)
            if delta_t_override is not None
            else self._compute_delta_t(node_idx_int, current_time_tensor)
        )

        encoded = self.model.encode_node_features(
            payload_raw=payload_input,
            delta_t=delta_t,
        )
        h_payload = encoded["h_payload"]
        h_node_fused = encoded["h_node_fused"]

        if self.current_step < self.warmup_steps:
            logits = self._run_warmup_update(
                node_idx=node_idx_int,
                h_payload=h_payload,
                h_node_fused=h_node_fused,
                delta_t=delta_t,
                current_time=current_time_tensor,
                global_edge_index=global_edge_index,
            )
            result = InferenceResult(
                logits=logits,
                payload_drift=torch.zeros(1, 1, device=self.device),
                time_drift=torch.zeros(1, 1, device=self.device),
                used_cached_gnn=False,
                used_local_update=False,
                used_full_recompute=True,
                in_warmup=True,
                current_step=self.current_step,
            )
            self.current_step += 1
            return result

        payload_drift = self._compute_payload_drift(node_idx_int, h_payload)
        time_drift = self._compute_time_drift(node_idx_int, delta_t)

        threshold_p = self.threshold_p_tensor[node_idx_int].view(1, 1)
        threshold_t = self.threshold_t_tensor[node_idx_int].view(1, 1)
        is_safe = bool(
            (payload_drift < threshold_p * self.lambda_gate).item()
            and (time_drift < threshold_t * self.lambda_gate).item()
        )

        if is_safe:
            """
            安全分支：
            1. 当前样本与历史基线足够接近，视作正常运行轨迹的一部分
            2. 允许使用 alpha 对该节点的 payload/time EMA 基线做平滑更新
            3. 不运行全图 GNN，直接复用缓存好的节点嵌入进行分类

            这样做的核心收益是：
            - 节省全图消息传递开销
            - 同时保留对正常漂移的自适应能力
            """
            self._update_ema_payload(node_idx_int, h_payload)
            self._update_ema_time(node_idx_int, delta_t)
            self._update_last_timestamp(node_idx_int, current_time_tensor)

            cached_embedding = self.gnn_output_cache[node_idx_int].unsqueeze(0)
            logits = self.model.classify_embeddings(cached_embedding)
            result = InferenceResult(
                logits=logits,
                payload_drift=payload_drift,
                time_drift=time_drift,
                used_cached_gnn=True,
                used_local_update=False,
                used_full_recompute=False,
                in_warmup=False,
                current_step=self.current_step,
            )
            self.current_step += 1
            return result

        """
        风险分支：
        1. 当前样本超过节点专属阈值，不能相信它属于正常状态
        2. 严格禁止更新 EMA，防止攻击样本逐步污染基线
        3. 先判断该节点变化是否真的影响 max 聚合的全局邻域结果
        4. 若不会影响，则只局部更新目标节点 embedding
        5. 若会影响，再执行全图 GNN 并刷新缓存
        """
        self._update_last_timestamp(node_idx_int, current_time_tensor)
        new_node_feature = h_node_fused.squeeze(0)
        if self.enable_local_update and self._can_apply_local_risk_update(
            node_idx=node_idx_int,
            new_node_feature=new_node_feature,
            global_edge_index=global_edge_index,
        ):
            self.global_node_features[node_idx_int] = new_node_feature
            local_embedding = self._compute_local_target_embedding(new_node_feature)
            self.gnn_output_cache[node_idx_int] = local_embedding.squeeze(0)
            logits = self.model.classify_embeddings(local_embedding)
            result = InferenceResult(
                logits=logits,
                payload_drift=payload_drift,
                time_drift=time_drift,
                used_cached_gnn=False,
                used_local_update=True,
                used_full_recompute=False,
                in_warmup=False,
                current_step=self.current_step,
            )
        else:
            self.global_node_features[node_idx_int] = new_node_feature
            self.gnn_output_cache = self.model.run_gnn(
                node_features=self.global_node_features,
                global_edge_index=global_edge_index.to(self.device),
            )
            self._refresh_max_cache()
            logits = self.model.classify_embeddings(
                self.gnn_output_cache[node_idx_int].unsqueeze(0)
            )
            result = InferenceResult(
                logits=logits,
                payload_drift=payload_drift,
                time_drift=time_drift,
                used_cached_gnn=False,
                used_local_update=False,
                used_full_recompute=True,
                in_warmup=False,
                current_step=self.current_step,
            )
        self.current_step += 1
        return result

    def reset_state(self) -> None:
        self.global_node_features.zero_()
        self.gnn_output_cache.zero_()
        self.ema_baseline_payload.zero_()
        self.ema_baseline_time.zero_()
        self.last_timestamp.zero_()
        self.seen_mask.zero_()
        self.current_step = 0
        self._global_max_feature_cache.zero_()
        self._global_max_count_cache.zero_()

    def _run_warmup_update(
        self,
        node_idx: int,
        h_payload: Tensor,
        h_node_fused: Tensor,
        delta_t: Tensor,
        current_time: Tensor,
        global_edge_index: Tensor,
    ) -> Tensor:
        """
        Warm-up 阶段强制全图推理。

        设计原因：
        - 系统刚启动时，EMA 基线尚未稳定
        - 若此时就启用门控剪枝，缓存和阈值判断都缺乏可信参考
        - 因此前 warmup_steps 步一律走“更新状态 + 全图 GNN”流程
        """
        if not self.seen_mask[node_idx].item():
            self.ema_baseline_payload[node_idx] = h_payload.squeeze(0)
            self.ema_baseline_time[node_idx] = delta_t
        else:
            self._update_ema_payload(node_idx, h_payload)
            self._update_ema_time(node_idx, delta_t)

        self.global_node_features[node_idx] = h_node_fused.squeeze(0)
        self._update_last_timestamp(node_idx, current_time)
        self.gnn_output_cache = self.model.run_gnn(
            node_features=self.global_node_features,
            global_edge_index=global_edge_index.to(self.device),
        )
        self._refresh_max_cache()
        logits = self.model.classify_embeddings(
            self.gnn_output_cache[node_idx].unsqueeze(0)
        )
        self.seen_mask[node_idx] = True
        return logits

    def _normalize_threshold_tensor(self, threshold: Tensor, name: str) -> Tensor:
        if threshold.dim() != 1:
            raise ValueError(f"{name} 必须为 [num_nodes]，当前 shape={tuple(threshold.shape)}")
        if threshold.size(0) != self.num_nodes:
            raise ValueError(
                f"{name} 长度必须等于 num_nodes={self.num_nodes}，"
                f"当前长度={threshold.size(0)}"
            )
        return threshold.to(self.device, dtype=torch.float32)

    def _normalize_node_idx(self, node_idx: Union[int, Tensor]) -> int:
        if isinstance(node_idx, Tensor):
            if node_idx.numel() != 1:
                raise ValueError("node_idx Tensor 必须只包含一个元素。")
            node_idx = int(node_idx.item())
        node_idx_int = int(node_idx)
        if node_idx_int < 0 or node_idx_int >= self.num_nodes:
            raise IndexError(
                f"node_idx 越界，合法范围 [0, {self.num_nodes - 1}]，实际值 {node_idx_int}"
            )
        return node_idx_int

    def _normalize_single_payload(self, payload_raw: Tensor) -> Tensor:
        if payload_raw.dim() == 2 and tuple(payload_raw.shape) == (1, 8):
            payload_raw = payload_raw.unsqueeze(0)
        if payload_raw.dim() != 3 or payload_raw.size(0) != 1 or payload_raw.size(1) != 1 or payload_raw.size(2) != 8:
            raise ValueError(
                f"process_frame 的 payload_raw 必须为 [1, 8] 或 [1, 1, 8]，"
                f"当前 shape={tuple(payload_raw.shape)}"
            )
        return payload_raw.to(self.device, dtype=torch.float32)

    def _normalize_current_time(self, current_time: Union[Number, Tensor]) -> Tensor:
        if isinstance(current_time, Tensor):
            if current_time.numel() != 1:
                raise ValueError("current_time Tensor 必须只包含一个元素。")
            time_value = float(current_time.item())
        else:
            time_value = float(current_time)
        return torch.tensor([[time_value]], dtype=torch.float64, device=self.device)

    def _normalize_delta_t_override(self, delta_t_override: Tensor) -> Tensor:
        if delta_t_override.dim() == 3:
            if tuple(delta_t_override.shape) != (1, 1, 1):
                raise ValueError(
                    f"delta_t_override 三维输入必须为 [1, 1, 1]，当前 shape={tuple(delta_t_override.shape)}"
                )
            delta_t_override = delta_t_override.view(1, 1)
        elif delta_t_override.dim() == 2:
            if tuple(delta_t_override.shape) != (1, 1):
                raise ValueError(
                    f"delta_t_override 二维输入必须为 [1, 1]，当前 shape={tuple(delta_t_override.shape)}"
                )
        else:
            raise ValueError(
                f"delta_t_override 必须为 [1, 1] 或 [1, 1, 1]，当前 shape={tuple(delta_t_override.shape)}"
            )
        return delta_t_override.to(self.device, dtype=torch.float32)

    def _compute_delta_t(self, node_idx: int, current_time: Tensor) -> Tensor:
        """
        按节点独立计算绝对时间差。

        第一条报文没有历史时间戳，因此 delta_t 定义为 0。
        后续报文使用当前时刻与该节点上次时刻的绝对差。
        """
        if not self.seen_mask[node_idx].item():
            return torch.zeros(1, 1, dtype=torch.float32, device=self.device)
        return (current_time - self.last_timestamp[node_idx].view(1, 1)).abs().float()

    def _compute_payload_drift(self, node_idx: int, h_payload: Tensor) -> Tensor:
        baseline = self.ema_baseline_payload[node_idx].view(1, self.hidden_dim)
        diff = h_payload - baseline
        return torch.norm(diff, p=2, dim=-1, keepdim=True)

    def _compute_time_drift(self, node_idx: int, delta_t: Tensor) -> Tensor:
        baseline_time = self.ema_baseline_time[node_idx].view(1, 1)
        return torch.abs(delta_t - baseline_time)

    def _update_ema_payload(self, node_idx: int, h_payload: Tensor) -> None:
        """
        对单节点 payload 表征执行 EMA 更新。

        中文解释：
        - new = (1 - alpha) * old + alpha * current
        - 只更新当前 node_idx 对应的一行，绝不能误更新整张表
        - 这里显式使用 [1, hidden_dim] -> [hidden_dim] 的 squeeze，
          是为了避免把 batch 维误广播到 [num_nodes, hidden_dim]
        """
        current_feature = h_payload.squeeze(0)
        old_feature = self.ema_baseline_payload[node_idx]
        self.ema_baseline_payload[node_idx] = (1.0 - self.alpha) * old_feature + self.alpha * current_feature
        self.seen_mask[node_idx] = True

    def _update_ema_time(self, node_idx: int, delta_t: Tensor) -> None:
        """
        对单节点时间基线执行 EMA 更新。

        注意 ema_baseline_time 的 shape 是 [num_nodes, 1]。
        因此当前 delta_t 必须保持 [1, 1]，并在写回前 squeeze 成 [1]。
        如果把 [1, 1] 直接与 [num_nodes, 1] 混算，很容易误触发广播。
        """
        current_delta_t = delta_t.squeeze(0)
        old_delta_t = self.ema_baseline_time[node_idx]
        self.ema_baseline_time[node_idx] = (1.0 - self.alpha) * old_delta_t + self.alpha * current_delta_t
        self.seen_mask[node_idx] = True

    def _update_last_timestamp(self, node_idx: int, current_time: Tensor) -> None:
        self.last_timestamp[node_idx] = current_time.squeeze(0)
        self.seen_mask[node_idx] = True

    def _refresh_max_cache(self) -> None:
        """
        缓存当前全局节点特征在每个通道上的最大值及其贡献节点数量。

        这份缓存是局部风险更新的关键：
        - 如果某个节点的变化不会改变任何通道的全局 max 聚合结果，
          那么除该节点自身外，其它节点的邻域聚合结果不变
        - 在这种情况下，无需全图重算，只需局部更新目标节点即可
        """
        self._global_max_feature_cache = torch.max(self.global_node_features, dim=0).values
        expanded_max = self._global_max_feature_cache.unsqueeze(0).expand_as(self.global_node_features)
        contributor_mask = torch.isclose(
            self.global_node_features,
            expanded_max,
            atol=1e-6,
            rtol=1e-5,
        )
        self._global_max_count_cache = contributor_mask.sum(dim=0)

    def _can_apply_local_risk_update(
        self,
        node_idx: int,
        new_node_feature: Tensor,
        global_edge_index: Tensor,
    ) -> bool:
        if not self._is_supported_local_update_case(global_edge_index):
            return False

        old_feature = self.global_node_features[node_idx]
        global_max = self._global_max_feature_cache
        max_count = self._global_max_count_cache

        old_is_max = torch.isclose(old_feature, global_max, atol=1e-6, rtol=1e-5)
        unique_old_is_max = old_is_max & (max_count == 1)

        new_exceeds_max = new_node_feature > (global_max + 1e-6)
        old_unique_max_is_lost = unique_old_is_max & (new_node_feature < (global_max - 1e-6))

        """
        局部风险更新判定逻辑：
        - 若新特征在某些通道上超过旧的全局最大值，则这些通道的邻域 max 会变化
        - 若该节点原本是某些通道的唯一最大贡献者，且现在下降了，
          则这些通道的邻域 max 也会变化

        只要出现以上任一情况，就必须全图重算。
        否则说明邻域 max 结果保持不变，可退化为只更新目标节点自身输出。
        """
        return not bool(torch.any(new_exceeds_max | old_unique_max_is_lost).item())

    def _is_supported_local_update_case(self, global_edge_index: Tensor) -> bool:
        if not self._is_fully_connected_topology(global_edge_index):
            return False
        conv = self.model.gnn
        return bool(getattr(conv, "aggr", None) == "max" and not getattr(conv, "project", False))

    def _is_fully_connected_topology(self, global_edge_index: Tensor) -> bool:
        edge_index = global_edge_index.to(self.device)
        expected_edges = self.num_nodes * self.num_nodes
        return bool(edge_index.dim() == 2 and edge_index.size(0) == 2 and edge_index.size(1) == expected_edges)

    def _compute_local_target_embedding(self, node_feature: Tensor) -> Tensor:
        """
        在“全连接 + max 聚合 + 单层 GraphSAGE”条件下，对单个目标节点做局部更新。

        数学直觉：
        - 全连接图中，每个节点看到的邻域候选集合相同
        - 若本次变化没有改变任何通道的全局 max 邻域聚合结果，
          则其它节点的聚合输入保持不变
        - 对目标节点而言，只需重新计算：
              lin_l(global_max_neighbor) + lin_r(new_self_feature)
          即可得到新的节点 embedding
        """
        conv = self.model.gnn
        neighbor_agg = self._global_max_feature_cache.unsqueeze(0)
        out = conv.lin_l(neighbor_agg)
        if getattr(conv, "root_weight", False):
            out = out + conv.lin_r(node_feature.unsqueeze(0))
        if getattr(conv, "normalize", False):
            out = torch.nn.functional.normalize(out, p=2.0, dim=-1)
        return out
