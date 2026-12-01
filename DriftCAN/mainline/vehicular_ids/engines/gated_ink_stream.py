from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor

from vehicular_ids.models.dual_stream_ids import DualStreamIDS
from vehicular_ids.utils.tensor_checks import ensure_last_dim, ensure_rank, ensure_same_shape


@dataclass
class EngineOutput:
    logits: Tensor
    drift_score: Tensor
    time_drift: Tensor
    used_full_inference: bool
    baseline_feature: Tensor
    warmup_completed: bool


@dataclass
class GatedInkConfig:
    ema_alpha: float = 0.2
    feature_drift_threshold: float = 0.35
    time_drift_threshold: float = 0.20
    confidence_gate: float = 0.80
    warmup_steps: int = 8
    num_classes: int = 2


class GatedInkStreamEngine:
    """
    边缘端近似推理引擎。

    设计目标：
    1. 在系统启动早期进行 Warm-up，避免初始基线不稳定。
    2. 使用门控 EMA 维护融合特征基线。
    3. 当当前样本与历史基线差异很小，且时间漂移也很小时，跳过完整推理。
    """

    def __init__(self, model: DualStreamIDS, config: GatedInkConfig, device: Optional[torch.device] = None) -> None:
        self.model = model
        self.config = config
        self.device = device or torch.device("cpu")

        self._baseline_feature: Optional[Tensor] = None
        self._baseline_delta_t: Optional[Tensor] = None
        self._last_logits: Optional[Tensor] = None
        self._step_count: int = 0

        self.model.eval()
        self.model.to(self.device)

    @property
    def warmup_completed(self) -> bool:
        return self._step_count >= self.config.warmup_steps

    def reset(self) -> None:
        self._baseline_feature = None
        self._baseline_delta_t = None
        self._last_logits = None
        self._step_count = 0

    @torch.no_grad()
    def infer(
        self,
        payload: Tensor,
        delta_t: Tensor,
        edge_index: Tensor,
        batch: Tensor,
    ) -> EngineOutput:
        payload = payload.to(self.device)
        delta_t = delta_t.to(self.device)
        edge_index = edge_index.to(self.device)
        batch = batch.to(self.device)

        ensure_rank(payload, 2, "payload")
        ensure_rank(delta_t, 2, "delta_t")
        ensure_last_dim(payload, 8, "payload")
        ensure_last_dim(delta_t, 1, "delta_t")

        features = self.model.encode_streams(payload, delta_t, edge_index, batch)
        fused_feature = torch.cat(
            [
                features["payload_feature"],
                features["time_feature"],
                features["expanded_graph_feature"],
            ],
            dim=-1,
        )

        if self._baseline_feature is None:
            logits = self.model.classifier(fused_feature)
            self._initialize_state(fused_feature, delta_t, logits)
            return self._build_output(
                logits=logits,
                drift_score=torch.ones(payload.size(0), 1, device=self.device),
                time_drift=torch.ones(payload.size(0), 1, device=self.device),
                used_full_inference=True,
            )

        baseline_feature = self._expand_baseline_feature(fused_feature)
        baseline_delta_t = self._expand_baseline_delta_t(delta_t)
        drift_score = self._compute_feature_drift(fused_feature, baseline_feature)
        time_drift = self._compute_time_drift(delta_t, baseline_delta_t)

        need_full_inference = self._should_run_full_inference(drift_score, time_drift)

        if need_full_inference or self._last_logits is None:
            logits = self.model.classifier(fused_feature)
            confidence = torch.softmax(logits, dim=-1).max(dim=-1, keepdim=True).values
            self._gated_update(fused_feature, delta_t, confidence, drift_score, time_drift)
            self._last_logits = logits
            used_full_inference = True
        else:
            """
            惰性推理剪枝：
            - 当前样本漂移低
            - 时间间隔稳定
            - 因此沿用上一次完整推理结果

            这里要求 self._last_logits 与当前节点数一致。
            如果节点数变化，直接复用旧 logits 会导致 shape 错误，
            因此必须重新走一次完整推理。
            """
            if self._last_logits.size(0) != payload.size(0):
                logits = self.model.classifier(fused_feature)
                confidence = torch.softmax(logits, dim=-1).max(dim=-1, keepdim=True).values
                self._gated_update(fused_feature, delta_t, confidence, drift_score, time_drift)
                self._last_logits = logits
                used_full_inference = True
            else:
                logits = self._last_logits
                used_full_inference = False

        self._step_count += 1

        return self._build_output(
            logits=logits,
            drift_score=drift_score,
            time_drift=time_drift,
            used_full_inference=used_full_inference,
        )

    def _initialize_state(self, fused_feature: Tensor, delta_t: Tensor, logits: Tensor) -> None:
        self._baseline_feature = fused_feature.mean(dim=0, keepdim=True)
        self._baseline_delta_t = delta_t.mean(dim=0, keepdim=True)
        self._last_logits = logits
        self._step_count = 1

    def _expand_baseline_feature(self, current_feature: Tensor) -> Tensor:
        if self._baseline_feature is None:
            raise RuntimeError("baseline_feature 尚未初始化。")
        return self._baseline_feature.expand(current_feature.size(0), -1)

    def _expand_baseline_delta_t(self, current_delta_t: Tensor) -> Tensor:
        if self._baseline_delta_t is None:
            raise RuntimeError("baseline_delta_t 尚未初始化。")
        return self._baseline_delta_t.expand(current_delta_t.size(0), -1)

    def _compute_feature_drift(self, current_feature: Tensor, baseline_feature: Tensor) -> Tensor:
        ensure_same_shape([current_feature, baseline_feature], ["current_feature", "baseline_feature"])
        numerator = torch.norm(current_feature - baseline_feature, p=2, dim=-1, keepdim=True)
        denominator = torch.norm(baseline_feature, p=2, dim=-1, keepdim=True).clamp_min(1e-6)
        return numerator / denominator

    def _compute_time_drift(self, current_delta_t: Tensor, baseline_delta_t: Tensor) -> Tensor:
        ensure_same_shape([current_delta_t, baseline_delta_t], ["current_delta_t", "baseline_delta_t"])
        diff = torch.abs(current_delta_t - baseline_delta_t)
        scale = torch.abs(baseline_delta_t).clamp_min(1e-6)
        return diff / scale

    def _should_run_full_inference(self, drift_score: Tensor, time_drift: Tensor) -> bool:
        """
        阈值判断逻辑：
        - 只要任一节点的特征漂移超过阈值，就触发完整推理
        - 或者任一节点的时间漂移超过阈值，也触发完整推理

        采用 any() 而不是 mean() 的原因：
        在入侵检测场景中，少量关键异常节点同样值得触发完整分析。
        如果错误地使用均值，局部攻击特征可能被大量正常节点“稀释”。
        """

        feature_alarm = torch.any(drift_score > self.config.feature_drift_threshold).item()
        time_alarm = torch.any(time_drift > self.config.time_drift_threshold).item()
        return bool(feature_alarm or time_alarm or (not self.warmup_completed))

    def _gated_update(
        self,
        current_feature: Tensor,
        current_delta_t: Tensor,
        confidence: Tensor,
        drift_score: Tensor,
        time_drift: Tensor,
    ) -> None:
        """
        门控 EMA 更新。

        核心思想：
        1. 只有在模型预测较为自信时，才允许当前样本参与更新
        2. 只有在漂移较低时，才认为当前样本仍属于“正常运行基线”的一部分

        为什么必须加门控：
        - 若把攻击态样本直接写入 EMA，会污染基线
        - 一旦基线被污染，后续异常分数会下降，系统检出率会受损

        shape 说明：
        - current_feature: [N, D]
        - current_delta_t: [N, 1]
        - confidence: [N, 1]
        - drift_score: [N, 1]
        - time_drift: [N, 1]

        注意 gate_mask 必须保持 [N, 1]，这样在与特征均值结合时不会发生错误广播。
        """

        gate_mask = (
            (confidence >= self.config.confidence_gate)
            & (drift_score <= self.config.feature_drift_threshold)
            & (time_drift <= self.config.time_drift_threshold)
        ).float()

        if torch.sum(gate_mask) == 0:
            return

        gated_feature_mean = (current_feature * gate_mask).sum(dim=0, keepdim=True) / gate_mask.sum()
        gated_delta_t_mean = (current_delta_t * gate_mask).sum(dim=0, keepdim=True) / gate_mask.sum()

        if self._baseline_feature is None or self._baseline_delta_t is None:
            self._baseline_feature = gated_feature_mean
            self._baseline_delta_t = gated_delta_t_mean
            return

        """
        EMA 更新公式：
            baseline_new = (1 - alpha) * baseline_old + alpha * current

        中文解释：
        - alpha 越大，说明系统更相信当前观测，基线更新更快
        - alpha 越小，说明系统更保守，更强调历史稳定状态
        - 本项目使用 gated_feature_mean 而不是全量均值，
          目的是避免异常节点污染正常基线
        """
        alpha = self.config.ema_alpha
        self._baseline_feature = (1.0 - alpha) * self._baseline_feature + alpha * gated_feature_mean
        self._baseline_delta_t = (1.0 - alpha) * self._baseline_delta_t + alpha * gated_delta_t_mean

    def _build_output(
        self,
        logits: Tensor,
        drift_score: Tensor,
        time_drift: Tensor,
        used_full_inference: bool,
    ) -> EngineOutput:
        baseline_feature = self._baseline_feature
        if baseline_feature is None:
            baseline_feature = torch.empty(0, device=self.device)

        return EngineOutput(
            logits=logits,
            drift_score=drift_score,
            time_drift=time_drift,
            used_full_inference=used_full_inference,
            baseline_feature=baseline_feature,
            warmup_completed=self.warmup_completed,
        )

    def state_dict(self) -> Dict[str, Optional[Tensor]]:
        return {
            "baseline_feature": self._baseline_feature,
            "baseline_delta_t": self._baseline_delta_t,
            "last_logits": self._last_logits,
            "step_count": torch.tensor(self._step_count, dtype=torch.long),
        }

    def load_state_dict(self, state: Dict[str, Optional[Tensor]]) -> None:
        self._baseline_feature = state.get("baseline_feature")
        self._baseline_delta_t = state.get("baseline_delta_t")
        self._last_logits = state.get("last_logits")
        step_count = state.get("step_count")
        self._step_count = int(step_count.item()) if isinstance(step_count, Tensor) else 0
