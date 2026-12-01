from __future__ import annotations

import random
from typing import List

import torch

from vehicular_ids.data.graph_builder import DynamicGraphBuilder, SlidingGraphConfig
from vehicular_ids.data.schemas import CANMessage
from vehicular_ids.engines.gated_ink_stream import GatedInkConfig, GatedInkStreamEngine
from vehicular_ids.models.dual_stream_ids import DualStreamIDS, DualStreamIDSConfig


def generate_messages(num_messages: int = 16) -> List[CANMessage]:
    messages: List[CANMessage] = []
    timestamp = 0.0
    for idx in range(num_messages):
        timestamp += 0.01 + random.random() * 0.002
        if idx == num_messages - 1:
            timestamp += 0.05

        payload = torch.randint(0, 256, (8,), dtype=torch.float32)
        can_id = [0x100, 0x120, 0x130][idx % 3]
        label = 1 if idx == num_messages - 1 else 0
        messages.append(
            CANMessage(
                timestamp=timestamp,
                can_id=can_id,
                payload=payload,
                label=label,
            )
        )
    return messages


def main() -> None:
    torch.manual_seed(7)
    random.seed(7)

    builder = DynamicGraphBuilder(SlidingGraphConfig(window_size=16))
    messages = generate_messages()
    batch_data = builder.build_from_messages(messages)

    model = DualStreamIDS(
        DualStreamIDSConfig(
            payload_hidden_dim=32,
            time_hidden_dim=16,
            gnn_hidden_dim=32,
            fusion_hidden_dim=64,
            num_classes=2,
        )
    )

    features = model(
        payload=batch_data.payload,
        delta_t=batch_data.delta_t,
        edge_index=batch_data.edge_index,
        batch=batch_data.batch,
    )
    print("训练模型 logits shape:", tuple(features["logits"].shape))

    engine = GatedInkStreamEngine(
        model=model,
        config=GatedInkConfig(
            ema_alpha=0.2,
            feature_drift_threshold=0.30,
            time_drift_threshold=0.25,
            confidence_gate=0.60,
            warmup_steps=4,
            num_classes=2,
        ),
    )

    for step in range(6):
        output = engine.infer(
            payload=batch_data.payload,
            delta_t=batch_data.delta_t,
            edge_index=batch_data.edge_index,
            batch=batch_data.batch,
        )
        print(
            f"step={step} full={output.used_full_inference} "
            f"warmup={output.warmup_completed} "
            f"drift_mean={output.drift_score.mean().item():.4f} "
            f"time_mean={output.time_drift.mean().item():.4f}"
        )


if __name__ == "__main__":
    main()
