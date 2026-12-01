from __future__ import annotations

import torch

from vehicular_ids.engines.inference import GatedInkStreamEngine
from vehicular_ids.models.model import DualStreamIDS, DualStreamIDSConfig


def build_full_edge_index(num_nodes: int) -> torch.Tensor:
    node_range = torch.arange(num_nodes, dtype=torch.long)
    src = node_range.repeat_interleave(num_nodes)
    dst = node_range.repeat(num_nodes)
    return torch.stack([src, dst], dim=0)


def main() -> None:
    torch.manual_seed(7)

    num_nodes = 4
    hidden_dim = 16
    model = DualStreamIDS(DualStreamIDSConfig(hidden_dim=hidden_dim, num_classes=2))

    threshold_p_tensor = torch.full((num_nodes,), 10.0)
    threshold_t_tensor = torch.full((num_nodes,), 10.0)
    global_edge_index = build_full_edge_index(num_nodes)

    engine = GatedInkStreamEngine(
        model=model,
        threshold_p_tensor=threshold_p_tensor,
        threshold_t_tensor=threshold_t_tensor,
        num_nodes=num_nodes,
        warmup_steps=2,
        alpha=0.1,
        lambda_gate=1.0,
    )

    frames = [
        {
            "node_idx": 1,
            "payload_raw": torch.tensor([[0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]], dtype=torch.float32),
            "current_time": 1.000,
        },
        {
            "node_idx": 2,
            "payload_raw": torch.tensor([[0.05, 0.05, 0.10, 0.10, 0.15, 0.15, 0.20, 0.20]], dtype=torch.float32),
            "current_time": 1.020,
        },
        {
            "node_idx": 1,
            "payload_raw": torch.tensor([[0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]], dtype=torch.float32),
            "current_time": 1.040,
        },
    ]

    print("=== Smoke Test: DualStreamIDS + GatedInkStreamEngine ===")
    for step, frame in enumerate(frames):
        result = engine.process_frame(
            node_idx=frame["node_idx"],
            payload_raw=frame["payload_raw"],
            current_time=frame["current_time"],
            global_edge_index=global_edge_index,
        )
        pred = int(torch.argmax(result.logits, dim=-1).item())
        print(
            f"step={step} "
            f"node={frame['node_idx']} "
            f"warmup={result.in_warmup} "
            f"cached={result.used_cached_gnn} "
            f"local={result.used_local_update} "
            f"payload_drift={float(result.payload_drift.item()):.6f} "
            f"time_drift={float(result.time_drift.item()):.6f} "
            f"pred={pred} "
            f"logits={result.logits.squeeze(0).tolist()}"
        )


if __name__ == "__main__":
    main()
