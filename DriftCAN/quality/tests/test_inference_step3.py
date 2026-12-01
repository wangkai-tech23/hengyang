import unittest

import torch

from vehicular_ids.engines.inference import GatedInkStreamEngine
from vehicular_ids.models.model import DualStreamIDS, DualStreamIDSConfig


def build_full_edge_index(num_nodes: int) -> torch.Tensor:
    node_range = torch.arange(num_nodes, dtype=torch.long)
    src = node_range.repeat_interleave(num_nodes)
    dst = node_range.repeat(num_nodes)
    return torch.stack([src, dst], dim=0)


class GatedInkStreamEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.num_nodes = 3
        self.model = DualStreamIDS(DualStreamIDSConfig(hidden_dim=16, num_classes=2))
        self.edge_index = build_full_edge_index(self.num_nodes)

    def test_warmup_runs_full_gnn(self) -> None:
        engine = GatedInkStreamEngine(
            model=self.model,
            threshold_p_tensor=torch.ones(self.num_nodes),
            threshold_t_tensor=torch.ones(self.num_nodes),
            num_nodes=self.num_nodes,
            warmup_steps=2,
        )
        result = engine.process_frame(
            node_idx=1,
            payload_raw=torch.rand(1, 8),
            current_time=1.0,
            global_edge_index=self.edge_index,
        )
        self.assertFalse(result.used_cached_gnn)
        self.assertTrue(result.in_warmup)
        self.assertEqual(tuple(result.logits.shape), (1, 2))
        self.assertEqual(tuple(engine.gnn_output_cache.shape), (self.num_nodes, 16))

    def test_safe_branch_uses_cache(self) -> None:
        engine = GatedInkStreamEngine(
            model=self.model,
            threshold_p_tensor=torch.full((self.num_nodes,), 100.0),
            threshold_t_tensor=torch.full((self.num_nodes,), 100.0),
            num_nodes=self.num_nodes,
            warmup_steps=1,
        )
        payload = torch.rand(1, 8)
        engine.process_frame(
            node_idx=0,
            payload_raw=payload,
            current_time=1.0,
            global_edge_index=self.edge_index,
        )
        result = engine.process_frame(
            node_idx=0,
            payload_raw=payload,
            current_time=1.1,
            global_edge_index=self.edge_index,
        )
        self.assertTrue(result.used_cached_gnn)
        self.assertFalse(result.in_warmup)
        self.assertEqual(tuple(result.logits.shape), (1, 2))

    def test_risk_branch_refreshes_gnn(self) -> None:
        engine = GatedInkStreamEngine(
            model=self.model,
            threshold_p_tensor=torch.zeros(self.num_nodes),
            threshold_t_tensor=torch.zeros(self.num_nodes),
            num_nodes=self.num_nodes,
            warmup_steps=1,
        )
        payload = torch.rand(1, 8)
        engine.process_frame(
            node_idx=2,
            payload_raw=payload,
            current_time=1.0,
            global_edge_index=self.edge_index,
        )
        result = engine.process_frame(
            node_idx=2,
            payload_raw=payload + 0.5,
            current_time=1.3,
            global_edge_index=self.edge_index,
        )
        self.assertFalse(result.used_cached_gnn)
        self.assertFalse(result.in_warmup)
        self.assertEqual(tuple(result.payload_drift.shape), (1, 1))
        self.assertEqual(tuple(result.time_drift.shape), (1, 1))

    def test_local_risk_update_condition(self) -> None:
        engine = GatedInkStreamEngine(
            model=self.model,
            threshold_p_tensor=torch.zeros(self.num_nodes),
            threshold_t_tensor=torch.zeros(self.num_nodes),
            num_nodes=self.num_nodes,
            warmup_steps=1,
        )

        engine.global_node_features = torch.tensor(
            [
                [0.1] * 16,
                [0.5] * 16,
                [0.3] * 16,
            ],
            dtype=torch.float32,
        )
        engine._refresh_max_cache()

        can_local = engine._can_apply_local_risk_update(
            node_idx=2,
            new_node_feature=torch.tensor([0.31] * 16, dtype=torch.float32),
            global_edge_index=self.edge_index,
        )
        must_full = engine._can_apply_local_risk_update(
            node_idx=1,
            new_node_feature=torch.tensor([0.05] * 16, dtype=torch.float32),
            global_edge_index=self.edge_index,
        )
        self.assertTrue(can_local)
        self.assertFalse(must_full)


if __name__ == "__main__":
    unittest.main()
