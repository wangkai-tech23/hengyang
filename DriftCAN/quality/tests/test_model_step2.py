import unittest

import torch

from vehicular_ids.models.model import DualStreamIDS, DualStreamIDSConfig


class DualStreamIDSModelStep2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = DualStreamIDS(DualStreamIDSConfig(hidden_dim=16, num_classes=2))

    def test_single_sample_forward(self) -> None:
        payload_raw = torch.rand(1, 8)
        delta_t = torch.rand(1, 1)
        global_edge_index = torch.tensor([[0], [0]], dtype=torch.long)

        logits = self.model(payload_raw, delta_t, global_edge_index)
        self.assertEqual(tuple(logits.shape), (1, 2))

    def test_batch_forward(self) -> None:
        payload_raw = torch.rand(4, 1, 8)
        delta_t = torch.rand(4, 1, 1)
        global_edge_index = torch.tensor(
            [
                [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
                [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
            ],
            dtype=torch.long,
        )

        logits = self.model(payload_raw, delta_t, global_edge_index)
        self.assertEqual(tuple(logits.shape), (4, 2))

    def test_fallback_edge_index_for_mismatched_global_graph(self) -> None:
        payload_raw = torch.rand(3, 1, 8)
        delta_t = torch.rand(3, 1, 1)
        mismatched_global_edge_index = torch.tensor(
            [[0, 1, 2, 3], [0, 1, 2, 3]],
            dtype=torch.long,
        )

        logits = self.model(payload_raw, delta_t, mismatched_global_edge_index)
        self.assertEqual(tuple(logits.shape), (3, 2))

    def test_forward_with_node_context(self) -> None:
        node_idx = torch.tensor([0, 2, 2], dtype=torch.long)
        payload_raw = torch.rand(3, 1, 8)
        delta_t = torch.rand(3, 1, 1)
        global_edge_index = torch.tensor(
            [
                [0, 0, 0, 1, 1, 1, 2, 2, 2],
                [0, 1, 2, 0, 1, 2, 0, 1, 2],
            ],
            dtype=torch.long,
        )

        output = self.model.forward_with_node_context(
            node_idx=node_idx,
            payload_raw=payload_raw,
            delta_t=delta_t,
            global_edge_index=global_edge_index,
        )
        self.assertEqual(tuple(output["logits"].shape), (3, 2))
        self.assertEqual(tuple(output["h_node_fused"].shape), (3, 16))
        self.assertEqual(tuple(output["gnn_output"].shape), (3, 16))
        self.assertEqual(tuple(output["target_embeddings"].shape), (3, 16))


if __name__ == "__main__":
    unittest.main()
