import unittest

import torch

from vehicular_ids.models.model import DualStreamIDS, DualStreamIDSConfig
from vehicular_ids.utils.state_memory import NodeStateMemory


class StatefulTargetNodeTests(unittest.TestCase):
    def test_node_state_memory_update(self) -> None:
        memory = NodeStateMemory(num_nodes=4, hidden_dim=8, device=torch.device("cpu"))
        self.assertEqual(tuple(memory.features.shape), (4, 8))

        updated = torch.ones(4, 8)
        memory.update(updated)
        self.assertTrue(torch.allclose(memory.features, updated))

    def test_forward_with_external_global_state(self) -> None:
        model = DualStreamIDS(DualStreamIDSConfig(hidden_dim=8, num_classes=2))
        memory = NodeStateMemory(num_nodes=3, hidden_dim=8, device=torch.device("cpu"))

        node_idx = torch.tensor([1, 2], dtype=torch.long)
        payload_raw = torch.rand(2, 1, 8)
        delta_t = torch.rand(2, 1, 1)
        edge_index = torch.tensor(
            [
                [0, 0, 0, 1, 1, 1, 2, 2, 2],
                [0, 1, 2, 0, 1, 2, 0, 1, 2],
            ],
            dtype=torch.long,
        )

        output = model.forward_with_node_context(
            node_idx=node_idx,
            payload_raw=payload_raw,
            delta_t=delta_t,
            global_edge_index=edge_index,
            global_node_features=memory.features,
        )
        self.assertEqual(tuple(output["updated_global_node_features"].shape), (3, 8))
        memory.update(output["updated_global_node_features"])
        self.assertFalse(torch.allclose(memory.features, torch.zeros_like(memory.features)))


if __name__ == "__main__":
    unittest.main()
