import unittest

import torch

from vehicular_ids.data.graph_builder import DynamicGraphBuilder, SlidingGraphConfig
from vehicular_ids.data.schemas import CANMessage
from vehicular_ids.engines.gated_ink_stream import GatedInkConfig, GatedInkStreamEngine
from vehicular_ids.models.dual_stream_ids import DualStreamIDS, DualStreamIDSConfig


class ShapeSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        messages = []
        timestamp = 0.0
        for idx in range(10):
            timestamp += 0.01
            messages.append(
                CANMessage(
                    timestamp=timestamp,
                    can_id=0x100 if idx % 2 == 0 else 0x200,
                    payload=torch.randint(0, 255, (8,), dtype=torch.float32),
                    label=0,
                )
            )

        builder = DynamicGraphBuilder(SlidingGraphConfig(window_size=10))
        self.batch_data = builder.build_from_messages(messages)
        self.model = DualStreamIDS(DualStreamIDSConfig())

    def test_dual_stream_output_shapes(self) -> None:
        output = self.model(
            payload=self.batch_data.payload,
            delta_t=self.batch_data.delta_t,
            edge_index=self.batch_data.edge_index,
            batch=self.batch_data.batch,
        )
        self.assertEqual(output["payload_feature"].shape[0], 10)
        self.assertEqual(output["time_feature"].shape, (10, 16))
        self.assertEqual(output["graph_feature"].shape[0], 1)
        self.assertEqual(output["logits"].shape, (10, 2))

    def test_engine_state_shapes(self) -> None:
        engine = GatedInkStreamEngine(self.model, GatedInkConfig(warmup_steps=2))
        output = engine.infer(
            payload=self.batch_data.payload,
            delta_t=self.batch_data.delta_t,
            edge_index=self.batch_data.edge_index,
            batch=self.batch_data.batch,
        )
        self.assertEqual(output.logits.shape, (10, 2))
        self.assertEqual(output.drift_score.shape, (10, 1))
        self.assertEqual(output.time_drift.shape, (10, 1))


if __name__ == "__main__":
    unittest.main()
