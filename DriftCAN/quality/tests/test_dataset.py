import tempfile
import unittest
from pathlib import Path

import torch

from vehicular_ids.data.dataset import CarHackingCANDataset


class CarHackingDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)

        csv_path = root / "DoS_dataset.csv"
        csv_path.write_text(
            "\n".join(
                [
                    "1.000,0100,8,01,02,03,04,05,06,07,08,R",
                    "1.100,0100,8,11,12,13,14,15,16,17,18,T",
                    "1.300,0200,8,21,22,23,24,25,26,27,28,R",
                ]
            ),
            encoding="utf-8",
        )

        txt_path = root / "normal_run_data.txt"
        txt_path.write_text(
            "\n".join(
                [
                    "Timestamp: 1.500        ID: 0200    000    DLC: 8    01 01 01 01 01 01 01 01",
                    "Timestamp: 1.900        ID: 0100    000    DLC: 8    ff 00 00 00 00 00 00 00",
                ]
            ),
            encoding="utf-8",
        )

        self.dataset = CarHackingCANDataset(file_paths=[csv_path, txt_path])

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_basic_shapes(self) -> None:
        sample = self.dataset[0]
        self.assertIsInstance(sample["node_idx"], int)
        self.assertEqual(tuple(sample["payload_raw"].shape), (1, 8))
        self.assertEqual(tuple(sample["delta_t"].shape), (1, 1))
        self.assertEqual(tuple(sample["global_edge_index"].shape), (2, 4))

    def test_label_mapping(self) -> None:
        labels = [self.dataset[idx]["label"] for idx in range(len(self.dataset))]
        self.assertEqual(labels, [0, 1, 0, 0, 0])

    def test_delta_t_by_node_idx(self) -> None:
        delta_t = self.dataset.delta_t.squeeze(-1).squeeze(-1)
        expected = torch.tensor([0.0, 0.1, 0.0, 0.2, 0.8], dtype=torch.float32)
        self.assertTrue(torch.allclose(delta_t, expected, atol=1e-6))

    def test_collate_fn(self) -> None:
        batch = CarHackingCANDataset.collate_fn([self.dataset[0], self.dataset[1]])
        self.assertEqual(tuple(batch["node_idx"].shape), (2,))
        self.assertEqual(tuple(batch["payload_raw"].shape), (2, 1, 8))
        self.assertEqual(tuple(batch["delta_t"].shape), (2, 1, 1))
        self.assertEqual(tuple(batch["label"].shape), (2,))
        self.assertEqual(tuple(batch["global_edge_index"].shape), (2, 4))


if __name__ == "__main__":
    unittest.main()
