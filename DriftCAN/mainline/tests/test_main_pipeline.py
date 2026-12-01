import unittest
import tempfile
from pathlib import Path

import torch

from main import (
    build_streaming_calibration_variants,
    build_temperature_scaling_audit,
    cap_indices,
    compute_classification_metrics,
    measure_pure_compute_throughput,
    profile_thresholds,
    select_validation_configs_by_mode,
    split_indices,
    stream_evaluate,
)
from vehicular_ids.data.dataset import CarHackingCANDataset
from vehicular_ids.models.model import DualStreamIDS, DualStreamIDSConfig


class MainPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        csv_path = Path(temp_dir.name) / "DoS_dataset.csv"
        frames = []
        for index in range(64):
            can_id = "0100" if index % 2 == 0 else "0200"
            label = "T" if index % 4 == 0 else "R"
            frames.append(f"{1 + index * 0.01:.3f},{can_id},8,01,02,03,04,05,06,07,08,{label}")
        csv_path.write_text("\n".join(frames), encoding="utf-8")
        self.dataset = CarHackingCANDataset(file_paths=[csv_path])
        self.small_indices = list(range(32))
        self.model = DualStreamIDS(DualStreamIDSConfig(hidden_dim=16, num_classes=2))
        self.device = torch.device("cpu")

    def test_split_indices(self) -> None:
        train_idx, val_idx, test_idx = split_indices(10, 0.6, 0.2, 0.2)
        self.assertEqual(len(train_idx), 6)
        self.assertEqual(len(val_idx), 2)
        self.assertEqual(len(test_idx), 2)

    def test_cap_indices(self) -> None:
        self.assertEqual(cap_indices(list(range(10)), 3), [0, 1, 2])

    def test_metrics_keys(self) -> None:
        metrics = compute_classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0.1, 0.8, 0.9, 0.7])
        self.assertIn("accuracy", metrics)
        self.assertIn("fpr", metrics)

    def test_threshold_profiling_and_stream_eval(self) -> None:
        normal_indices = [idx for idx in self.small_indices if int(self.dataset.labels[idx].item()) == 0]
        threshold_p, threshold_t = profile_thresholds(
            model=self.model,
            dataset=self.dataset,
            normal_indices=normal_indices,
            device=self.device,
            sigma_multiplier=3.0,
        )
        self.assertEqual(tuple(threshold_p.shape), (self.dataset.num_nodes,))
        self.assertEqual(tuple(threshold_t.shape), (self.dataset.num_nodes,))

        metrics = stream_evaluate(
            model=self.model,
            dataset=self.dataset,
            eval_indices=self.small_indices,
            eval_segments=[self.small_indices],
            threshold_p_tensor=threshold_p,
            threshold_t_tensor=threshold_t,
            lambda_gate=1.0,
            enable_local_update=False,
            decision_threshold=0.5,
            warmup_steps=4,
            alpha=0.1,
            device=self.device,
        )
        self.assertIn("pruning_ratio", metrics)
        self.assertIn("safe_skip_ratio", metrics)
        self.assertIn("local_update_ratio", metrics)
        self.assertIn("full_recompute_ratio", metrics)

    def test_throughput_measurement(self) -> None:
        normal_indices = [idx for idx in self.small_indices if int(self.dataset.labels[idx].item()) == 0]
        threshold_p, threshold_t = profile_thresholds(
            model=self.model,
            dataset=self.dataset,
            normal_indices=normal_indices,
            device=self.device,
            sigma_multiplier=3.0,
        )
        throughput = measure_pure_compute_throughput(
            model=self.model,
            dataset=self.dataset,
            eval_indices=self.small_indices,
            eval_segments=[self.small_indices],
            threshold_p_tensor=threshold_p,
            threshold_t_tensor=threshold_t,
            lambda_gate=1.0,
            enable_local_update=False,
            warmup_steps=4,
            alpha=0.1,
            device=self.device,
            frames_to_measure=16,
            warmup_frames=4,
        )
        self.assertIn("speedup", throughput)


class ValidationSelectionTests(unittest.TestCase):
    def test_validation_config_selection_uses_validation_metrics(self) -> None:
        rows = [
            {
                "calibration_mode": "uncalibrated",
                "sigma_multiplier": 3.0,
                "lambda_gate": 1.0,
                "decision_threshold": 0.5,
                "f1": 1.0,
                "auroc": 1.0,
                "recall": 1.0,
                "precision": 1.0,
                "fpr": 0.0,
                "pruning_ratio": 0.25,
                "speedup": 0.0,
            },
            {
                "calibration_mode": "uncalibrated",
                "sigma_multiplier": 8.0,
                "lambda_gate": 2.0,
                "decision_threshold": 0.5,
                "f1": 1.0,
                "auroc": 1.0,
                "recall": 1.0,
                "precision": 1.0,
                "fpr": 0.0,
                "pruning_ratio": 0.75,
                "speedup": 0.0,
            },
        ]
        selected = select_validation_configs_by_mode(rows)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["sigma_multiplier"], 8.0)
        self.assertEqual(selected[0]["lambda_gate"], 2.0)
        self.assertEqual(selected[0]["hyperparam_selection"], "validation_selected")

    def test_build_streaming_calibration_variants(self) -> None:
        stream_outputs = {
            "probs": [0.2, 0.8],
            "logit_margins": [-2.0, 2.0],
        }
        variants = build_streaming_calibration_variants(
            stream_outputs=stream_outputs,
            temperature_scaling_result={"temperature": 2.0},
            temperature_scaling_active=True,
        )
        self.assertEqual([variant["calibration_mode"] for variant in variants], ["uncalibrated", "temperature_scaled"])
        self.assertLess(variants[1]["probs"][0], 0.5)
        self.assertGreater(variants[1]["probs"][1], 0.5)

    def test_temperature_scaling_audit_includes_full_metrics(self) -> None:
        lines = build_temperature_scaling_audit(
            result={
                "enabled": False,
                "applied": False,
                "temperature": 1.0,
                "raw_nll": 0.1,
                "scaled_nll": 0.1,
                "raw_brier": 0.2,
                "scaled_brier": 0.2,
                "reason": "disabled",
            },
            raw_threshold_metrics={
                "best_threshold": 0.5,
                "accuracy": 0.9,
                "precision": 0.8,
                "recall": 0.7,
                "f1": 0.75,
                "auroc": 0.95,
                "fpr": 0.1,
            },
            scaled_threshold_metrics={
                "best_threshold": 0.6,
                "accuracy": 0.91,
                "precision": 0.81,
                "recall": 0.71,
                "f1": 0.76,
                "auroc": 0.96,
                "fpr": 0.09,
            },
        )
        joined = "\n".join(lines)
        self.assertIn("raw_accuracy=0.9000", joined)
        self.assertIn("raw_precision=0.8000", joined)
        self.assertIn("raw_recall=0.7000", joined)
        self.assertIn("scaled_accuracy=0.9100", joined)
        self.assertIn("scaled_precision=0.8100", joined)
        self.assertIn("scaled_recall=0.7100", joined)


if __name__ == "__main__":
    unittest.main()

