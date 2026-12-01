from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import Tensor
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset

from vehicular_ids.data.dataset import CarHackingCANDataset, CarHackingDatasetConfig, MergedCANDataset
from vehicular_ids.engines.inference import GatedInkStreamEngine
from vehicular_ids.models.model import DualStreamIDS, DualStreamIDSConfig
from vehicular_ids.utils.state_memory import NodeStateMemory


@dataclass
class MainConfig:
    data_dir: str = "data/car-hacking"
    split_mode: str = "chronological"
    attack_file: str = "DoS_dataset.csv"
    attack_files: Tuple[str, ...] = (
        "Fuzzy_dataset.csv",
        "RPM_dataset.csv",
        "gear_dataset.csv",
    )
    batch_size: int = 256
    epochs: int = 3
    learning_rate: float = 1e-3
    gradient_clip_norm: float = 0.0
    hidden_dim: int = 64
    cnn_channels: int = 16
    weight_decay: float = 1e-4
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    test_ratio: float = 0.2
    warmup_steps: int = 1000
    alpha: float = 0.1
    lambda_gate: float = 0.5
    lambda_gates: Tuple[float, ...] = ()
    enable_local_update: bool = False
    decision_threshold: float = 0.9
    scan_decision_thresholds: Tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9)
    val_decision_threshold: float = 0.5
    enable_temperature_scaling: bool = False
    temperature_max_iter: int = 50
    sigma_multiplier: float = 3.0
    sigma_multipliers: Tuple[float, ...] = ()
    stream_delta_t_mode: str = "online"
    throughput_frames: int = 2048
    throughput_warmup: int = 64
    num_workers: int = 0
    seed: int = 7
    seed_sweep: Tuple[int, ...] = ()
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 1e-4
    early_stopping_min_epochs: int = 0
    profiling_max_samples: int = 0
    train_max_samples: int = 0
    eval_max_samples: int = 0
    normal_test_samples: int = 5000
    training_mode: str = "target_node"
    split_gap_seconds: float = 0.0
    eval_only: bool = False
    attack_train_mode: str = "auto"
    checkpoint_selection_mode: str = "streaming"
    checkpoint_profiling_max_samples: int = 20000
    checkpoint_eval_max_samples: int = 20000
    max_validation_fpr: float = 0.05
    min_validation_recall: float = 0.5
    artifacts_dir: str = "artifacts"


@dataclass
class ExperimentDataBundle:
    train_dataset: CarHackingCANDataset
    val_dataset: CarHackingCANDataset
    test_dataset: CarHackingCANDataset
    profiling_dataset: CarHackingCANDataset
    train_indices: List[int]
    val_indices: List[int]
    test_indices: List[int]
    profiling_indices: List[int]
    train_segments: List[List[int]]
    val_segments: List[List[int]]
    test_segments: List[List[int]]
    audit_messages: List[str]


@dataclass
class TemporalSplitResult:
    train_indices: List[int]
    val_indices: List[int]
    test_indices: List[int]
    dropped_between_train_val: List[int]
    dropped_between_val_test: List[int]


@dataclass
class OnlineDeltaTState:
    last_timestamp: Tensor
    seen_mask: Tensor


class TeeStream:
    """
    把终端输出同时写到控制台与日志文件，方便长时间实验后回溯全过程。
    """

    def __init__(self, *streams: object) -> None:
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def build_preset_config(preset: str | None) -> MainConfig:
    if preset in {None, "base"}:
        return MainConfig()
    if preset == "strict_unified":
        return MainConfig(
            split_mode="unified_file_protocol",
            attack_files=(
                "DoS_dataset.csv",
                "Fuzzy_dataset.csv",
                "RPM_dataset.csv",
                "gear_dataset.csv",
            ),
            batch_size=512,
            epochs=30,
            learning_rate=1e-4,
            gradient_clip_norm=1.0,
            warmup_steps=1000,
            alpha=0.1,
            lambda_gate=0.5,
            enable_local_update=False,
            decision_threshold=0.9,
            scan_decision_thresholds=(0.5, 0.6, 0.7, 0.8, 0.9),
            val_decision_threshold=0.5,
            enable_temperature_scaling=False,
            temperature_max_iter=50,
            sigma_multiplier=3.0,
            throughput_frames=8192,
            throughput_warmup=512,
            num_workers=0,
            seed=7,
            seed_sweep=(),
            early_stopping_patience=6,
            early_stopping_min_delta=2e-4,
            early_stopping_min_epochs=8,
            profiling_max_samples=200000,
            train_max_samples=0,
            eval_max_samples=0,
            normal_test_samples=200000,
            training_mode="target_node",
            split_gap_seconds=128.0,
            eval_only=False,
            artifacts_dir="artifacts",
        )
    if preset == "stable_batch":
        return MainConfig(
            split_mode="batch_file_protocol",
            attack_files=(
                "DoS_dataset.csv",
                "Fuzzy_dataset.csv",
                "RPM_dataset.csv",
                "gear_dataset.csv",
            ),
            batch_size=512,
            epochs=30,
            learning_rate=1e-4,
            gradient_clip_norm=1.0,
            warmup_steps=1000,
            alpha=0.1,
            lambda_gate=0.5,
            enable_local_update=False,
            decision_threshold=0.9,
            scan_decision_thresholds=(0.5, 0.6, 0.7, 0.8, 0.9),
            val_decision_threshold=0.5,
            enable_temperature_scaling=False,
            temperature_max_iter=50,
            sigma_multiplier=3.0,
            throughput_frames=8192,
            throughput_warmup=512,
            num_workers=0,
            seed=7,
            seed_sweep=(),
            early_stopping_patience=6,
            early_stopping_min_delta=2e-4,
            early_stopping_min_epochs=8,
            profiling_max_samples=200000,
            train_max_samples=0,
            eval_max_samples=0,
            normal_test_samples=200000,
            training_mode="target_node",
            split_gap_seconds=0.0,
            eval_only=False,
            artifacts_dir="artifacts",
        )
    raise ValueError(f"Unknown preset: {preset}")


def parse_args() -> MainConfig:
    default_preset = "strict_unified"
    parser = argparse.ArgumentParser(description="DualStreamIDS training and GatedInkStream evaluation")
    parser.add_argument("--preset", choices=["base", "stable_batch", "strict_unified"], default=default_preset)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--split-mode",
        choices=["chronological", "file_protocol", "batch_file_protocol", "unified_file_protocol"],
        default=None,
    )
    parser.add_argument("--attack-file", default=None)
    parser.add_argument("--attack-files", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--gradient-clip-norm", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--cnn-channels", type=int, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--lambda-gate", type=float, default=None)
    parser.add_argument("--lambda-gates", nargs="+", type=float, default=None)
    parser.add_argument("--enable-local-update", action="store_true", default=None)
    parser.add_argument("--decision-threshold", type=float, default=None)
    parser.add_argument("--scan-decision-thresholds", nargs="+", type=float, default=None)
    parser.add_argument("--val-decision-threshold", type=float, default=None)
    parser.add_argument("--enable-temperature-scaling", action="store_true", default=None)
    parser.add_argument("--temperature-max-iter", type=int, default=None)
    parser.add_argument("--sigma-multiplier", type=float, default=None)
    parser.add_argument("--sigma-multipliers", nargs="+", type=float, default=None)
    parser.add_argument("--stream-delta-t-mode", choices=["online", "dataset"], default=None)
    parser.add_argument("--throughput-frames", type=int, default=None)
    parser.add_argument("--throughput-warmup", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seed-sweep", nargs="+", type=int, default=None)
    parser.add_argument("--early-stopping-patience", type=int, default=None)
    parser.add_argument("--early-stopping-min-delta", type=float, default=None)
    parser.add_argument("--early-stopping-min-epochs", type=int, default=None)
    parser.add_argument("--profiling-max-samples", type=int, default=None)
    parser.add_argument("--train-max-samples", type=int, default=None)
    parser.add_argument("--eval-max-samples", type=int, default=None)
    parser.add_argument("--normal-test-samples", type=int, default=None)
    parser.add_argument("--training-mode", choices=["target_node", "batch_graph"], default=None)
    parser.add_argument("--split-gap-seconds", type=float, default=None)
    parser.add_argument("--eval-only", action="store_true", default=None)
    parser.add_argument("--attack-train-mode", choices=["auto", "positive_only", "envelope_full"], default=None)
    parser.add_argument("--checkpoint-selection-mode", choices=["classification", "streaming"], default=None)
    parser.add_argument("--checkpoint-profiling-max-samples", type=int, default=None)
    parser.add_argument("--checkpoint-eval-max-samples", type=int, default=None)
    parser.add_argument("--max-validation-fpr", type=float, default=None)
    parser.add_argument("--min-validation-recall", type=float, default=None)
    parser.add_argument("--artifacts-dir", default=None)
    args = parser.parse_args()

    config = build_preset_config(args.preset)
    arg_overrides = {
        "data_dir": args.data_dir,
        "split_mode": args.split_mode,
        "attack_file": args.attack_file,
        "attack_files": tuple(args.attack_files) if args.attack_files is not None else None,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "gradient_clip_norm": args.gradient_clip_norm,
        "hidden_dim": args.hidden_dim,
        "cnn_channels": args.cnn_channels,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "alpha": args.alpha,
        "lambda_gate": args.lambda_gate,
        "lambda_gates": tuple(args.lambda_gates) if args.lambda_gates is not None else None,
        "enable_local_update": args.enable_local_update,
        "decision_threshold": args.decision_threshold,
        "scan_decision_thresholds": tuple(args.scan_decision_thresholds) if args.scan_decision_thresholds is not None else None,
        "val_decision_threshold": args.val_decision_threshold,
        "enable_temperature_scaling": args.enable_temperature_scaling,
        "temperature_max_iter": args.temperature_max_iter,
        "sigma_multiplier": args.sigma_multiplier,
        "sigma_multipliers": tuple(args.sigma_multipliers) if args.sigma_multipliers is not None else None,
        "stream_delta_t_mode": args.stream_delta_t_mode,
        "throughput_frames": args.throughput_frames,
        "throughput_warmup": args.throughput_warmup,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "seed_sweep": tuple(args.seed_sweep) if args.seed_sweep is not None else None,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "early_stopping_min_epochs": args.early_stopping_min_epochs,
        "profiling_max_samples": args.profiling_max_samples,
        "train_max_samples": args.train_max_samples,
        "eval_max_samples": args.eval_max_samples,
        "normal_test_samples": args.normal_test_samples,
        "training_mode": args.training_mode,
        "split_gap_seconds": args.split_gap_seconds,
        "eval_only": args.eval_only,
        "attack_train_mode": args.attack_train_mode,
        "checkpoint_selection_mode": args.checkpoint_selection_mode,
        "checkpoint_profiling_max_samples": args.checkpoint_profiling_max_samples,
        "checkpoint_eval_max_samples": args.checkpoint_eval_max_samples,
        "max_validation_fpr": args.max_validation_fpr,
        "min_validation_recall": args.min_validation_recall,
        "artifacts_dir": args.artifacts_dir,
    }
    merged = {**asdict(config)}
    for key, value in arg_overrides.items():
        if value is not None:
            merged[key] = value
    return MainConfig(**merged)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def build_dataset(data_dir: str) -> CarHackingCANDataset:
    path = Path(data_dir)
    if path.is_file():
        return CarHackingCANDataset(file_paths=[path])
    config = CarHackingDatasetConfig(root_dir=data_dir)
    return CarHackingCANDataset(config=config)


def prepare_experiment_data(config: MainConfig) -> ExperimentDataBundle:
    if config.split_mode == "chronological":
        dataset = build_dataset(config.data_dir)
        train_indices, val_indices, test_indices = split_indices(
            dataset_size=len(dataset),
            train_ratio=config.train_ratio,
            val_ratio=config.val_ratio,
            test_ratio=config.test_ratio,
        )

        train_indices = cap_indices(train_indices, config.train_max_samples)
        val_indices = cap_indices(val_indices, config.eval_max_samples)
        test_indices = cap_indices(test_indices, config.eval_max_samples)
        profiling_indices = [idx for idx in train_indices if int(dataset.labels[idx].item()) == 0]
        profiling_indices = cap_indices(profiling_indices, config.profiling_max_samples)
        audit_messages = build_chronological_split_audit(
            dataset=dataset,
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
            prefix="chronological",
        )

        return ExperimentDataBundle(
            train_dataset=dataset,
            val_dataset=dataset,
            test_dataset=dataset,
            profiling_dataset=dataset,
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
            profiling_indices=profiling_indices,
            train_segments=[list(train_indices)],
            val_segments=[list(val_indices)],
            test_segments=[list(test_indices)],
            audit_messages=audit_messages,
        )

    if config.split_mode == "unified_file_protocol":
        return prepare_unified_file_protocol_data(config)

    if config.split_mode == "batch_file_protocol":
        return prepare_file_protocol_data(config)

    return prepare_file_protocol_data(config)


def prepare_file_protocol_data(config: MainConfig) -> ExperimentDataBundle:
    root = Path(config.data_dir)
    if root.is_file():
        raise ValueError("file_protocol 模式要求 --data-dir 指向 car-hacking 目录，而不是单个文件。")

    normal_path = root / "normal_run_data.txt"
    attack_path = root / config.attack_file
    if not normal_path.exists():
        raise FileNotFoundError(f"未找到正常数据文件: {normal_path}")
    if not attack_path.exists():
        raise FileNotFoundError(f"未找到攻击数据文件: {attack_path}")

    merged_mapping_dataset = CarHackingCANDataset(file_paths=[normal_path, attack_path])
    id_mapping = merged_mapping_dataset.get_id_mapping()
    normal_dataset = CarHackingCANDataset(file_paths=[normal_path], id_to_node_idx=id_mapping)
    attack_dataset = CarHackingCANDataset(file_paths=[attack_path], id_to_node_idx=id_mapping)
    combined_dataset = MergedCANDataset([normal_dataset, attack_dataset])

    normal_train_segments, normal_val_segments, normal_test_segments = split_indices_within_timestamp_runs(
        dataset=normal_dataset,
        indices=list(range(len(normal_dataset))),
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
    )
    normal_train_indices = flatten_segments(normal_train_segments)
    normal_val_indices = flatten_segments(normal_val_segments)
    normal_test_indices = flatten_segments(normal_test_segments)
    normal_split = TemporalSplitResult(
        train_indices=normal_train_indices,
        val_indices=normal_val_indices,
        test_indices=normal_test_indices,
        dropped_between_train_val=[],
        dropped_between_val_test=[],
    )
    attack_positive_indices = [
        idx for idx in range(len(attack_dataset)) if int(attack_dataset.labels[idx].item()) == 1
    ]
    if not attack_positive_indices:
        raise ValueError(f"{config.attack_file} 中未找到 label=1 的攻击样本，无法构造 file_protocol 切分。")

    attack_envelope_indices = compute_attack_envelope_indices(attack_dataset)
    if not attack_envelope_indices:
        raise ValueError(f"{config.attack_file} has no attack envelope for file_protocol evaluation.")
    attack_train_mode = resolve_attack_train_mode(
        config.attack_file,
        getattr(config, "attack_train_mode", "auto"),
    )
    attack_train_source_indices = (
        attack_positive_indices if attack_train_mode == "positive_only" else attack_envelope_indices
    )
    attack_train_split = split_ordered_indices_with_gap(
        dataset=attack_dataset,
        indices=attack_train_source_indices,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        gap_seconds=config.split_gap_seconds,
    )
    attack_train_indices = attack_train_split.train_indices
    attack_eval_split = split_ordered_indices_with_gap(
        dataset=attack_dataset,
        indices=attack_envelope_indices,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        gap_seconds=config.split_gap_seconds,
    )
    attack_val_indices = attack_eval_split.val_indices
    attack_test_indices = attack_eval_split.test_indices

    """
    file_protocol 实验模式说明：
    - 训练集 / 验证集：同时使用正常流量与目标攻击流量
    - 阈值统计：只使用训练集中的正常流量
    - 测试集：使用正常测试段 + 攻击测试段

    这样做比简单时间切分更符合 IDS 评估直觉：
    - 监督分类器训练阶段必须看到正负两类
    - 阈值统计阶段再单独使用纯正常流量
    - 部署评估阶段同时暴露正常帧和攻击帧
    - 攻击文件中若混有正常标签帧，file_protocol 只抽取其中的攻击帧参与 train / val / test，
      从而避免“攻击文件尾段几乎全是正常帧”导致测试集没有攻击样本
    """
    normal_len = len(normal_dataset)
    combined_normal_train_segments = [[idx for idx in segment] for segment in normal_train_segments]
    combined_normal_val_segments = [[idx for idx in segment] for segment in normal_val_segments]
    combined_normal_test_segments = [[idx for idx in segment] for segment in normal_test_segments]
    combined_attack_train = [normal_len + idx for idx in attack_train_indices]
    combined_attack_val = [normal_len + idx for idx in attack_val_indices]
    combined_attack_test = [normal_len + idx for idx in attack_test_indices]

    train_normal_segments, train_attack_segment = cap_segment_collection_pair(
        normal_segments=combined_normal_train_segments,
        attack_indices=combined_attack_train,
        max_total=config.train_max_samples,
    )
    val_normal_segments, val_attack_segment = cap_segment_collection_pair(
        normal_segments=combined_normal_val_segments,
        attack_indices=combined_attack_val,
        max_total=config.eval_max_samples,
    )

    if config.normal_test_samples > 0:
        combined_normal_test_segments = cap_segments(
            combined_normal_test_segments,
            config.normal_test_samples,
        )
    test_normal_segments, test_attack_segment = cap_segment_collection_pair(
        normal_segments=combined_normal_test_segments,
        attack_indices=combined_attack_test,
        max_total=config.eval_max_samples,
    )
    train_indices = flatten_segments(train_normal_segments) + train_attack_segment
    val_indices = flatten_segments(val_normal_segments) + val_attack_segment
    test_indices = flatten_segments(test_normal_segments) + test_attack_segment

    ensure_binary_label_coverage(combined_dataset, train_indices, "file_protocol/train")
    ensure_binary_label_coverage(combined_dataset, val_indices, "file_protocol/val")
    ensure_binary_label_coverage(combined_dataset, test_indices, "file_protocol/test")

    profiling_indices = [idx for idx in normal_train_indices if int(normal_dataset.labels[idx].item()) == 0]
    profiling_indices = cap_indices(profiling_indices, config.profiling_max_samples)
    audit_messages = build_file_protocol_split_audit(
        normal_dataset=normal_dataset,
        attack_dataset=attack_dataset,
        normal_split=normal_split,
        attack_split=attack_eval_split,
        gap_seconds=config.split_gap_seconds,
    )
    audit_messages.append(
        f"- attack_train_mode={attack_train_mode}; training uses "
        f"{'label=1 attack frames only' if attack_train_mode == 'positive_only' else 'full attack-envelope traffic'}."
    )

    return ExperimentDataBundle(
        train_dataset=combined_dataset,
        val_dataset=combined_dataset,
        test_dataset=combined_dataset,
        profiling_dataset=normal_dataset,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        profiling_indices=profiling_indices,
        train_segments=[*train_normal_segments, train_attack_segment],
        val_segments=[*val_normal_segments, val_attack_segment],
        test_segments=[*test_normal_segments, test_attack_segment],
        audit_messages=audit_messages,
    )


def prepare_unified_file_protocol_data(config: MainConfig) -> ExperimentDataBundle:
    root = Path(config.data_dir)
    if root.is_file():
        raise ValueError("unified_file_protocol requires --data-dir to point to the car-hacking directory.")

    normal_path = root / "normal_run_data.txt"
    if not normal_path.exists():
        raise FileNotFoundError(f"Normal data file not found: {normal_path}")

    attack_paths = [root / attack_file for attack_file in config.attack_files]
    missing_attack_paths = [path for path in attack_paths if not path.exists()]
    if missing_attack_paths:
        missing_preview = ", ".join(str(path) for path in missing_attack_paths[:3])
        raise FileNotFoundError(f"Some attack data files were not found: {missing_preview}")

    merged_mapping_dataset = CarHackingCANDataset(file_paths=[normal_path, *attack_paths])
    id_mapping = merged_mapping_dataset.get_id_mapping()
    normal_dataset = CarHackingCANDataset(file_paths=[normal_path], id_to_node_idx=id_mapping)
    attack_datasets = [
        CarHackingCANDataset(file_paths=[attack_path], id_to_node_idx=id_mapping)
        for attack_path in attack_paths
    ]
    combined_dataset = MergedCANDataset([normal_dataset, *attack_datasets])

    normal_split, normal_effective_gap, normal_gap_messages = split_ordered_indices_with_gap_fallback(
        dataset=normal_dataset,
        indices=list(range(len(normal_dataset))),
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        gap_seconds=config.split_gap_seconds,
        split_name="normal",
    )

    dataset_lengths = [len(normal_dataset), *[len(dataset) for dataset in attack_datasets]]
    offsets: List[int] = []
    running_offset = 0
    for dataset_length in dataset_lengths:
        offsets.append(running_offset)
        running_offset += dataset_length

    train_segments: List[List[int]] = []
    val_segments: List[List[int]] = []
    test_segments: List[List[int]] = []

    combined_normal_train = [offsets[0] + idx for idx in normal_split.train_indices]
    combined_normal_val = [offsets[0] + idx for idx in normal_split.val_indices]
    combined_normal_test = [offsets[0] + idx for idx in normal_split.test_indices]

    if config.normal_test_samples > 0:
        combined_normal_test = combined_normal_test[: config.normal_test_samples]

    train_segments.append(combined_normal_train)
    val_segments.append(combined_normal_val)
    test_segments.append(combined_normal_test)

    attack_split_records: List[Tuple[str, CarHackingCANDataset, TemporalSplitResult]] = []
    for attack_file, attack_dataset, offset in zip(config.attack_files, attack_datasets, offsets[1:]):
        attack_positive_indices = [
            idx for idx in range(len(attack_dataset)) if int(attack_dataset.labels[idx].item()) == 1
        ]
        if not attack_positive_indices:
            raise ValueError(f"{attack_file} contains no label=1 attack samples for unified_file_protocol.")

        split_result, _, attack_gap_messages = split_ordered_indices_with_gap_fallback(
            dataset=attack_dataset,
            indices=attack_positive_indices,
            train_ratio=config.train_ratio,
            val_ratio=config.val_ratio,
            test_ratio=config.test_ratio,
            gap_seconds=config.split_gap_seconds,
            split_name=Path(attack_file).name,
        )
        normal_gap_messages.extend(attack_gap_messages)
        train_segments.append([offset + idx for idx in split_result.train_indices])
        val_segments.append([offset + idx for idx in split_result.val_indices])
        test_segments.append([offset + idx for idx in split_result.test_indices])
        attack_split_records.append((attack_file, attack_dataset, split_result))

    train_segments = cap_segments(train_segments, config.train_max_samples)
    val_segments = cap_segments(val_segments, config.eval_max_samples)
    test_segments = cap_segments(test_segments, config.eval_max_samples)

    train_indices = [index for segment in train_segments for index in segment]
    val_indices = [index for segment in val_segments for index in segment]
    test_indices = [index for segment in test_segments for index in segment]

    ensure_binary_label_coverage(combined_dataset, train_indices, "unified/train")
    ensure_binary_label_coverage(combined_dataset, val_indices, "unified/val")
    ensure_binary_label_coverage(combined_dataset, test_indices, "unified/test")

    profiling_indices = cap_indices(normal_split.train_indices, config.profiling_max_samples)
    audit_messages = build_unified_file_protocol_split_audit(
        normal_dataset=normal_dataset,
        normal_split=normal_split,
        attack_splits=attack_split_records,
        gap_seconds=normal_effective_gap,
    )
    audit_messages.extend(normal_gap_messages)

    return ExperimentDataBundle(
        train_dataset=combined_dataset,
        val_dataset=combined_dataset,
        test_dataset=combined_dataset,
        profiling_dataset=normal_dataset,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        profiling_indices=profiling_indices,
        train_segments=[segment for segment in train_segments if segment],
        val_segments=[segment for segment in val_segments if segment],
        test_segments=[segment for segment in test_segments if segment],
        audit_messages=audit_messages,
    )


def split_indices(
    dataset_size: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[List[int], List[int], List[int]]:
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("train/val/test ratio 之和必须为 1.0。")

    train_end = int(dataset_size * train_ratio)
    val_end = train_end + int(dataset_size * val_ratio)
    indices = list(range(dataset_size))
    return indices[:train_end], indices[train_end:val_end], indices[val_end:]


def split_ordered_indices(
    indices: Sequence[int],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[List[int], List[int], List[int]]:
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("train/val/test ratio 之和必须为 1.0。")

    ordered = list(indices)
    train_end = int(len(ordered) * train_ratio)
    val_end = train_end + int(len(ordered) * val_ratio)
    return ordered[:train_end], ordered[train_end:val_end], ordered[val_end:]


def _timestamp_at(dataset: CarHackingCANDataset, index: int) -> float:
    return float(dataset.timestamps[index].item())


def _advance_split_start_for_gap(
    dataset: CarHackingCANDataset,
    ordered_indices: Sequence[int],
    start_position: int,
    left_indices: Sequence[int],
    gap_seconds: float,
) -> int:
    if not left_indices or gap_seconds <= 0.0:
        return start_position

    min_allowed_timestamp = _timestamp_at(dataset, left_indices[-1]) + float(gap_seconds)
    position = start_position
    while position < len(ordered_indices) and _timestamp_at(dataset, ordered_indices[position]) <= min_allowed_timestamp:
        position += 1
    return position


def split_ordered_indices_with_gap(
    dataset: CarHackingCANDataset,
    indices: Sequence[int],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    gap_seconds: float,
) -> TemporalSplitResult:
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("train/val/test ratio sum must be 1.0.")

    ordered = list(indices)
    if not ordered:
        return TemporalSplitResult([], [], [], [], [])

    raw_train_end = int(len(ordered) * train_ratio)
    raw_val_count = int(len(ordered) * val_ratio)

    train_indices = ordered[:raw_train_end]

    val_start = _advance_split_start_for_gap(
        dataset=dataset,
        ordered_indices=ordered,
        start_position=raw_train_end,
        left_indices=train_indices,
        gap_seconds=gap_seconds,
    )
    dropped_between_train_val = ordered[raw_train_end:val_start]

    raw_val_end = min(val_start + raw_val_count, len(ordered))
    val_indices = ordered[val_start:raw_val_end]

    test_start = _advance_split_start_for_gap(
        dataset=dataset,
        ordered_indices=ordered,
        start_position=raw_val_end,
        left_indices=val_indices,
        gap_seconds=gap_seconds,
    )
    dropped_between_val_test = ordered[raw_val_end:test_start]
    test_indices = ordered[test_start:]

    return TemporalSplitResult(
        train_indices=list(train_indices),
        val_indices=list(val_indices),
        test_indices=list(test_indices),
        dropped_between_train_val=list(dropped_between_train_val),
        dropped_between_val_test=list(dropped_between_val_test),
    )


def split_ordered_indices_with_gap_fallback(
    dataset: CarHackingCANDataset,
    indices: Sequence[int],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    gap_seconds: float,
    split_name: str,
) -> Tuple[TemporalSplitResult, float, List[str]]:
    split_result = split_ordered_indices_with_gap(
        dataset=dataset,
        indices=indices,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        gap_seconds=gap_seconds,
    )
    audit_messages: List[str] = []
    effective_gap = float(gap_seconds)

    if effective_gap > 0.0 and (not split_result.val_indices or not split_result.test_indices):
        fallback_result = split_ordered_indices_with_gap(
            dataset=dataset,
            indices=indices,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            gap_seconds=0.0,
        )
        if fallback_result.val_indices and fallback_result.test_indices:
            audit_messages.append(
                f"- {split_name}: requested gap={effective_gap:.6f} left val/test empty; fallback to gap=0.000000."
            )
            split_result = fallback_result
            effective_gap = 0.0

    return split_result, effective_gap, audit_messages


def split_indices_within_timestamp_runs(
    dataset: CarHackingCANDataset,
    indices: Sequence[int],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[List[List[int]], List[List[int]], List[List[int]]]:
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("train/val/test ratio sum must be 1.0.")

    ordered = list(indices)
    if not ordered:
        return [], [], []

    train_segments: List[List[int]] = []
    val_segments: List[List[int]] = []
    test_segments: List[List[int]] = []

    run_start = 0
    while run_start < len(ordered):
        run_end = run_start + 1
        run_timestamp = _timestamp_at(dataset, ordered[run_start])
        while run_end < len(ordered) and _timestamp_at(dataset, ordered[run_end]) == run_timestamp:
            run_end += 1

        run_indices = ordered[run_start:run_end]
        run_train_end = int(len(run_indices) * train_ratio)
        run_val_end = run_train_end + int(len(run_indices) * val_ratio)
        train_segment = run_indices[:run_train_end]
        val_segment = run_indices[run_train_end:run_val_end]
        test_segment = run_indices[run_val_end:]
        if train_segment:
            train_segments.append(train_segment)
        if val_segment:
            val_segments.append(val_segment)
        if test_segment:
            test_segments.append(test_segment)
        run_start = run_end

    return train_segments, val_segments, test_segments


def compute_attack_envelope_indices(dataset: CarHackingCANDataset) -> List[int]:
    positive_indices = [idx for idx in range(len(dataset)) if int(dataset.labels[idx].item()) == 1]
    if not positive_indices:
        return []

    start_index = positive_indices[0]
    end_index = positive_indices[-1]
    start_timestamp = _timestamp_at(dataset, start_index)
    end_timestamp = _timestamp_at(dataset, end_index)
    envelope = [
        idx
        for idx in range(len(dataset))
        if start_timestamp <= _timestamp_at(dataset, idx) <= end_timestamp
    ]
    return envelope


def resolve_attack_train_mode(attack_file: str, configured_mode: str) -> str:
    if configured_mode in {"positive_only", "envelope_full"}:
        return configured_mode
    if configured_mode != "auto":
        raise ValueError(f"Unsupported attack_train_mode: {configured_mode}")

    attack_name = Path(attack_file).name.lower()
    if attack_name in {"fuzzy_dataset.csv", "rpm_dataset.csv"}:
        return "envelope_full"
    return "positive_only"


def cap_segment_collection_pair(
    normal_segments: Sequence[Sequence[int]],
    attack_indices: Sequence[int],
    max_total: int,
) -> Tuple[List[List[int]], List[int]]:
    flat_normal_indices = flatten_segments(normal_segments)
    kept_normal_indices, kept_attack_indices = cap_segment_pair(
        normal_indices=flat_normal_indices,
        attack_indices=attack_indices,
        max_total=max_total,
    )
    capped_normal_segments = cap_segments(normal_segments, len(kept_normal_indices))
    return [segment for segment in capped_normal_segments if segment], kept_attack_indices


def count_binary_labels(
    dataset: CarHackingCANDataset | MergedCANDataset,
    indices: Sequence[int],
) -> Dict[int, int]:
    counts = {0: 0, 1: 0}
    for index in indices:
        label = int(dataset.labels[index].item())
        counts[1 if label == 1 else 0] += 1
    return counts


def ensure_binary_label_coverage(
    dataset: CarHackingCANDataset | MergedCANDataset,
    indices: Sequence[int],
    split_name: str,
) -> None:
    counts = count_binary_labels(dataset=dataset, indices=indices)
    if counts[0] == 0 or counts[1] == 0:
        raise ValueError(
            f"{split_name} must contain both normal and attack samples, "
            f"got normal={counts[0]}, attack={counts[1]}."
        )


def cap_indices(indices: Sequence[int], max_samples: int) -> List[int]:
    if max_samples <= 0 or len(indices) <= max_samples:
        return list(indices)
    return list(indices[:max_samples])


def cap_mixed_indices(
    normal_indices: Sequence[int],
    attack_indices: Sequence[int],
    max_total: int,
) -> List[int]:
    kept_normal, kept_attack = cap_segment_pair(
        normal_indices=normal_indices,
        attack_indices=attack_indices,
        max_total=max_total,
    )
    return kept_normal + kept_attack


def cap_segment_pair(
    normal_indices: Sequence[int],
    attack_indices: Sequence[int],
    max_total: int,
) -> Tuple[List[int], List[int]]:
    if max_total <= 0:
        return list(normal_indices), list(attack_indices)

    total = len(normal_indices) + len(attack_indices)
    if total <= max_total:
        return list(normal_indices), list(attack_indices)

    if total == 0:
        return [], []

    normal_quota = int(round(max_total * len(normal_indices) / total))
    attack_quota = max_total - normal_quota

    normal_quota = min(normal_quota, len(normal_indices))
    attack_quota = min(attack_quota, len(attack_indices))

    # 若一侧未用满，把剩余配额补给另一侧。
    used = normal_quota + attack_quota
    remaining = max_total - used
    if remaining > 0:
        normal_extra = min(remaining, len(normal_indices) - normal_quota)
        normal_quota += normal_extra
        remaining -= normal_extra
    if remaining > 0:
        attack_extra = min(remaining, len(attack_indices) - attack_quota)
        attack_quota += attack_extra

    return list(normal_indices[:normal_quota]), list(attack_indices[:attack_quota])


def cap_segments(
    segments: Sequence[Sequence[int]],
    max_total: int,
) -> List[List[int]]:
    if max_total <= 0:
        return [list(segment) for segment in segments]

    remaining = max_total
    capped_segments: List[List[int]] = []
    for segment in segments:
        if remaining <= 0:
            capped_segments.append([])
            continue
        kept_segment = list(segment[:remaining])
        capped_segments.append(kept_segment)
        remaining -= len(kept_segment)
    return capped_segments


def cap_segments_proportionally(
    segments: Sequence[Sequence[int]],
    max_total: int,
) -> List[List[int]]:
    normalized = [list(segment) for segment in segments]
    if max_total <= 0:
        return normalized

    nonempty_positions = [idx for idx, segment in enumerate(normalized) if segment]
    if not nonempty_positions:
        return normalized

    total = sum(len(normalized[idx]) for idx in nonempty_positions)
    if total <= max_total:
        return normalized

    quotas = [0] * len(normalized)
    fractional: List[Tuple[float, int]] = []
    used = 0
    for idx in nonempty_positions:
        exact = max_total * len(normalized[idx]) / total
        quota = min(len(normalized[idx]), int(math.floor(exact)))
        if quota == 0:
            quota = 1
        quotas[idx] = quota
        used += quota
        fractional.append((exact - math.floor(exact), idx))

    while used > max_total:
        reducible = [idx for idx in nonempty_positions if quotas[idx] > 1]
        if not reducible:
            break
        idx = max(reducible, key=lambda pos: quotas[pos])
        quotas[idx] -= 1
        used -= 1

    if used < max_total:
        fractional.sort(reverse=True)
        for _, idx in fractional:
            if used >= max_total:
                break
            if quotas[idx] < len(normalized[idx]):
                quotas[idx] += 1
                used += 1

    return [segment[: quotas[idx]] if quotas[idx] > 0 else [] for idx, segment in enumerate(normalized)]


def flatten_segments(segments: Sequence[Sequence[int]]) -> List[int]:
    return [index for segment in segments for index in segment]


def build_unified_eval_specs(
    config: MainConfig,
    data_bundle: ExperimentDataBundle,
    split_name: str,
) -> List[Dict[str, object]]:
    if split_name == "val":
        base_segments = [list(segment) for segment in data_bundle.val_segments if segment]
        base_indices = list(data_bundle.val_indices)
    elif split_name == "test":
        base_segments = [list(segment) for segment in data_bundle.test_segments if segment]
        base_indices = list(data_bundle.test_indices)
    else:
        raise ValueError(f"Unsupported split_name: {split_name}")

    if config.split_mode != "unified_file_protocol":
        attack_label = config.attack_file if config.split_mode == "file_protocol" else combined_attack_label(config)
        return [
            {
                "attack_file": attack_label,
                "eval_indices": base_indices,
                "eval_segments": base_segments,
            }
        ]

    if len(base_segments) < 1 + len(config.attack_files):
        raise ValueError(
            f"unified_file_protocol expects at least {1 + len(config.attack_files)} non-empty segments for {split_name}, "
            f"got {len(base_segments)}."
        )

    specs: List[Dict[str, object]] = [
        {
            "attack_file": combined_attack_label(config),
            "eval_indices": base_indices,
            "eval_segments": base_segments,
        }
    ]
    normal_segment = list(base_segments[0])
    for attack_file, attack_segment in zip(config.attack_files, base_segments[1:]):
        paired_segments = [normal_segment, list(attack_segment)]
        specs.append(
            {
                "attack_file": attack_file,
                "eval_indices": flatten_segments(paired_segments),
                "eval_segments": paired_segments,
            }
        )
    return specs


def build_feature_leakage_audit() -> List[str]:
    """
    数据穿越审计 1：特征缩放 / 归一化。

    当前实现没有在全量数据上拟合任何 scaler：
    - payload 直接做固定比例缩放 x / 255.0，这是字节值到 [0, 1] 的确定性映射
    - delta_t 保持原始数值，仅在离线 profiling 阶段统计正常训练流量的波动阈值

    因此这里不存在“先看完整个 CSV，再拟合 MinMax/StandardScaler”的泄露路径。
    """
    return [
        "Feature Leakage Audit:",
        "- payload_raw 使用固定规则 value / 255.0 做字节归一化，不依赖 train/val/test 的统计量。",
        "- delta_t 当前未做 StandardScaler / MinMaxScaler 标准化，模型直接使用原始时间间隔数值。",
        "- threshold profiling 只基于 profiling_normal（训练阶段正常流量）统计，不读取 val/test 的分布信息。",
    ]


def _format_scalar_stats(name: str, values: Sequence[float]) -> str:
    if not values:
        return f"- {name}: empty"

    value_tensor = torch.tensor(list(values), dtype=torch.float32)
    quantiles = torch.quantile(value_tensor, torch.tensor([0.1, 0.5, 0.9, 0.99], dtype=torch.float32))
    return (
        f"- {name}: count={len(values)} "
        f"min={value_tensor.min().item():.6f} "
        f"p10={quantiles[0].item():.6f} "
        f"p50={quantiles[1].item():.6f} "
        f"p90={quantiles[2].item():.6f} "
        f"p99={quantiles[3].item():.6f} "
        f"max={value_tensor.max().item():.6f} "
        f"mean={value_tensor.mean().item():.6f}"
    )


def _format_prob_stats_for_subset(name: str, probs: Sequence[float]) -> str:
    return _format_scalar_stats(name=name, values=probs)


def probability_threshold_to_logit_margin(threshold: float) -> float:
    if threshold <= 0.0:
        return float("-inf")
    if threshold >= 1.0:
        return float("inf")
    return math.log(threshold / (1.0 - threshold))


def probability_threshold_to_logit_margin_tensor(
    threshold: float,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> Tensor:
    if threshold <= 0.0:
        return torch.tensor(float("-inf"), dtype=dtype, device=device)
    if threshold >= 1.0:
        return torch.tensor(float("inf"), dtype=dtype, device=device)
    threshold_tensor = torch.tensor(float(threshold), dtype=dtype, device=device)
    return torch.logit(threshold_tensor)


def build_probability_audit(
    labels: Sequence[int],
    probs: Sequence[float],
    threshold: float,
    title: str,
) -> List[str]:
    normal_probs = [prob for label, prob in zip(labels, probs) if int(label) == 0]
    attack_probs = [prob for label, prob in zip(labels, probs) if int(label) == 1]
    pred_positive_ratio = sum(int(prob >= threshold) for prob in probs) / max(len(probs), 1)
    lines = [
        title,
        f"- decision_threshold={threshold:.6f}, predicted_positive_ratio={pred_positive_ratio:.4f}",
        _format_prob_stats_for_subset("all_probs", probs),
        _format_prob_stats_for_subset("normal_probs", normal_probs),
        _format_prob_stats_for_subset("attack_probs", attack_probs),
    ]
    return lines


def build_logit_margin_audit(
    labels: Sequence[int],
    logit_margins: Sequence[float],
    probability_threshold: float,
    title: str,
) -> List[str]:
    margin_tensor = torch.tensor(list(logit_margins), dtype=torch.float32)
    reconstructed_prob_tensor = torch.sigmoid(margin_tensor)
    probability_threshold_tensor = torch.tensor(
        float(probability_threshold),
        dtype=reconstructed_prob_tensor.dtype,
        device=reconstructed_prob_tensor.device,
    )
    normal_margins = [margin for label, margin in zip(labels, logit_margins) if int(label) == 0]
    attack_margins = [margin for label, margin in zip(labels, logit_margins) if int(label) == 1]
    margin_threshold_tensor = probability_threshold_to_logit_margin_tensor(
        probability_threshold,
        dtype=margin_tensor.dtype,
        device=margin_tensor.device,
    )
    margin_threshold = float(margin_threshold_tensor.item())
    margin_threshold_float64 = probability_threshold_to_logit_margin(probability_threshold)
    sigmoid_threshold_preds = (reconstructed_prob_tensor >= probability_threshold_tensor).to(torch.int32)
    direct_logit_threshold_preds = (margin_tensor >= margin_threshold_tensor).to(torch.int32)
    total = max(margin_tensor.numel(), 1)
    pred_positive_ratio = float(sigmoid_threshold_preds.float().mean().item()) if margin_tensor.numel() > 0 else 0.0
    direct_logit_positive_ratio = (
        float(direct_logit_threshold_preds.float().mean().item()) if margin_tensor.numel() > 0 else 0.0
    )
    direct_logit_mismatch = int((sigmoid_threshold_preds != direct_logit_threshold_preds).sum().item())
    mean_margin_gap = (
        (sum(attack_margins) / len(attack_margins)) - (sum(normal_margins) / len(normal_margins))
        if normal_margins and attack_margins
        else float("nan")
    )
    lines = [
        title,
        f"- decision_threshold={probability_threshold:.6f}, "
        f"logit_margin_threshold={margin_threshold:.6f}, "
        f"predicted_positive_ratio={pred_positive_ratio:.4f}",
        f"- logit_threshold_precision_delta_vs_float64={margin_threshold - margin_threshold_float64:.9e}",
        f"- direct_logit_threshold_positive_ratio={direct_logit_positive_ratio:.4f}, "
        f"sigmoid_vs_direct_logit_threshold_mismatch={direct_logit_mismatch}/{total} "
        f"({direct_logit_mismatch / total:.6f})",
        _format_scalar_stats("all_logit_margins", logit_margins),
        _format_scalar_stats("normal_logit_margins", normal_margins),
        _format_scalar_stats("attack_logit_margins", attack_margins),
    ]
    if not math.isnan(mean_margin_gap):
        lines.append(f"- mean_margin_gap_attack_minus_normal={mean_margin_gap:.6f}")
    return lines


def build_probability_margin_consistency_audit(
    probs: Sequence[float],
    logit_margins: Sequence[float],
    probability_threshold: float,
    title: str,
) -> List[str]:
    if len(probs) != len(logit_margins):
        return [
            title,
            f"- length_mismatch: probs={len(probs)} logit_margins={len(logit_margins)}",
        ]

    if not probs:
        return [title, "- empty"]

    prob_tensor = torch.tensor(list(probs), dtype=torch.float32)
    margin_tensor = torch.tensor(list(logit_margins), dtype=torch.float32)
    reconstructed_prob_tensor = torch.sigmoid(margin_tensor)
    probability_threshold_tensor = torch.tensor(
        float(probability_threshold),
        dtype=prob_tensor.dtype,
        device=prob_tensor.device,
    )
    margin_threshold_tensor = probability_threshold_to_logit_margin_tensor(
        probability_threshold,
        dtype=margin_tensor.dtype,
        device=margin_tensor.device,
    )
    margin_threshold = float(margin_threshold_tensor.item())
    margin_threshold_float64 = probability_threshold_to_logit_margin(probability_threshold)

    prob_preds = (prob_tensor >= probability_threshold_tensor).to(torch.int32)
    reconstructed_prob_preds = (reconstructed_prob_tensor >= probability_threshold_tensor).to(torch.int32)
    margin_probability_preds = reconstructed_prob_preds
    direct_logit_threshold_preds = (margin_tensor >= margin_threshold_tensor).to(torch.int32)

    abs_diff_tensor = (prob_tensor - reconstructed_prob_tensor).abs()
    prob_vs_reconstructed_mismatch = int((prob_preds != reconstructed_prob_preds).sum().item())
    prob_vs_margin_mismatch = int((prob_preds != margin_probability_preds).sum().item())
    prob_vs_direct_logit_threshold_mismatch = int((prob_preds != direct_logit_threshold_preds).sum().item())
    reconstructed_vs_direct_logit_threshold_mismatch = int(
        (reconstructed_prob_preds != direct_logit_threshold_preds).sum().item()
    )
    total = max(prob_tensor.numel(), 1)

    worst_index = int(torch.argmax(abs_diff_tensor).item())
    worst_prob = float(prob_tensor[worst_index].item())
    worst_reconstructed_prob = float(reconstructed_prob_tensor[worst_index].item())
    worst_margin = float(margin_tensor[worst_index].item())

    lines = [
        title,
        f"- decision_threshold={probability_threshold:.6f}, logit_margin_threshold={margin_threshold:.6f}",
        f"- aligned_probability_threshold={float(probability_threshold_tensor.item()):.9f}, "
        f"logit_threshold_precision_delta_vs_float64={margin_threshold - margin_threshold_float64:.9e}",
        f"- prob_positive_ratio={float(prob_preds.float().mean().item()):.4f}, "
        f"reconstructed_prob_positive_ratio={float(reconstructed_prob_preds.float().mean().item()):.4f}, "
        f"margin_probability_positive_ratio={float(margin_probability_preds.float().mean().item()):.4f}",
        f"- prob_vs_reconstructed_pred_mismatch={prob_vs_reconstructed_mismatch}/{total} "
        f"({prob_vs_reconstructed_mismatch / total:.6f})",
        f"- prob_vs_margin_probability_pred_mismatch={prob_vs_margin_mismatch}/{total} "
        f"({prob_vs_margin_mismatch / total:.6f})",
        f"- direct_logit_threshold_positive_ratio={float(direct_logit_threshold_preds.float().mean().item()):.4f}",
        f"- prob_vs_direct_logit_threshold_pred_mismatch={prob_vs_direct_logit_threshold_mismatch}/{total} "
        f"({prob_vs_direct_logit_threshold_mismatch / total:.6f})",
        f"- reconstructed_vs_direct_logit_threshold_pred_mismatch="
        f"{reconstructed_vs_direct_logit_threshold_mismatch}/{total} "
        f"({reconstructed_vs_direct_logit_threshold_mismatch / total:.6f})",
        _format_scalar_stats("abs_diff_prob_vs_sigmoid_margin", abs_diff_tensor.tolist()),
        (
            f"- worst_abs_diff_case: idx={worst_index} "
            f"prob={worst_prob:.9f} "
            f"sigmoid_margin={worst_reconstructed_prob:.9f} "
            f"logit_margin={worst_margin:.9f}"
        ),
    ]
    return lines


def build_delta_t_alignment_audit(
    dataset: CarHackingCANDataset | MergedCANDataset,
    segments: Sequence[Sequence[int]],
    stream_delta_t_mode: str,
    sample_limit_per_segment: int = 2000,
) -> List[str]:
    if stream_delta_t_mode == "online":
        mode_note = (
            "- 当前 streaming evaluation 使用在线重算 delta_t；mismatch 仅表示 dataset 预计算值与分段在线值不同。"
        )
    else:
        mode_note = (
            "- 当前 streaming evaluation 使用 dataset 预计算 delta_t_override；mismatch 会直接进入流式评估。"
        )
    lines = [
        "Delta-T Alignment Audit (native online recompute vs dataset delta_t):",
        "- audit compares native online delta_t against dataset precomputed delta_t.",
        f"- stream_delta_t_mode={stream_delta_t_mode}",
        mode_note,
    ]
    if not segments:
        return lines + ["- no segments provided"]

    total_checked = 0
    mismatch_count = 0
    max_abs_error = 0.0
    worst_case: str | None = None

    for segment_idx, segment in enumerate(segments):
        if not segment:
            lines.append(f"- segment[{segment_idx}]: empty")
            continue

        last_timestamp_by_node: Dict[int, float] = {}
        checked_in_segment = 0
        segment_max_error = 0.0

        for index in segment[:sample_limit_per_segment]:
            sample = dataset[index]
            node_idx = int(sample["node_idx"])
            current_timestamp = float(sample["timestamp"].view(-1)[0].item())
            offline_delta_t = float(sample["delta_t"].view(-1)[0].item())
            online_delta_t = abs(current_timestamp - last_timestamp_by_node[node_idx]) if node_idx in last_timestamp_by_node else 0.0
            abs_error = abs(offline_delta_t - online_delta_t)

            total_checked += 1
            checked_in_segment += 1
            segment_max_error = max(segment_max_error, abs_error)
            if abs_error > max_abs_error:
                max_abs_error = abs_error
                worst_case = (
                    f"segment={segment_idx} idx={index} node_idx={node_idx} "
                    f"offline_delta_t={offline_delta_t:.6f} online_delta_t={online_delta_t:.6f} "
                    f"timestamp={current_timestamp:.6f}"
                )
            if abs_error > 1e-6:
                mismatch_count += 1

            last_timestamp_by_node[node_idx] = current_timestamp

        lines.append(
            f"- segment[{segment_idx}]: checked={checked_in_segment} "
            f"max_abs_error={segment_max_error:.6f}"
        )

    lines.append(
        f"- overall: checked={total_checked} mismatches_gt_1e-6={mismatch_count} "
        f"max_abs_error={max_abs_error:.6f}"
    )
    if worst_case is not None:
        lines.append(f"- worst_case: {worst_case}")
    return lines


def _format_time_boundary(dataset: CarHackingCANDataset, indices: Sequence[int], split_name: str) -> str:
    if not indices:
        return f"{split_name}: empty"

    first_index = indices[0]
    last_index = indices[-1]
    first_ts = float(dataset.timestamps[first_index].item())
    last_ts = float(dataset.timestamps[last_index].item())
    return (
        f"{split_name}: count={len(indices)}, "
        f"first_idx={first_index}, first_ts={first_ts:.6f}, "
        f"last_idx={last_index}, last_ts={last_ts:.6f}"
    )


def _format_temporal_relation(
    dataset: CarHackingCANDataset,
    left_indices: Sequence[int],
    right_indices: Sequence[int],
    relation_name: str,
    gap_seconds: float = 0.0,
) -> str:
    if not left_indices or not right_indices:
        return f"{relation_name}: skipped because one split is empty"

    left_last_ts = float(dataset.timestamps[left_indices[-1]].item())
    right_first_ts = float(dataset.timestamps[right_indices[0]].item())
    required_right_ts = left_last_ts + max(float(gap_seconds), 0.0)
    is_clean = right_first_ts > required_right_ts
    return (
        f"{relation_name}: left_last_ts={left_last_ts:.6f}, "
        f"right_first_ts={right_first_ts:.6f}, "
        f"required_min_right_ts={required_right_ts:.6f}, "
        f"clean={is_clean}"
    )


def build_chronological_split_audit(
    dataset: CarHackingCANDataset,
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    test_indices: Sequence[int],
    prefix: str,
) -> List[str]:
    return [
        "Temporal Split Audit:",
        f"- {prefix} dataset is sorted by timestamp before index splitting.",
        f"- {_format_time_boundary(dataset, train_indices, f'{prefix}/train')}",
        f"- {_format_time_boundary(dataset, val_indices, f'{prefix}/val')}",
        f"- {_format_time_boundary(dataset, test_indices, f'{prefix}/test')}",
        f"- {_format_temporal_relation(dataset, train_indices, val_indices, f'{prefix} train->val')}",
        f"- {_format_temporal_relation(dataset, val_indices, test_indices, f'{prefix} val->test')}",
    ]


def _format_dropped_gap_window(
    dataset: CarHackingCANDataset,
    dropped_indices: Sequence[int],
    name: str,
) -> str:
    if not dropped_indices:
        return f"{name}: dropped_count=0"

    first_ts = float(dataset.timestamps[dropped_indices[0]].item())
    last_ts = float(dataset.timestamps[dropped_indices[-1]].item())
    return (
        f"{name}: dropped_count={len(dropped_indices)}, "
        f"first_idx={dropped_indices[0]}, first_ts={first_ts:.6f}, "
        f"last_idx={dropped_indices[-1]}, last_ts={last_ts:.6f}"
    )


def build_file_protocol_split_audit(
    normal_dataset: CarHackingCANDataset,
    attack_dataset: CarHackingCANDataset,
    normal_split: TemporalSplitResult,
    attack_split: TemporalSplitResult,
    gap_seconds: float,
) -> List[str]:
    audit_lines = [
        "Temporal Split Audit:",
        "- normal_run_data.txt 与攻击文件都会先各自按 timestamp 排序，再进行切分。",
        "- file_protocol 下不存在把 normal 与 attack 拼接后再统一按时间切分的逻辑；时间完整性需要分别检查 normal 流和 attack 流。",
        "- file_protocol 训练阶段只使用攻击文件中的 label=1 攻击帧；验证 / 测试阶段使用攻击文件对应时间片内的完整流量。",
    ]
    audit_lines.append(
        f"- split_gap_seconds={float(gap_seconds):.6f}; split boundaries require right_first_ts > left_last_ts + gap."
    )
    audit_lines.extend(
        [
            f"- {_format_time_boundary(normal_dataset, normal_split.train_indices, 'normal/train')}",
            f"- {_format_time_boundary(normal_dataset, normal_split.val_indices, 'normal/val')}",
            f"- {_format_time_boundary(normal_dataset, normal_split.test_indices, 'normal/test')}",
            f"- {_format_temporal_relation(normal_dataset, normal_split.train_indices, normal_split.val_indices, 'normal train->val', gap_seconds)}",
            f"- {_format_dropped_gap_window(normal_dataset, normal_split.dropped_between_train_val, 'normal gap train->val')}",
            f"- {_format_temporal_relation(normal_dataset, normal_split.val_indices, normal_split.test_indices, 'normal val->test', gap_seconds)}",
            f"- {_format_dropped_gap_window(normal_dataset, normal_split.dropped_between_val_test, 'normal gap val->test')}",
        ]
    )
    audit_lines.extend(
        [
            f"- {_format_time_boundary(attack_dataset, attack_split.train_indices, 'attack/train')}",
            f"- {_format_time_boundary(attack_dataset, attack_split.val_indices, 'attack/val')}",
            f"- {_format_time_boundary(attack_dataset, attack_split.test_indices, 'attack/test')}",
            f"- {_format_temporal_relation(attack_dataset, attack_split.train_indices, attack_split.val_indices, 'attack train->val', gap_seconds)}",
            f"- {_format_dropped_gap_window(attack_dataset, attack_split.dropped_between_train_val, 'attack gap train->val')}",
            f"- {_format_temporal_relation(attack_dataset, attack_split.val_indices, attack_split.test_indices, 'attack val->test', gap_seconds)}",
            f"- {_format_dropped_gap_window(attack_dataset, attack_split.dropped_between_val_test, 'attack gap val->test')}",
        ]
    )
    return audit_lines


def build_unified_file_protocol_split_audit(
    normal_dataset: CarHackingCANDataset,
    normal_split: TemporalSplitResult,
    attack_splits: Sequence[Tuple[str, CarHackingCANDataset, TemporalSplitResult]],
    gap_seconds: float,
) -> List[str]:
    audit_lines = [
        "Temporal Split Audit:",
        "- unified_file_protocol trains one shared model across normal_run_data.txt plus all listed attack files.",
        "- each source file is split chronologically on its own timeline before we merge the splits for training and evaluation.",
        "- unlike single-attack file_protocol, unified_file_protocol keeps the full attack-file stream, including label=0 negatives inside attack captures.",
        f"- split_gap_seconds={float(gap_seconds):.6f}; split boundaries require right_first_ts > left_last_ts + gap.",
    ]
    audit_lines.extend(
        [
            f"- {_format_time_boundary(normal_dataset, normal_split.train_indices, 'normal/train')}",
            f"- {_format_time_boundary(normal_dataset, normal_split.val_indices, 'normal/val')}",
            f"- {_format_time_boundary(normal_dataset, normal_split.test_indices, 'normal/test')}",
            f"- {_format_temporal_relation(normal_dataset, normal_split.train_indices, normal_split.val_indices, 'normal train->val', gap_seconds)}",
            f"- {_format_dropped_gap_window(normal_dataset, normal_split.dropped_between_train_val, 'normal gap train->val')}",
            f"- {_format_temporal_relation(normal_dataset, normal_split.val_indices, normal_split.test_indices, 'normal val->test', gap_seconds)}",
            f"- {_format_dropped_gap_window(normal_dataset, normal_split.dropped_between_val_test, 'normal gap val->test')}",
        ]
    )
    for attack_file, attack_dataset, split_result in attack_splits:
        attack_label = Path(attack_file).name
        audit_lines.extend(
            [
                f"- {_format_time_boundary(attack_dataset, split_result.train_indices, f'{attack_label}/train')}",
                f"- {_format_time_boundary(attack_dataset, split_result.val_indices, f'{attack_label}/val')}",
                f"- {_format_time_boundary(attack_dataset, split_result.test_indices, f'{attack_label}/test')}",
                f"- {_format_temporal_relation(attack_dataset, split_result.train_indices, split_result.val_indices, f'{attack_label} train->val', gap_seconds)}",
                f"- {_format_dropped_gap_window(attack_dataset, split_result.dropped_between_train_val, f'{attack_label} gap train->val')}",
                f"- {_format_temporal_relation(attack_dataset, split_result.val_indices, split_result.test_indices, f'{attack_label} val->test', gap_seconds)}",
                f"- {_format_dropped_gap_window(attack_dataset, split_result.dropped_between_val_test, f'{attack_label} gap val->test')}",
            ]
        )
    return audit_lines


def summarize_labels(dataset: CarHackingCANDataset | MergedCANDataset, indices: Sequence[int], name: str) -> Dict[str, int]:
    normal = 0
    attack = 0
    for idx in indices:
        label = int(dataset.labels[idx].item())
        if label == 0:
            normal += 1
        else:
            attack += 1

    total = len(indices)
    print(
        f"{name}: total={total}, normal={normal}, attack={attack}, "
        f"attack_ratio={(attack / max(total, 1)):.4f}"
    )
    if normal == 0 or attack == 0:
        print(f"{name}: 警告，当前划分只包含单一类别，accuracy / AUROC 可能失真。")
    return {"total": total, "normal": normal, "attack": attack}


def format_results_table(rows: Sequence[Dict[str, float | str]]) -> str:
    if not rows:
        return "(empty)"

    columns = [
        "attack_file",
        "evaluation_split",
        "selection_split",
        "hyperparam_selection",
        "calibration_mode",
        "temperature",
        "sigma_multiplier",
        "lambda_gate",
        "stream_delta_t_mode",
        "decision_threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc",
        "fpr",
        "safe_skip_ratio",
        "local_update_ratio",
        "full_recompute_ratio",
        "pruning_ratio",
        "speedup",
        "validation_accuracy",
        "validation_precision",
        "validation_recall",
        "validation_f1",
        "validation_auroc",
        "validation_fpr",
        "validation_pruning_ratio",
        "threshold_diagnosis",
        "threshold_selection",
    ]

    def stringify(value: object, column: str) -> str:
        if isinstance(value, float):
            if column in {"decision_threshold", "temperature", "sigma_multiplier", "lambda_gate"}:
                return f"{value:.6f}"
            return f"{value:.4f}"
        return str(value)

    widths = {
        column: max(len(column), max(len(stringify(row.get(column, ""), column)) for row in rows))
        for column in columns
    }

    header = " | ".join(column.ljust(widths[column]) for column in columns)
    divider = "-+-".join("-" * widths[column] for column in columns)
    body = [
        " | ".join(stringify(row.get(column, ""), column).ljust(widths[column]) for column in columns)
        for row in rows
    ]
    return "\n".join([header, divider, *body])


def resolve_decision_thresholds(config: MainConfig) -> List[float]:
    """
    阈值扫描策略：
    - DoS 保持此前已经验证过的固定阈值 decision_threshold
    - Fuzzy / RPM / gear 默认扫描一组阈值，优先把可用检测结果救出来
    """
    if config.attack_file.lower() == "dos_dataset.csv":
        return [float(config.decision_threshold)]

    unique_thresholds = sorted({float(threshold) for threshold in config.scan_decision_thresholds})
    return unique_thresholds if unique_thresholds else [float(config.decision_threshold)]


def resolve_lambda_gates(config: MainConfig) -> List[float]:
    candidates = config.lambda_gates if config.lambda_gates else (config.lambda_gate,)
    resolved = sorted({float(value) for value in candidates if float(value) >= 0.0})
    return resolved if resolved else [float(config.lambda_gate)]


def resolve_sigma_multipliers(config: MainConfig) -> List[float]:
    candidates = config.sigma_multipliers if config.sigma_multipliers else (config.sigma_multiplier,)
    resolved = sorted({float(value) for value in candidates if float(value) > 0.0})
    return resolved if resolved else [float(config.sigma_multiplier)]


def select_best_threshold_result(rows: Sequence[Dict[str, float | str]]) -> Dict[str, float | str] | None:
    if not rows:
        return None

    def score(row: Dict[str, float | str]) -> Tuple[float, float, float, float, float]:
        return (
            float(row.get("f1", 0.0)),
            float(row.get("recall", 0.0)),
            float(row.get("precision", 0.0)),
            -float(row.get("fpr", 1.0)),
            float(row.get("pruning_ratio", 0.0)),
            float(row.get("speedup", 0.0)),
        )

    return max(rows, key=score)


def build_threshold_search_space(
    candidate_thresholds: Sequence[float],
    labels: Sequence[int] | None = None,
    probs: Sequence[float] | None = None,
) -> List[float]:
    thresholds = {float(threshold) for threshold in candidate_thresholds}
    thresholds.update({0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999, 0.9995, 0.9999})

    if labels is not None and probs:
        unique_labels = sorted({int(label) for label in labels})
        if len(unique_labels) >= 2:
            precision_curve, recall_curve, pr_thresholds = precision_recall_curve(labels, probs)
            if len(pr_thresholds) > 0:
                best_curve_f1 = -1.0
                best_curve_threshold = float(pr_thresholds[0])
                for threshold, precision_value, recall_value in zip(
                    pr_thresholds.tolist(),
                    precision_curve[:-1].tolist(),
                    recall_curve[:-1].tolist(),
                ):
                    denom = precision_value + recall_value
                    f1_value = 0.0 if denom <= 0.0 else (2.0 * precision_value * recall_value / denom)
                    if f1_value > best_curve_f1:
                        best_curve_f1 = f1_value
                        best_curve_threshold = float(threshold)
                thresholds.add(best_curve_threshold)

    return sorted(thresholds)


def compute_brier_score(labels: Sequence[int], probs: Sequence[float]) -> float:
    if not labels:
        return float("nan")
    label_tensor = torch.tensor(list(labels), dtype=torch.float32)
    prob_tensor = torch.tensor(list(probs), dtype=torch.float32)
    return float(torch.mean((prob_tensor - label_tensor) ** 2).item())


def compute_binary_nll_from_logit_margins(
    labels: Sequence[int],
    logit_margins: Sequence[float],
    temperature: float = 1.0,
) -> float:
    if not labels or not logit_margins:
        return float("nan")
    margin_tensor = torch.tensor(list(logit_margins), dtype=torch.float32)
    label_tensor = torch.tensor(list(labels), dtype=torch.float32)
    safe_temperature = max(float(temperature), 1e-6)
    criterion = nn.BCEWithLogitsLoss()
    return float(criterion(margin_tensor / safe_temperature, label_tensor).item())


def apply_temperature_to_logit_margins(
    logit_margins: Sequence[float],
    temperature: float,
) -> List[float]:
    if not logit_margins:
        return []
    margin_tensor = torch.tensor(list(logit_margins), dtype=torch.float32)
    safe_temperature = max(float(temperature), 1e-6)
    calibrated_prob_tensor = torch.sigmoid(margin_tensor / safe_temperature)
    return [float(prob) for prob in calibrated_prob_tensor.tolist()]


def build_streaming_calibration_variants(
    stream_outputs: Dict[str, object],
    temperature_scaling_result: Dict[str, float | bool | str],
    temperature_scaling_active: bool,
) -> List[Dict[str, object]]:
    raw_probs = [float(prob) for prob in stream_outputs["probs"]]
    raw_logit_margins = [float(margin) for margin in stream_outputs["logit_margins"]]

    variants: List[Dict[str, object]] = [
        {
            "calibration_mode": "uncalibrated",
            "temperature": 1.0,
            "probs": raw_probs,
            "logit_margins": raw_logit_margins,
        }
    ]
    if temperature_scaling_active:
        temperature = float(temperature_scaling_result["temperature"])
        variants.append(
            {
                "calibration_mode": "temperature_scaled",
                "temperature": temperature,
                "probs": apply_temperature_to_logit_margins(
                    logit_margins=raw_logit_margins,
                    temperature=temperature,
                ),
                "logit_margins": [float(margin) / temperature for margin in raw_logit_margins],
            }
        )
    return variants


def safe_metric_value(value: object, default: float = 0.0) -> float:
    try:
        metric = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(metric) else metric


def validation_selection_score(row: Dict[str, float | str]) -> Tuple[float, float, float, float, float, float, float]:
    return (
        safe_metric_value(row.get("f1"), 0.0),
        safe_metric_value(row.get("auroc"), 0.0),
        safe_metric_value(row.get("recall"), 0.0),
        safe_metric_value(row.get("precision"), 0.0),
        -safe_metric_value(row.get("fpr"), 1.0),
        safe_metric_value(row.get("pruning_ratio"), 0.0),
        safe_metric_value(row.get("speedup"), 0.0),
    )


def select_validation_configs_by_mode(
    rows: Sequence[Dict[str, float | str]],
    attack_file: str | None = None,
) -> List[Dict[str, float | str]]:
    grouped_rows: Dict[Tuple[str, str], List[Dict[str, float | str]]] = {}
    for row in rows:
        calibration_mode = str(row.get("calibration_mode", "uncalibrated"))
        attack_key = str(row.get("attack_file", attack_file if attack_file is not None else "unknown"))
        grouped_rows.setdefault((attack_key, calibration_mode), []).append(dict(row))

    selected_rows: List[Dict[str, float | str]] = []
    for (attack_key, calibration_mode), mode_rows in grouped_rows.items():
        selected = dict(max(mode_rows, key=validation_selection_score))
        selected["attack_file"] = attack_key
        selected["calibration_mode"] = calibration_mode
        selected["threshold_diagnosis"] = diagnose_threshold_behavior(mode_rows)
        selected["threshold_selection"] = "validation_selected"
        selected["hyperparam_selection"] = "validation_selected"
        selected["selection_split"] = "validation"
        selected_rows.append(selected)
    return selected_rows


def fit_temperature_scaling(
    labels: Sequence[int],
    logit_margins: Sequence[float],
    max_iter: int,
) -> Dict[str, float | bool | str]:
    raw_probs = [float(prob) for prob in torch.sigmoid(torch.tensor(list(logit_margins), dtype=torch.float32)).tolist()]
    raw_nll = compute_binary_nll_from_logit_margins(labels=labels, logit_margins=logit_margins, temperature=1.0)
    raw_brier = compute_brier_score(labels=labels, probs=raw_probs)

    if not labels or not logit_margins:
        return {
            "enabled": False,
            "applied": False,
            "temperature": 1.0,
            "raw_nll": raw_nll,
            "scaled_nll": raw_nll,
            "raw_brier": raw_brier,
            "scaled_brier": raw_brier,
            "reason": "empty_validation_outputs",
        }

    unique_labels = {int(label) for label in labels}
    if len(unique_labels) < 2:
        return {
            "enabled": False,
            "applied": False,
            "temperature": 1.0,
            "raw_nll": raw_nll,
            "scaled_nll": raw_nll,
            "raw_brier": raw_brier,
            "scaled_brier": raw_brier,
            "reason": "single_class_validation_labels",
        }

    margin_tensor = torch.tensor(list(logit_margins), dtype=torch.float32)
    label_tensor = torch.tensor(list(labels), dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss()
    log_temperature = nn.Parameter(torch.zeros((), dtype=torch.float32))
    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=0.1,
        max_iter=max(max_iter, 1),
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        temperature_tensor = torch.exp(log_temperature).clamp(min=1e-6, max=100.0)
        loss = criterion(margin_tensor / temperature_tensor, label_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    optimized_temperature = float(torch.exp(log_temperature.detach()).clamp(min=1e-6, max=100.0).item())
    scaled_probs = apply_temperature_to_logit_margins(logit_margins=logit_margins, temperature=optimized_temperature)
    scaled_nll = compute_binary_nll_from_logit_margins(
        labels=labels,
        logit_margins=logit_margins,
        temperature=optimized_temperature,
    )
    scaled_brier = compute_brier_score(labels=labels, probs=scaled_probs)

    applied = scaled_nll < raw_nll - 1e-8
    final_temperature = optimized_temperature if applied else 1.0
    final_nll = scaled_nll if applied else raw_nll
    final_brier = scaled_brier if applied else raw_brier
    reason = "improved_validation_nll" if applied else "no_validation_nll_improvement"

    return {
        "enabled": True,
        "applied": applied,
        "temperature": final_temperature,
        "raw_nll": raw_nll,
        "scaled_nll": final_nll,
        "raw_brier": raw_brier,
        "scaled_brier": final_brier,
        "candidate_temperature": optimized_temperature,
        "reason": reason,
    }


def build_temperature_scaling_audit(
    result: Dict[str, float | bool | str],
    raw_threshold_metrics: Dict[str, float],
    scaled_threshold_metrics: Dict[str, float] | None,
) -> List[str]:
    lines = [
        "Temperature Scaling Audit:",
        f"- enabled={bool(result.get('enabled', False))}, applied={bool(result.get('applied', False))}, "
        f"reason={result.get('reason', 'unknown')}",
        f"- candidate_temperature={float(result.get('candidate_temperature', result.get('temperature', 1.0))):.6f}, "
        f"selected_temperature={float(result.get('temperature', 1.0)):.6f}",
        f"- validation_nll_before={float(result.get('raw_nll', float('nan'))):.6f}, "
        f"validation_nll_after={float(result.get('scaled_nll', float('nan'))):.6f}",
        f"- validation_brier_before={float(result.get('raw_brier', float('nan'))):.6f}, "
        f"validation_brier_after={float(result.get('scaled_brier', float('nan'))):.6f}",
        f"- raw_best_threshold={float(raw_threshold_metrics.get('best_threshold', 0.5)):.6f}, "
        f"raw_accuracy={float(raw_threshold_metrics.get('accuracy', 0.0)):.4f}, "
        f"raw_precision={float(raw_threshold_metrics.get('precision', 0.0)):.4f}, "
        f"raw_recall={float(raw_threshold_metrics.get('recall', 0.0)):.4f}, "
        f"raw_f1={float(raw_threshold_metrics.get('f1', 0.0)):.4f}, "
        f"raw_auroc={float(raw_threshold_metrics.get('auroc', 0.0)):.4f}, "
        f"raw_fpr={float(raw_threshold_metrics.get('fpr', 0.0)):.4f}",
    ]
    if scaled_threshold_metrics is not None:
        lines.append(
            f"- scaled_best_threshold={float(scaled_threshold_metrics.get('best_threshold', 0.5)):.6f}, "
            f"scaled_accuracy={float(scaled_threshold_metrics.get('accuracy', 0.0)):.4f}, "
            f"scaled_precision={float(scaled_threshold_metrics.get('precision', 0.0)):.4f}, "
            f"scaled_recall={float(scaled_threshold_metrics.get('recall', 0.0)):.4f}, "
            f"scaled_f1={float(scaled_threshold_metrics.get('f1', 0.0)):.4f}, "
            f"scaled_auroc={float(scaled_threshold_metrics.get('auroc', 0.0)):.4f}, "
            f"scaled_fpr={float(scaled_threshold_metrics.get('fpr', 0.0)):.4f}"
        )
    return lines


def select_best_threshold_metrics(
    labels: Sequence[int],
    probs: Sequence[float],
    candidate_thresholds: Sequence[float],
) -> Dict[str, float]:
    thresholds = build_threshold_search_space(
        candidate_thresholds=candidate_thresholds,
        labels=labels,
        probs=probs,
    )
    best_metrics: Dict[str, float] | None = None
    best_threshold = thresholds[0] if thresholds else 0.5

    for threshold in thresholds:
        preds = [int(prob >= threshold) for prob in probs]
        metrics = compute_classification_metrics(labels, preds, probs)
        if best_metrics is None or (
            metrics["f1"],
            metrics["auroc"],
            metrics["recall"],
            metrics["precision"],
            -metrics["fpr"],
        ) > (
            best_metrics["f1"],
            best_metrics["auroc"],
            best_metrics["recall"],
            best_metrics["precision"],
            -best_metrics["fpr"],
        ):
            best_metrics = metrics
            best_threshold = threshold

    assert best_metrics is not None
    best_metrics["best_threshold"] = float(best_threshold)
    return best_metrics


def select_best_threshold_metrics_with_fpr_constraint(
    labels: Sequence[int],
    probs: Sequence[float],
    candidate_thresholds: Sequence[float],
    max_fpr: float,
    min_recall: float,
) -> Dict[str, float]:
    thresholds = build_threshold_search_space(
        candidate_thresholds=candidate_thresholds,
        labels=labels,
        probs=probs,
    )
    constrained_best: Dict[str, float] | None = None
    constrained_threshold = thresholds[0] if thresholds else 0.5
    fallback_best: Dict[str, float] | None = None
    fallback_threshold = thresholds[0] if thresholds else 0.5
    recall_fallback_best: Dict[str, float] | None = None
    recall_fallback_threshold = thresholds[0] if thresholds else 0.5

    for threshold in thresholds:
        preds = [int(prob >= threshold) for prob in probs]
        metrics = compute_classification_metrics(labels, preds, probs)
        if fallback_best is None or (
            -metrics["fpr"],
            metrics["f1"],
            metrics["auroc"],
            metrics["precision"],
            metrics["recall"],
        ) > (
            -fallback_best["fpr"],
            fallback_best["f1"],
            fallback_best["auroc"],
            fallback_best["precision"],
            fallback_best["recall"],
        ):
            fallback_best = metrics
            fallback_threshold = threshold

        if metrics["recall"] >= min_recall:
            if recall_fallback_best is None or (
                -metrics["fpr"],
                metrics["f1"],
                metrics["auroc"],
                metrics["precision"],
                metrics["recall"],
            ) > (
                -recall_fallback_best["fpr"],
                recall_fallback_best["f1"],
                recall_fallback_best["auroc"],
                recall_fallback_best["precision"],
                recall_fallback_best["recall"],
            ):
                recall_fallback_best = metrics
                recall_fallback_threshold = threshold

        if metrics["fpr"] <= max_fpr and metrics["recall"] >= min_recall:
            if constrained_best is None or (
                metrics["f1"],
                metrics["auroc"],
                metrics["precision"],
                metrics["recall"],
                -metrics["fpr"],
            ) > (
                constrained_best["f1"],
                constrained_best["auroc"],
                constrained_best["precision"],
                constrained_best["recall"],
                -constrained_best["fpr"],
            ):
                constrained_best = metrics
                constrained_threshold = threshold

    if constrained_best is not None:
        selected_metrics = constrained_best
        selected_threshold = constrained_threshold
    elif recall_fallback_best is not None:
        selected_metrics = recall_fallback_best
        selected_threshold = recall_fallback_threshold
    else:
        selected_metrics = fallback_best
        selected_threshold = fallback_threshold
    assert selected_metrics is not None
    selected = dict(selected_metrics)
    selected["best_threshold"] = float(selected_threshold)
    selected["threshold_constraint_applied"] = 1.0 if constrained_best is not None else 0.0
    selected["threshold_recall_guard_applied"] = 1.0 if selected_metrics is recall_fallback_best else 0.0
    return selected


def is_validation_score_improved(
    current_score: Tuple[float, float, float, float, float],
    best_score: Tuple[float, float, float, float, float] | None,
    min_delta: float,
) -> bool:
    if best_score is None:
        return True

    current_f1 = current_score[0]
    best_f1 = best_score[0]
    if current_f1 > best_f1 + min_delta:
        return True
    if abs(current_f1 - best_f1) <= min_delta and current_score[1:] > best_score[1:]:
        return True
    return False


def diagnose_threshold_behavior(rows: Sequence[Dict[str, float | str]]) -> str:
    if not rows:
        return "unknown"

    best_row = select_best_threshold_result(rows)
    if best_row is None:
        return "unknown"

    sorted_rows = sorted(rows, key=lambda row: float(row.get("decision_threshold", 0.0)))
    lowest_row = sorted_rows[0]
    highest_row = sorted_rows[-1]
    best_threshold = float(best_row.get("decision_threshold", 0.0))
    best_f1 = float(best_row.get("f1", 0.0))
    lowest_fpr = float(lowest_row.get("fpr", 0.0))
    max_auroc = max(float(row.get("auroc", float("nan"))) for row in rows)

    if (
        max_auroc >= 0.98
        and best_f1 >= 0.98
        and best_threshold > float(lowest_row.get("decision_threshold", 0.0))
        and lowest_fpr >= 0.5
    ):
        return "threshold_calibration_issue_likely"

    if (
        max_auroc >= 0.9
        and best_threshold >= 0.99
        and lowest_fpr >= 0.95
        and best_f1 >= 0.85
    ):
        return "threshold_calibration_issue_with_overlap"

    if best_f1 < 0.8 and max_auroc < 0.8:
        return "separation_issue_likely"

    if best_f1 >= 0.98 and float(highest_row.get("f1", 0.0)) >= 0.98:
        return "threshold_robust"

    return "mixed_or_needs_review"


def finalize_selected_result(
    rows: Sequence[Dict[str, float | str]],
    attack_file: str | None = None,
) -> Dict[str, float | str] | None:
    validation_selected_rows = [
        row for row in rows if bool(row.get("is_validation_selected", False))
    ]
    selected_row: Dict[str, float | str] | None
    threshold_selection: str
    if validation_selected_rows:
        selected_row = dict(select_best_threshold_result(validation_selected_rows))
        threshold_selection = "validation_selected"
    else:
        best_row = select_best_threshold_result(rows)
        selected_row = dict(best_row) if best_row is not None else None
        threshold_selection = "best_from_scan" if len(rows) > 1 else "fixed_or_single"

    if selected_row is None:
        return None

    selected = dict(selected_row)
    if attack_file is not None:
        selected["attack_file"] = attack_file
    existing_diagnosis = str(selected.get("threshold_diagnosis", ""))
    selected["threshold_diagnosis"] = existing_diagnosis if existing_diagnosis else diagnose_threshold_behavior(rows)
    selected["threshold_selection"] = threshold_selection
    return selected


def finalize_selected_results_by_mode(
    rows: Sequence[Dict[str, float | str]],
    attack_file: str | None = None,
) -> List[Dict[str, float | str]]:
    grouped_rows: Dict[Tuple[str, str], List[Dict[str, float | str]]] = {}
    for row in rows:
        calibration_mode = str(row.get("calibration_mode", "uncalibrated"))
        attack_key = str(row.get("attack_file", attack_file if attack_file is not None else "unknown"))
        grouped_rows.setdefault((attack_key, calibration_mode), []).append(dict(row))

    selected_rows: List[Dict[str, float | str]] = []
    for (attack_key, calibration_mode), mode_rows in grouped_rows.items():
        selected = finalize_selected_result(mode_rows, attack_file=attack_key)
        if selected is not None:
            selected["calibration_mode"] = calibration_mode
            selected_rows.append(selected)
    return selected_rows


def format_single_result_line(row: Dict[str, float | str]) -> str:
    attack_file = str(row.get("attack_file", "unknown"))
    return (
        f"attack={attack_file} | "
        f"mode={str(row.get('calibration_mode', 'uncalibrated'))} | "
        f"temperature={float(row.get('temperature', 1.0)):.6f} | "
        f"sigma={float(row.get('sigma_multiplier', 0.0)):.3f} | "
        f"lambda={float(row.get('lambda_gate', 0.0)):.3f} | "
        f"dt_mode={str(row.get('stream_delta_t_mode', 'unknown'))} | "
        f"threshold={float(row.get('decision_threshold', 0.0)):.6f} "
        f"selection={str(row.get('hyperparam_selection', row.get('threshold_selection', 'unknown')))} "
        f"acc={float(row.get('accuracy', 0.0)):.4f} "
        f"precision={float(row.get('precision', 0.0)):.4f} "
        f"recall={float(row.get('recall', 0.0)):.4f} "
        f"f1={float(row.get('f1', 0.0)):.4f} "
        f"auroc={float(row.get('auroc', 0.0)):.4f} "
        f"fpr={float(row.get('fpr', 0.0)):.4f} "
        f"pruning={float(row.get('pruning_ratio', 0.0)):.4f} "
        f"speedup={float(row.get('speedup', 0.0)):.4f} "
        f"diagnosis={str(row.get('threshold_diagnosis', 'unknown'))}"
    )


def make_loader(dataset: CarHackingCANDataset, indices: Sequence[int], batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    subset = Subset(dataset, list(indices))
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=dataset.collate_fn,
        pin_memory=torch.cuda.is_available(),
    )


def make_segment_loaders(
    dataset: CarHackingCANDataset,
    segments: Sequence[Sequence[int]],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> List[DataLoader]:
    return [
        make_loader(dataset=dataset, indices=segment, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
        for segment in segments
        if segment
    ]


def build_state_memory(dataset: CarHackingCANDataset, model: DualStreamIDS, device: torch.device) -> NodeStateMemory:
    return NodeStateMemory(
        num_nodes=dataset.num_nodes,
        hidden_dim=model.config.hidden_dim,
        device=device,
    )


def build_online_delta_t_state(dataset: CarHackingCANDataset | MergedCANDataset) -> OnlineDeltaTState:
    return OnlineDeltaTState(
        last_timestamp=torch.zeros(dataset.num_nodes, dtype=torch.float32),
        seen_mask=torch.zeros(dataset.num_nodes, dtype=torch.bool),
    )


def resolve_batch_delta_t(
    batch: Dict[str, Tensor],
    dataset: CarHackingCANDataset | MergedCANDataset,
    delta_t_mode: str,
    state: OnlineDeltaTState | None,
) -> Tensor:
    if delta_t_mode == "dataset":
        return batch["delta_t"].float()
    if delta_t_mode != "online":
        raise ValueError(f"delta_t_mode must be 'dataset' or 'online', got {delta_t_mode}")
    if state is None:
        raise ValueError("online delta_t requires a state object.")

    node_idx = batch["node_idx"].view(-1).to(dtype=torch.long, device="cpu")
    timestamps = batch["timestamp"].view(-1).to(dtype=torch.float32, device="cpu")
    delta_t = torch.zeros(node_idx.size(0), 1, 1, dtype=torch.float32)
    for position in range(node_idx.size(0)):
        node = int(node_idx[position].item())
        current_timestamp = float(timestamps[position].item())
        if state.seen_mask[node].item():
            previous_timestamp = float(state.last_timestamp[node].item())
            delta_t[position, 0, 0] = abs(current_timestamp - previous_timestamp)
        state.last_timestamp[node] = current_timestamp
        state.seen_mask[node] = True
    return delta_t


def train_one_epoch(
    model: DualStreamIDS,
    data_loader: DataLoader,
    dataset: CarHackingCANDataset,
    optimizer: Adam,
    criterion: nn.Module,
    device: torch.device,
    training_mode: str,
    gradient_clip_norm: float,
    delta_t_mode: str,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    state_memory = build_state_memory(dataset=dataset, model=model, device=device) if training_mode == "target_node" else None
    delta_t_state = build_online_delta_t_state(dataset) if training_mode == "target_node" and delta_t_mode == "online" else None

    for batch in data_loader:
        payload_raw = batch["payload_raw"].to(device)
        delta_t = resolve_batch_delta_t(batch, dataset, delta_t_mode, delta_t_state).to(device)
        labels = batch["label"].to(device)
        global_edge_index = batch["global_edge_index"].to(device)
        node_idx = batch["node_idx"].to(device)

        optimizer.zero_grad()
        if training_mode == "target_node":
            forward_output = model.forward_with_node_context(
                node_idx=node_idx,
                payload_raw=payload_raw,
                delta_t=delta_t,
                global_edge_index=global_edge_index,
                global_node_features=state_memory.features if state_memory is not None else None,
            )
            logits = forward_output["logits"]
        else:
            logits = model(payload_raw=payload_raw, delta_t=delta_t, global_edge_index=global_edge_index)
        loss = criterion(logits, labels)
        loss.backward()
        if gradient_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
        optimizer.step()

        if training_mode == "target_node" and state_memory is not None:
            state_memory.update(forward_output["updated_global_node_features"])

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def collect_eval_outputs(
    model: DualStreamIDS,
    data_loader: DataLoader,
    dataset: CarHackingCANDataset,
    device: torch.device,
    training_mode: str,
    delta_t_mode: str,
) -> Dict[str, List[float] | List[int]]:
    model.eval()
    all_labels: List[int] = []
    all_probs: List[float] = []
    all_logit_margins: List[float] = []
    state_memory = build_state_memory(dataset=dataset, model=model, device=device) if training_mode == "target_node" else None
    delta_t_state = build_online_delta_t_state(dataset) if training_mode == "target_node" and delta_t_mode == "online" else None

    for batch in data_loader:
        payload_raw = batch["payload_raw"].to(device)
        delta_t = resolve_batch_delta_t(batch, dataset, delta_t_mode, delta_t_state).to(device)
        labels = batch["label"].to(device)
        global_edge_index = batch["global_edge_index"].to(device)
        node_idx = batch["node_idx"].to(device)

        if training_mode == "target_node":
            forward_output = model.forward_with_node_context(
                node_idx=node_idx,
                payload_raw=payload_raw,
                delta_t=delta_t,
                global_edge_index=global_edge_index,
                global_node_features=state_memory.features if state_memory is not None else None,
            )
            logits = forward_output["logits"]
        else:
            logits = model(payload_raw=payload_raw, delta_t=delta_t, global_edge_index=global_edge_index)
        probs = torch.softmax(logits, dim=-1)[:, 1]
        logit_margins = (logits[:, 1] - logits[:, 0]).detach().cpu().tolist()

        if training_mode == "target_node" and state_memory is not None:
            state_memory.update(forward_output["updated_global_node_features"])

        all_labels.extend(labels.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())
        all_logit_margins.extend(float(margin) for margin in logit_margins)

    return {"labels": all_labels, "probs": all_probs, "logit_margins": all_logit_margins}


def train_one_epoch_segmented(
    model: DualStreamIDS,
    data_loaders: Sequence[DataLoader],
    dataset: CarHackingCANDataset,
    optimizer: Adam,
    criterion: nn.Module,
    device: torch.device,
    gradient_clip_norm: float,
    delta_t_mode: str,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for data_loader in data_loaders:
        state_memory = build_state_memory(dataset=dataset, model=model, device=device)
        delta_t_state = build_online_delta_t_state(dataset) if delta_t_mode == "online" else None
        for batch in data_loader:
            payload_raw = batch["payload_raw"].to(device)
            delta_t = resolve_batch_delta_t(batch, dataset, delta_t_mode, delta_t_state).to(device)
            labels = batch["label"].to(device)
            global_edge_index = batch["global_edge_index"].to(device)
            node_idx = batch["node_idx"].to(device)

            optimizer.zero_grad()
            forward_output = model.forward_with_node_context(
                node_idx=node_idx,
                payload_raw=payload_raw,
                delta_t=delta_t,
                global_edge_index=global_edge_index,
                global_node_features=state_memory.features,
            )
            logits = forward_output["logits"]
            loss = criterion(logits, labels)
            loss.backward()
            if gradient_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
            optimizer.step()

            state_memory.update(forward_output["updated_global_node_features"])

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_model(
    model: DualStreamIDS,
    data_loader: DataLoader,
    dataset: CarHackingCANDataset,
    device: torch.device,
    training_mode: str,
    decision_threshold: float,
    delta_t_mode: str,
) -> Dict[str, float]:
    outputs = collect_eval_outputs(
        model=model,
        data_loader=data_loader,
        dataset=dataset,
        device=device,
        training_mode=training_mode,
        delta_t_mode=delta_t_mode,
    )
    preds = [int(prob >= decision_threshold) for prob in outputs["probs"]]
    return compute_classification_metrics(outputs["labels"], preds, outputs["probs"])


@torch.no_grad()
def evaluate_model_segmented(
    model: DualStreamIDS,
    data_loaders: Sequence[DataLoader],
    dataset: CarHackingCANDataset,
    device: torch.device,
    decision_threshold: float,
    delta_t_mode: str,
) -> Dict[str, float]:
    outputs = collect_eval_outputs_segmented(
        model=model,
        data_loaders=data_loaders,
        dataset=dataset,
        device=device,
        delta_t_mode=delta_t_mode,
    )
    preds = [int(prob >= decision_threshold) for prob in outputs["probs"]]
    return compute_classification_metrics(outputs["labels"], preds, outputs["probs"])


@torch.no_grad()
def collect_eval_outputs_segmented(
    model: DualStreamIDS,
    data_loaders: Sequence[DataLoader],
    dataset: CarHackingCANDataset,
    device: torch.device,
    delta_t_mode: str,
) -> Dict[str, List[float] | List[int]]:
    model.eval()
    all_labels: List[int] = []
    all_probs: List[float] = []
    all_logit_margins: List[float] = []

    for data_loader in data_loaders:
        state_memory = build_state_memory(dataset=dataset, model=model, device=device)
        delta_t_state = build_online_delta_t_state(dataset) if delta_t_mode == "online" else None
        for batch in data_loader:
            payload_raw = batch["payload_raw"].to(device)
            delta_t = resolve_batch_delta_t(batch, dataset, delta_t_mode, delta_t_state).to(device)
            labels = batch["label"].to(device)
            global_edge_index = batch["global_edge_index"].to(device)
            node_idx = batch["node_idx"].to(device)

            forward_output = model.forward_with_node_context(
                node_idx=node_idx,
                payload_raw=payload_raw,
                delta_t=delta_t,
                global_edge_index=global_edge_index,
                global_node_features=state_memory.features,
            )
            logits = forward_output["logits"]
            probs = torch.softmax(logits, dim=-1)[:, 1]
            logit_margins = (logits[:, 1] - logits[:, 0]).detach().cpu().tolist()

            state_memory.update(forward_output["updated_global_node_features"])

            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())
            all_logit_margins.extend(float(margin) for margin in logit_margins)

    return {"labels": all_labels, "probs": all_probs, "logit_margins": all_logit_margins}


@torch.no_grad()
def profile_thresholds(
    model: DualStreamIDS,
    dataset: CarHackingCANDataset,
    normal_indices: Sequence[int],
    device: torch.device,
    sigma_multiplier: float,
    delta_t_mode: str = "dataset",
) -> Tuple[Tensor, Tensor]:
    model.eval()
    num_nodes = dataset.num_nodes
    hidden_dim = model.config.hidden_dim

    payload_buckets: List[List[Tensor]] = [[] for _ in range(num_nodes)]
    delta_buckets: List[List[Tensor]] = [[] for _ in range(num_nodes)]
    delta_t_state = build_online_delta_t_state(dataset) if delta_t_mode == "online" else None

    for index in normal_indices:
        sample = dataset[index]
        payload_raw = sample["payload_raw"].to(device)
        node_idx = int(sample["node_idx"])
        if delta_t_mode == "online":
            delta_t = resolve_batch_delta_t(
                {
                    "node_idx": torch.tensor([node_idx], dtype=torch.long),
                    "timestamp": sample["timestamp"].view(1, 1).cpu(),
                    "delta_t": sample["delta_t"].view(1, 1, 1).cpu(),
                },
                dataset,
                delta_t_mode,
                delta_t_state,
            ).to(device)
        else:
            delta_t = sample["delta_t"].to(device)

        encoded = model.encode_node_features(payload_raw=payload_raw, delta_t=delta_t)
        payload_buckets[node_idx].append(encoded["h_payload"].squeeze(0).detach().cpu())
        delta_buckets[node_idx].append(delta_t.view(1).detach().cpu())

    threshold_p_tensor = torch.zeros(num_nodes, dtype=torch.float32)
    threshold_t_tensor = torch.zeros(num_nodes, dtype=torch.float32)

    """
    离线阈值统计说明：
    - 对每个 node_idx 单独统计正常流量下的 payload 表征波动与时间波动
    - payload 阈值使用 h_payload 在 hidden_dim 上逐维标准差的均值，再乘以 3 sigma
    - time 阈值使用 delta_t 标量序列的标准差，再乘以 3 sigma

    这样做的原因是：
    - 不同 CAN ID 的业务含义不同，稳定性也不同
    - 若只给全局统一阈值，容易让高频稳定 ID 太宽松，或让低频波动 ID 太苛刻
    """
    for node_idx in range(num_nodes):
        if payload_buckets[node_idx]:
            payload_stack = torch.stack(payload_buckets[node_idx], dim=0)
            payload_std = payload_stack.std(dim=0, unbiased=False)
            threshold_p = float(payload_std.mean().item()) * sigma_multiplier
        else:
            threshold_p = 1e-6

        if delta_buckets[node_idx]:
            delta_stack = torch.stack(delta_buckets[node_idx], dim=0).view(-1)
            threshold_t = float(delta_stack.std(unbiased=False).item()) * sigma_multiplier
        else:
            threshold_t = 1e-6

        threshold_p_tensor[node_idx] = max(threshold_p, 1e-6)
        threshold_t_tensor[node_idx] = max(threshold_t, 1e-6)

    return threshold_p_tensor.to(device), threshold_t_tensor.to(device)


@torch.no_grad()
def stream_evaluate(
    model: DualStreamIDS,
    dataset: CarHackingCANDataset,
    eval_indices: Sequence[int],
    eval_segments: Sequence[Sequence[int]],
    threshold_p_tensor: Tensor,
    threshold_t_tensor: Tensor,
    lambda_gate: float,
    enable_local_update: bool,
    decision_threshold: float,
    warmup_steps: int,
    alpha: float,
    device: torch.device,
    stream_delta_t_mode: str = "online",
) -> Dict[str, float]:
    outputs = collect_stream_outputs(
        model=model,
        dataset=dataset,
        eval_indices=eval_indices,
        eval_segments=eval_segments,
        threshold_p_tensor=threshold_p_tensor,
        threshold_t_tensor=threshold_t_tensor,
        lambda_gate=lambda_gate,
        enable_local_update=enable_local_update,
        warmup_steps=warmup_steps,
        alpha=alpha,
        device=device,
        stream_delta_t_mode=stream_delta_t_mode,
    )
    ratios = {
        "safe_skip_ratio": float(outputs["safe_skip_ratio"]),
        "local_update_ratio": float(outputs["local_update_ratio"]),
        "full_recompute_ratio": float(outputs["full_recompute_ratio"]),
        "warmup_ratio": float(outputs["warmup_ratio"]),
        "pruning_ratio": float(outputs["pruning_ratio"]),
    }
    return score_stream_outputs(
        labels=outputs["labels"],
        probs=outputs["probs"],
        decision_threshold=decision_threshold,
        ratios=ratios,
    )


def compute_classification_metrics(labels: Sequence[int], preds: Sequence[int], probs: Sequence[float]) -> Dict[str, float]:
    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)

    try:
        auroc = roc_auc_score(labels, probs)
    except ValueError:
        auroc = float("nan")

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / max(fp + tn, 1)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auroc": float(auroc),
        "fpr": float(fpr),
    }


@torch.no_grad()
def collect_stream_outputs(
    model: DualStreamIDS,
    dataset: CarHackingCANDataset,
    eval_indices: Sequence[int],
    eval_segments: Sequence[Sequence[int]],
    threshold_p_tensor: Tensor,
    threshold_t_tensor: Tensor,
    lambda_gate: float,
    enable_local_update: bool,
    warmup_steps: int,
    alpha: float,
    device: torch.device,
    stream_delta_t_mode: str = "online",
) -> Dict[str, object]:
    if stream_delta_t_mode not in {"online", "dataset"}:
        raise ValueError(f"stream_delta_t_mode must be 'online' or 'dataset', got {stream_delta_t_mode}")

    engine = GatedInkStreamEngine(
        model=model,
        threshold_p_tensor=threshold_p_tensor,
        threshold_t_tensor=threshold_t_tensor,
        num_nodes=dataset.num_nodes,
        warmup_steps=warmup_steps,
        alpha=alpha,
        lambda_gate=lambda_gate,
        enable_local_update=enable_local_update,
        device=device,
    )

    labels: List[int] = []
    probs: List[float] = []
    logit_margins: List[float] = []
    safe_skip_count = 0
    local_update_count = 0
    full_recompute_count = 0
    warmup_count = 0

    global_edge_index = dataset.global_edge_index.to(device)
    active_segments = [list(segment) for segment in eval_segments if segment] if eval_segments else [list(eval_indices)]

    for segment in active_segments:
        engine.reset_state()
        for index in segment:
            sample = dataset[index]
            delta_t_override = sample["delta_t"].to(device) if stream_delta_t_mode == "dataset" else None
            result = engine.process_frame(
                node_idx=sample["node_idx"],
                payload_raw=sample["payload_raw"].to(device),
                current_time=sample["timestamp"].view(1).to(device),
                global_edge_index=global_edge_index,
                delta_t_override=delta_t_override,
            )
            logits = result.logits
            prob = torch.softmax(logits, dim=-1)[0, 1].item()
            logit_margin = float((logits[0, 1] - logits[0, 0]).item())

            labels.append(int(sample["label"]))
            probs.append(prob)
            logit_margins.append(logit_margin)
            if result.in_warmup:
                warmup_count += 1
            if result.used_cached_gnn:
                safe_skip_count += 1
            if result.used_local_update:
                local_update_count += 1
            if result.used_full_recompute:
                full_recompute_count += 1

    total_count = max(sum(len(segment) for segment in active_segments), 1)
    return {
        "labels": labels,
        "probs": probs,
        "logit_margins": logit_margins,
        "safe_skip_ratio": safe_skip_count / total_count,
        "local_update_ratio": local_update_count / total_count,
        "full_recompute_ratio": full_recompute_count / total_count,
        "warmup_ratio": warmup_count / total_count,
        "pruning_ratio": (safe_skip_count + local_update_count) / total_count,
        "stream_delta_t_mode": stream_delta_t_mode,
    }


def score_stream_outputs(
    labels: Sequence[int],
    probs: Sequence[float],
    decision_threshold: float,
    ratios: Dict[str, float],
) -> Dict[str, float]:
    preds = [int(prob >= decision_threshold) for prob in probs]
    metrics = compute_classification_metrics(labels, preds, probs)
    metrics.update(ratios)
    return metrics


@torch.no_grad()
def evaluate_streaming_checkpoint_candidates(
    model: DualStreamIDS,
    data_bundle: ExperimentDataBundle,
    config: MainConfig,
    device: torch.device,
    decision_threshold_candidates: Sequence[float],
    sigma_values: Sequence[float],
    lambda_values: Sequence[float],
) -> Dict[str, float | str]:
    checkpoint_profiling_indices = cap_indices(data_bundle.profiling_indices, config.checkpoint_profiling_max_samples)
    checkpoint_val_segments = cap_segments_proportionally(
        data_bundle.val_segments,
        config.checkpoint_eval_max_samples,
    )
    checkpoint_val_indices = flatten_segments(checkpoint_val_segments)

    ensure_binary_label_coverage(data_bundle.val_dataset, checkpoint_val_indices, "checkpoint/val")

    best_row: Dict[str, float | str] | None = None
    for sigma_multiplier in sigma_values:
        threshold_p_tensor, threshold_t_tensor = profile_thresholds(
            model=model,
            dataset=data_bundle.profiling_dataset,
            normal_indices=checkpoint_profiling_indices,
            device=device,
            sigma_multiplier=sigma_multiplier,
            delta_t_mode=config.stream_delta_t_mode,
        )
        for lambda_gate in lambda_values:
            stream_outputs = collect_stream_outputs(
                model=model,
                dataset=data_bundle.val_dataset,
                eval_indices=checkpoint_val_indices,
                eval_segments=checkpoint_val_segments,
                threshold_p_tensor=threshold_p_tensor,
                threshold_t_tensor=threshold_t_tensor,
                lambda_gate=lambda_gate,
                enable_local_update=config.enable_local_update,
                warmup_steps=config.warmup_steps,
                alpha=config.alpha,
                device=device,
                stream_delta_t_mode=config.stream_delta_t_mode,
            )
            ratios = {
                "safe_skip_ratio": float(stream_outputs["safe_skip_ratio"]),
                "local_update_ratio": float(stream_outputs["local_update_ratio"]),
                "full_recompute_ratio": float(stream_outputs["full_recompute_ratio"]),
                "warmup_ratio": float(stream_outputs["warmup_ratio"]),
                "pruning_ratio": float(stream_outputs["pruning_ratio"]),
            }
            threshold_metrics = select_best_threshold_metrics_with_fpr_constraint(
                labels=stream_outputs["labels"],
                probs=stream_outputs["probs"],
                candidate_thresholds=decision_threshold_candidates,
                max_fpr=config.max_validation_fpr,
                min_recall=config.min_validation_recall,
            )
            row = score_stream_outputs(
                labels=stream_outputs["labels"],
                probs=stream_outputs["probs"],
                decision_threshold=float(threshold_metrics["best_threshold"]),
                ratios=ratios,
            )
            row["sigma_multiplier"] = float(sigma_multiplier)
            row["lambda_gate"] = float(lambda_gate)
            row["decision_threshold"] = float(threshold_metrics["best_threshold"])
            row["stream_delta_t_mode"] = config.stream_delta_t_mode
            row["selection_split"] = "validation"
            row["hyperparam_selection"] = "checkpoint_streaming_proxy"
            if best_row is None or validation_selection_score(row) > validation_selection_score(best_row):
                best_row = row

    if best_row is None:
        raise RuntimeError("Failed to compute streaming checkpoint candidates.")
    return best_row


@torch.no_grad()
def measure_pure_compute_throughput(
    model: DualStreamIDS,
    dataset: CarHackingCANDataset,
    eval_indices: Sequence[int],
    eval_segments: Sequence[Sequence[int]],
    threshold_p_tensor: Tensor,
    threshold_t_tensor: Tensor,
    lambda_gate: float,
    enable_local_update: bool,
    warmup_steps: int,
    alpha: float,
    device: torch.device,
    frames_to_measure: int,
    warmup_frames: int,
    stream_delta_t_mode: str = "online",
) -> Dict[str, float]:
    """
    纯计算吞吐量测试说明：
    - 不通过 DataLoader，不在计时区间内做磁盘读取
    - 先把要测的样本索引转成内存中的 frame 列表
    - 若使用 GPU，则在计时前后调用 torch.cuda.synchronize()
    - 这样测得的是“从输入进入引擎到输出结果返回”的纯推理计算耗时

    对比对象：
    - full_graph_engine: 通过零阈值强制每帧走全图 GNN
    - inkstream_engine: 使用离线阈值和 lambda_gate，允许门控剪枝
    """
    if stream_delta_t_mode not in {"online", "dataset"}:
        raise ValueError(f"stream_delta_t_mode must be 'online' or 'dataset', got {stream_delta_t_mode}")

    active_segments = [list(segment) for segment in eval_segments if segment] if eval_segments else [list(eval_indices)]
    if not active_segments or sum(len(segment) for segment in active_segments) == 0:
        return {
            "full_graph_seconds": 0.0,
            "inkstream_seconds": 0.0,
            "full_graph_fps": 0.0,
            "inkstream_fps": 0.0,
            "speedup": 0.0,
        }

    global_edge_index = dataset.global_edge_index.to(device)
    frames_by_segment: List[List[Dict[str, Tensor | int]]] = []
    remaining_frames = frames_to_measure
    for segment in active_segments:
        if frames_to_measure > 0 and remaining_frames <= 0:
            break
        chosen_indices = list(segment[:remaining_frames]) if frames_to_measure > 0 else list(segment)
        frames = [
            {
                "node_idx": dataset[index]["node_idx"],
                "payload_raw": dataset[index]["payload_raw"].to(device),
                "timestamp": dataset[index]["timestamp"].view(1).to(device),
                "delta_t": dataset[index]["delta_t"].to(device),
            }
            for index in chosen_indices
        ]
        if frames:
            frames_by_segment.append(frames)
            if frames_to_measure > 0:
                remaining_frames -= len(frames)

    full_graph_engine = GatedInkStreamEngine(
        model=model,
        threshold_p_tensor=torch.zeros_like(threshold_p_tensor),
        threshold_t_tensor=torch.zeros_like(threshold_t_tensor),
        num_nodes=dataset.num_nodes,
        warmup_steps=0,
        alpha=alpha,
        lambda_gate=0.0,
        enable_local_update=False,
        device=device,
    )
    inkstream_engine = GatedInkStreamEngine(
        model=model,
        threshold_p_tensor=threshold_p_tensor,
        threshold_t_tensor=threshold_t_tensor,
        num_nodes=dataset.num_nodes,
        warmup_steps=warmup_steps,
        alpha=alpha,
        lambda_gate=lambda_gate,
        enable_local_update=enable_local_update,
        device=device,
    )

    warmup_budget = warmup_frames
    for frames in frames_by_segment:
        if warmup_budget <= 0:
            break
        current_warmup = frames[:warmup_budget]
        _run_engine_for_frames(
            full_graph_engine,
            current_warmup,
            global_edge_index,
            device,
            stream_delta_t_mode=stream_delta_t_mode,
        )
        _run_engine_for_frames(
            inkstream_engine,
            current_warmup,
            global_edge_index,
            device,
            stream_delta_t_mode=stream_delta_t_mode,
        )
        warmup_budget -= len(current_warmup)

    full_seconds = _time_engine_segmented(
        full_graph_engine,
        frames_by_segment,
        global_edge_index,
        device,
        stream_delta_t_mode=stream_delta_t_mode,
    )
    ink_seconds = _time_engine_segmented(
        inkstream_engine,
        frames_by_segment,
        global_edge_index,
        device,
        stream_delta_t_mode=stream_delta_t_mode,
    )

    total_frames = sum(len(frames) for frames in frames_by_segment)
    full_fps = total_frames / max(full_seconds, 1e-12)
    ink_fps = total_frames / max(ink_seconds, 1e-12)
    speedup = full_seconds / max(ink_seconds, 1e-12)

    return {
        "full_graph_seconds": float(full_seconds),
        "inkstream_seconds": float(ink_seconds),
        "full_graph_fps": float(full_fps),
        "inkstream_fps": float(ink_fps),
        "speedup": float(speedup),
    }


def _run_engine_for_frames(
    engine: GatedInkStreamEngine,
    frames: Iterable[Dict[str, Tensor | int]],
    global_edge_index: Tensor,
    device: torch.device,
    stream_delta_t_mode: str = "online",
) -> None:
    if stream_delta_t_mode not in {"online", "dataset"}:
        raise ValueError(f"stream_delta_t_mode must be 'online' or 'dataset', got {stream_delta_t_mode}")

    for frame in frames:
        delta_t_override = frame["delta_t"].to(device) if stream_delta_t_mode == "dataset" else None
        engine.process_frame(
            node_idx=int(frame["node_idx"]),
            payload_raw=frame["payload_raw"].to(device),
            current_time=frame["timestamp"].view(1).to(device),
            global_edge_index=global_edge_index,
            delta_t_override=delta_t_override,
        )


def _time_engine(
    engine: GatedInkStreamEngine,
    frames: Sequence[Dict[str, Tensor | int]],
    global_edge_index: Tensor,
    device: torch.device,
    stream_delta_t_mode: str = "online",
) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    _run_engine_for_frames(
        engine,
        frames,
        global_edge_index,
        device,
        stream_delta_t_mode=stream_delta_t_mode,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    end = time.perf_counter()
    return end - start


def _time_engine_segmented(
    engine: GatedInkStreamEngine,
    frames_by_segment: Sequence[Sequence[Dict[str, Tensor | int]]],
    global_edge_index: Tensor,
    device: torch.device,
    stream_delta_t_mode: str = "online",
) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for frames in frames_by_segment:
        engine.reset_state()
        _run_engine_for_frames(
            engine,
            frames,
            global_edge_index,
            device,
            stream_delta_t_mode=stream_delta_t_mode,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    end = time.perf_counter()
    return end - start


def run_single_experiment(
    config: MainConfig,
    model: DualStreamIDS,
    data_bundle: ExperimentDataBundle,
    device: torch.device,
) -> List[Dict[str, float | str]]:
    print("\n=== Leakage Audit ===")
    for line in build_feature_leakage_audit():
        print(line)

    print("\n=== Temporal Split Audit ===")
    for line in data_bundle.audit_messages:
        print(line)

    print("\n=== Delta-T Alignment Audit ===")
    for line in build_delta_t_alignment_audit(
        dataset=data_bundle.test_dataset,
        segments=data_bundle.test_segments,
        stream_delta_t_mode=config.stream_delta_t_mode,
    ):
        print(line)

    print("\n=== Label Distribution ===")
    summarize_labels(data_bundle.train_dataset, data_bundle.train_indices, "train")
    summarize_labels(data_bundle.val_dataset, data_bundle.val_indices, "val")
    summarize_labels(data_bundle.test_dataset, data_bundle.test_indices, "test")
    summarize_labels(data_bundle.profiling_dataset, data_bundle.profiling_indices, "profiling_normal")

    train_loader = make_loader(
        data_bundle.train_dataset,
        data_bundle.train_indices,
        config.batch_size,
        False if config.training_mode == "target_node" else True,
        config.num_workers,
    )
    val_loader = make_loader(
        data_bundle.val_dataset,
        data_bundle.val_indices,
        config.batch_size,
        False,
        config.num_workers,
    )
    train_segment_loaders = make_segment_loaders(
        dataset=data_bundle.train_dataset,
        segments=data_bundle.train_segments,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    val_segment_loaders = make_segment_loaders(
        dataset=data_bundle.val_dataset,
        segments=data_bundle.val_segments,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    optimizer = Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()
    val_threshold_candidates = sorted(
        {float(config.val_decision_threshold), *[float(threshold) for threshold in config.scan_decision_thresholds]}
    )
    checkpoint_sigma_values = resolve_sigma_multipliers(config)
    checkpoint_lambda_values = resolve_lambda_gates(config)

    best_val_score: Tuple[float, float, float, float, float] | None = None
    best_state_dict = None
    best_epoch = 0
    epochs_without_improvement = 0

    print("\n=== Training ===")
    if config.training_mode == "target_node":
        print("training_mode=target_node: 使用顺序训练，并在 epoch 内持续维护 global_node_features。")
        if len(data_bundle.train_segments) > 1:
            print("target_node segmented mode: 在独立流量片段之间重置状态缓存，避免跨录制片段污染在线记忆。")
    print(f"enable_local_update={config.enable_local_update}")
    print(f"learning_rate={config.learning_rate:.6g}")
    print(f"gradient_clip_norm={config.gradient_clip_norm:.4f}")
    print(
        "early_stopping: "
        f"patience={config.early_stopping_patience} "
        f"min_delta={config.early_stopping_min_delta:.6f} "
        f"min_epochs={config.early_stopping_min_epochs}"
    )
    print(f"checkpoint_selection_mode={config.checkpoint_selection_mode}")
    print(f"val_decision_threshold={config.val_decision_threshold:.6f}")
    print(f"val_threshold_candidates={val_threshold_candidates}")
    if config.eval_only and config.epochs <= 0:
        print("eval_only=True: skipping optimizer steps and evaluating the loaded checkpoint directly.")
    for epoch in range(config.epochs):
        if config.training_mode == "target_node" and len(train_segment_loaders) > 1:
            train_loss = train_one_epoch_segmented(
                model=model,
                data_loaders=train_segment_loaders,
                dataset=data_bundle.train_dataset,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                gradient_clip_norm=config.gradient_clip_norm,
                delta_t_mode=config.stream_delta_t_mode,
            )
            val_outputs = collect_eval_outputs_segmented(
                model=model,
                data_loaders=val_segment_loaders,
                dataset=data_bundle.val_dataset,
                device=device,
                delta_t_mode=config.stream_delta_t_mode,
            )
        else:
            train_loss = train_one_epoch(
                model=model,
                data_loader=train_loader,
                dataset=data_bundle.train_dataset,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                training_mode=config.training_mode,
                gradient_clip_norm=config.gradient_clip_norm,
                delta_t_mode=config.stream_delta_t_mode,
            )
            val_outputs = collect_eval_outputs(
                model=model,
                data_loader=val_loader,
                dataset=data_bundle.val_dataset,
                device=device,
                training_mode=config.training_mode,
                delta_t_mode=config.stream_delta_t_mode,
            )
        val_search_space = build_threshold_search_space(
            candidate_thresholds=val_threshold_candidates,
            labels=val_outputs["labels"],
            probs=val_outputs["probs"],
        )
        val_metrics = select_best_threshold_metrics(
            labels=val_outputs["labels"],
            probs=val_outputs["probs"],
            candidate_thresholds=val_threshold_candidates,
        )
        selection_metrics = val_metrics
        if config.checkpoint_selection_mode == "streaming":
            selection_metrics = evaluate_streaming_checkpoint_candidates(
                model=model,
                data_bundle=data_bundle,
                config=config,
                device=device,
                decision_threshold_candidates=val_threshold_candidates,
                sigma_values=checkpoint_sigma_values,
                lambda_values=checkpoint_lambda_values,
            )
        print(
            f"Epoch {epoch + 1}/{config.epochs} | "
            f"train_loss={train_loss:.6f} | "
            f"val_best_threshold={val_metrics['best_threshold']:.6f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_precision={val_metrics['precision']:.4f} | "
            f"val_recall={val_metrics['recall']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"val_auroc={val_metrics['auroc']:.4f} | "
            f"val_fpr={val_metrics['fpr']:.4f}"
        )
        if config.checkpoint_selection_mode == "streaming":
            print(
                f"Epoch {epoch + 1}/{config.epochs} checkpoint_stream | "
                f"sigma={float(selection_metrics['sigma_multiplier']):.3f} | "
                f"lambda={float(selection_metrics['lambda_gate']):.3f} | "
                f"threshold={float(selection_metrics['decision_threshold']):.6f} | "
                f"acc={float(selection_metrics['accuracy']):.4f} | "
                f"precision={float(selection_metrics['precision']):.4f} | "
                f"recall={float(selection_metrics['recall']):.4f} | "
                f"f1={float(selection_metrics['f1']):.4f} | "
                f"auroc={float(selection_metrics['auroc']):.4f} | "
                f"fpr={float(selection_metrics['fpr']):.4f} | "
                f"pruning={float(selection_metrics['pruning_ratio']):.4f}"
            )
        print(f"Epoch {epoch + 1}/{config.epochs} threshold_search_space={val_search_space}")
        val_score = (
            float(selection_metrics["f1"]),
            float(selection_metrics["auroc"]),
            float(selection_metrics["recall"]),
            float(selection_metrics["precision"]),
            -float(selection_metrics["fpr"]),
        )
        if is_validation_score_improved(
            current_score=val_score,
            best_score=best_val_score,
            min_delta=config.early_stopping_min_delta,
        ):
            best_val_score = val_score
            best_state_dict = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            print(f"Epoch {epoch + 1}/{config.epochs} checkpoint=updated")
        else:
            epochs_without_improvement += 1
            print(
                f"Epoch {epoch + 1}/{config.epochs} checkpoint=kept "
                f"(epochs_without_improvement={epochs_without_improvement})"
            )
        if (
            config.early_stopping_patience > 0
            and (epoch + 1) >= max(config.early_stopping_min_epochs, 1)
            and epochs_without_improvement >= config.early_stopping_patience
        ):
            print(
                f"Early stopping triggered at epoch {epoch + 1} | "
                f"best_epoch={best_epoch} | patience={config.early_stopping_patience}"
            )
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        model.to(device)
        print(f"Loaded best validation checkpoint from epoch {best_epoch}")

    if config.training_mode == "target_node" and len(val_segment_loaders) > 1:
        best_val_outputs = collect_eval_outputs_segmented(
            model=model,
            data_loaders=val_segment_loaders,
            dataset=data_bundle.val_dataset,
            device=device,
            delta_t_mode=config.stream_delta_t_mode,
        )
    else:
        best_val_outputs = collect_eval_outputs(
            model=model,
            data_loader=val_loader,
            dataset=data_bundle.val_dataset,
            device=device,
            training_mode=config.training_mode,
            delta_t_mode=config.stream_delta_t_mode,
        )
    raw_best_validation_threshold_metrics = select_best_threshold_metrics(
        labels=best_val_outputs["labels"],
        probs=best_val_outputs["probs"],
        candidate_thresholds=val_threshold_candidates,
    )
    temperature_scaling_result: Dict[str, float | bool | str]
    scaled_best_validation_threshold_metrics: Dict[str, float] | None = None
    calibrated_val_probs: List[float] | None = None
    calibrated_val_logit_margins: List[float] | None = None
    if config.enable_temperature_scaling:
        temperature_scaling_result = fit_temperature_scaling(
            labels=best_val_outputs["labels"],
            logit_margins=best_val_outputs["logit_margins"],
            max_iter=config.temperature_max_iter,
        )
        if bool(temperature_scaling_result.get("applied", False)):
            calibrated_val_probs = apply_temperature_to_logit_margins(
                logit_margins=best_val_outputs["logit_margins"],
                temperature=float(temperature_scaling_result["temperature"]),
            )
            calibrated_val_logit_margins = [
                float(margin) / float(temperature_scaling_result["temperature"])
                for margin in best_val_outputs["logit_margins"]
            ]
            scaled_best_validation_threshold_metrics = select_best_threshold_metrics(
                labels=best_val_outputs["labels"],
                probs=calibrated_val_probs,
                candidate_thresholds=val_threshold_candidates,
            )
    else:
        temperature_scaling_result = {
            "enabled": False,
            "applied": False,
            "temperature": 1.0,
            "raw_nll": compute_binary_nll_from_logit_margins(
                labels=best_val_outputs["labels"],
                logit_margins=best_val_outputs["logit_margins"],
                temperature=1.0,
            ),
            "scaled_nll": compute_binary_nll_from_logit_margins(
                labels=best_val_outputs["labels"],
                logit_margins=best_val_outputs["logit_margins"],
                temperature=1.0,
            ),
            "raw_brier": compute_brier_score(labels=best_val_outputs["labels"], probs=best_val_outputs["probs"]),
            "scaled_brier": compute_brier_score(labels=best_val_outputs["labels"], probs=best_val_outputs["probs"]),
            "reason": "disabled",
        }

    temperature_scaling_active = bool(temperature_scaling_result.get("applied", False))
    validation_variants = [
        {
            "calibration_mode": "uncalibrated",
            "temperature": 1.0,
            "probs": best_val_outputs["probs"],
            "logit_margins": best_val_outputs["logit_margins"],
            "threshold_metrics": raw_best_validation_threshold_metrics,
        }
    ]
    if temperature_scaling_active and calibrated_val_probs is not None and calibrated_val_logit_margins is not None:
        validation_variants.append(
            {
                "calibration_mode": "temperature_scaled",
                "temperature": float(temperature_scaling_result["temperature"]),
                "probs": calibrated_val_probs,
                "logit_margins": calibrated_val_logit_margins,
                "threshold_metrics": scaled_best_validation_threshold_metrics,
            }
        )

    print("\n=== Temperature Scaling Audit ===")
    for line in build_temperature_scaling_audit(
        result=temperature_scaling_result,
        raw_threshold_metrics=raw_best_validation_threshold_metrics,
        scaled_threshold_metrics=scaled_best_validation_threshold_metrics,
    ):
        print(line)

    print("\n=== Best Validation Probability Audit (Raw) ===")
    for line in build_probability_audit(
        labels=best_val_outputs["labels"],
        probs=best_val_outputs["probs"],
        threshold=float(raw_best_validation_threshold_metrics["best_threshold"]),
        title="Validation Probability Audit (Raw):",
    ):
        print(line)
    print("\n=== Best Validation Logit Margin Audit (Raw) ===")
    for line in build_logit_margin_audit(
        labels=best_val_outputs["labels"],
        logit_margins=best_val_outputs["logit_margins"],
        probability_threshold=float(raw_best_validation_threshold_metrics["best_threshold"]),
        title="Validation Logit Margin Audit (Raw):",
    ):
        print(line)
    print("\n=== Best Validation Consistency Audit (Raw) ===")
    for line in build_probability_margin_consistency_audit(
        probs=best_val_outputs["probs"],
        logit_margins=best_val_outputs["logit_margins"],
        probability_threshold=float(raw_best_validation_threshold_metrics["best_threshold"]),
        title="Validation Probability-Margin Consistency Audit (Raw):",
    ):
        print(line)
    print(
        "Validation Selected Threshold (Raw): "
        f"threshold={raw_best_validation_threshold_metrics['best_threshold']:.6f} "
        f"acc={raw_best_validation_threshold_metrics['accuracy']:.4f} "
        f"precision={raw_best_validation_threshold_metrics['precision']:.4f} "
        f"recall={raw_best_validation_threshold_metrics['recall']:.4f} "
        f"f1={raw_best_validation_threshold_metrics['f1']:.4f} "
        f"auroc={raw_best_validation_threshold_metrics['auroc']:.4f} "
        f"fpr={raw_best_validation_threshold_metrics['fpr']:.4f}"
    )
    if temperature_scaling_active and calibrated_val_probs is not None and calibrated_val_logit_margins is not None:
        assert scaled_best_validation_threshold_metrics is not None
        print("\n=== Best Validation Probability Audit (Temperature Scaled) ===")
        for line in build_probability_audit(
            labels=best_val_outputs["labels"],
            probs=calibrated_val_probs,
            threshold=float(scaled_best_validation_threshold_metrics["best_threshold"]),
            title="Validation Probability Audit (Temperature Scaled):",
        ):
            print(line)
        print("\n=== Best Validation Logit Margin Audit (Temperature Scaled) ===")
        for line in build_logit_margin_audit(
            labels=best_val_outputs["labels"],
            logit_margins=calibrated_val_logit_margins,
            probability_threshold=float(scaled_best_validation_threshold_metrics["best_threshold"]),
            title="Validation Logit Margin Audit (Temperature Scaled):",
        ):
            print(line)
        print("\n=== Best Validation Consistency Audit (Temperature Scaled) ===")
        for line in build_probability_margin_consistency_audit(
            probs=calibrated_val_probs,
            logit_margins=calibrated_val_logit_margins,
            probability_threshold=float(scaled_best_validation_threshold_metrics["best_threshold"]),
            title="Validation Probability-Margin Consistency Audit (Temperature Scaled):",
        ):
            print(line)
        print(
            "Validation Selected Threshold (Temperature Scaled): "
            f"threshold={scaled_best_validation_threshold_metrics['best_threshold']:.6f} "
            f"acc={scaled_best_validation_threshold_metrics['accuracy']:.4f} "
            f"precision={scaled_best_validation_threshold_metrics['precision']:.4f} "
            f"recall={scaled_best_validation_threshold_metrics['recall']:.4f} "
            f"f1={scaled_best_validation_threshold_metrics['f1']:.4f} "
            f"auroc={scaled_best_validation_threshold_metrics['auroc']:.4f} "
            f"fpr={scaled_best_validation_threshold_metrics['fpr']:.4f}"
        )

    print("\n=== Offline Threshold Profiling & Validation Selection ===")
    validation_results: List[Dict[str, float | str]] = []
    validation_eval_specs = build_unified_eval_specs(config, data_bundle, "val")
    base_decision_thresholds = resolve_decision_thresholds(config)
    sigma_values = resolve_sigma_multipliers(config)
    lambda_values = resolve_lambda_gates(config)
    profiled_thresholds: Dict[float, Tuple[Tensor, Tensor]] = {}
    print(
        f"stream_delta_t_mode={config.stream_delta_t_mode} | "
        f"sigma_values={sigma_values} | lambda_values={lambda_values}"
    )

    for sigma_index, sigma_multiplier in enumerate(sigma_values):
        threshold_p_tensor, threshold_t_tensor = profile_thresholds(
            model=model,
            dataset=data_bundle.profiling_dataset,
            normal_indices=data_bundle.profiling_indices,
            device=device,
            sigma_multiplier=sigma_multiplier,
            delta_t_mode=config.stream_delta_t_mode,
        )
        profiled_thresholds[float(sigma_multiplier)] = (threshold_p_tensor, threshold_t_tensor)
        print(
            f"\n--- Threshold Profile | sigma={sigma_multiplier:.3f} --- "
            f"threshold_p mean={threshold_p_tensor.mean().item():.6f}, "
            f"threshold_t mean={threshold_t_tensor.mean().item():.6f}"
        )

        for lambda_index, lambda_gate in enumerate(lambda_values):
            for eval_spec_index, eval_spec in enumerate(validation_eval_specs):
                attack_label = str(eval_spec["attack_file"])
                print(
                    f"\n--- Validation Streaming Eval | attack={attack_label} "
                    f"sigma={sigma_multiplier:.3f} lambda={lambda_gate:.3f} dt_mode={config.stream_delta_t_mode} ---"
                )
                stream_outputs = collect_stream_outputs(
                    model=model,
                    dataset=data_bundle.val_dataset,
                    eval_indices=eval_spec["eval_indices"],
                    eval_segments=eval_spec["eval_segments"],
                    threshold_p_tensor=threshold_p_tensor,
                    threshold_t_tensor=threshold_t_tensor,
                    lambda_gate=lambda_gate,
                    enable_local_update=config.enable_local_update,
                    warmup_steps=config.warmup_steps,
                    alpha=config.alpha,
                    device=device,
                    stream_delta_t_mode=config.stream_delta_t_mode,
                )
                ratios = {
                    "safe_skip_ratio": float(stream_outputs["safe_skip_ratio"]),
                    "local_update_ratio": float(stream_outputs["local_update_ratio"]),
                    "full_recompute_ratio": float(stream_outputs["full_recompute_ratio"]),
                    "warmup_ratio": float(stream_outputs["warmup_ratio"]),
                    "pruning_ratio": float(stream_outputs["pruning_ratio"]),
                }
                labels = [int(label) for label in stream_outputs["labels"]]
                streaming_variants = build_streaming_calibration_variants(
                    stream_outputs=stream_outputs,
                    temperature_scaling_result=temperature_scaling_result,
                    temperature_scaling_active=temperature_scaling_active,
                )

                print_stream_audit = sigma_index == 0 and lambda_index == 0 and eval_spec_index == 0
                for variant in streaming_variants:
                    calibration_mode = str(variant["calibration_mode"])
                    variant_probs = [float(prob) for prob in variant["probs"]]
                    variant_logit_margins = [float(margin) for margin in variant["logit_margins"]]
                    mode_label = "Raw" if calibration_mode == "uncalibrated" else "Temperature Scaled"
                    classifier_threshold_metrics = (
                        raw_best_validation_threshold_metrics
                        if calibration_mode == "uncalibrated"
                        else scaled_best_validation_threshold_metrics
                    )
                    threshold_candidates = list(base_decision_thresholds)
                    if classifier_threshold_metrics is not None:
                        threshold_candidates.append(float(classifier_threshold_metrics["best_threshold"]))
                    if print_stream_audit:
                        audit_threshold = float(
                            classifier_threshold_metrics["best_threshold"]
                            if classifier_threshold_metrics is not None
                            else threshold_candidates[0]
                        )
                        print(f"\n=== Validation Streaming Probability Audit ({mode_label}) ===")
                        for line in build_probability_audit(
                            labels=labels,
                            probs=variant_probs,
                            threshold=audit_threshold,
                            title=f"Validation Streaming Probability Audit ({mode_label}):",
                        ):
                            print(line)
                        print(f"\n=== Validation Streaming Logit Margin Audit ({mode_label}) ===")
                        for line in build_logit_margin_audit(
                            labels=labels,
                            logit_margins=variant_logit_margins,
                            probability_threshold=audit_threshold,
                            title=f"Validation Streaming Logit Margin Audit ({mode_label}):",
                        ):
                            print(line)
                        print(f"\n=== Validation Streaming Consistency Audit ({mode_label}) ===")
                        for line in build_probability_margin_consistency_audit(
                            probs=variant_probs,
                            logit_margins=variant_logit_margins,
                            probability_threshold=audit_threshold,
                            title=f"Validation Streaming Probability-Margin Consistency Audit ({mode_label}):",
                        ):
                            print(line)

                    threshold_metrics = select_best_threshold_metrics_with_fpr_constraint(
                        labels=labels,
                        probs=variant_probs,
                        candidate_thresholds=threshold_candidates,
                        max_fpr=config.max_validation_fpr,
                        min_recall=config.min_validation_recall,
                    )
                    decision_threshold = float(threshold_metrics["best_threshold"])
                    metrics = score_stream_outputs(
                        labels=labels,
                        probs=variant_probs,
                        decision_threshold=decision_threshold,
                        ratios=ratios,
                    )
                    metrics["sigma_multiplier"] = float(sigma_multiplier)
                    metrics["lambda_gate"] = float(lambda_gate)
                    metrics["stream_delta_t_mode"] = config.stream_delta_t_mode
                    metrics["decision_threshold"] = decision_threshold
                    metrics["calibration_mode"] = calibration_mode
                    metrics["temperature"] = float(variant["temperature"])
                    metrics["validation_selected_threshold"] = decision_threshold
                    metrics["is_validation_selected"] = True
                    metrics["temperature_scaling_applied"] = temperature_scaling_active
                    metrics["validation_nll_before"] = float(temperature_scaling_result.get("raw_nll", float("nan")))
                    metrics["validation_nll_after"] = float(temperature_scaling_result.get("scaled_nll", float("nan")))
                    metrics["validation_brier_before"] = float(temperature_scaling_result.get("raw_brier", float("nan")))
                    metrics["validation_brier_after"] = float(temperature_scaling_result.get("scaled_brier", float("nan")))
                    metrics["evaluation_split"] = "validation"
                    metrics["hyperparam_selection"] = "candidate_grid"
                    metrics["selection_split"] = "validation"
                    metrics["full_graph_seconds"] = 0.0
                    metrics["inkstream_seconds"] = 0.0
                    metrics["full_graph_fps"] = 0.0
                    metrics["inkstream_fps"] = 0.0
                    metrics["speedup"] = 0.0
                    metrics["attack_file"] = attack_label
                    validation_results.append(metrics)
                    print(
                        f"validation_candidate attack={attack_label} mode={calibration_mode} lambda={lambda_gate:.3f} "
                        f"threshold={decision_threshold:.6f} sigma={sigma_multiplier:.3f} "
                        f"dt_mode={config.stream_delta_t_mode} | "
                        f"acc={metrics['accuracy']:.4f} precision={metrics['precision']:.4f} "
                        f"recall={metrics['recall']:.4f} f1={metrics['f1']:.4f} "
                        f"auroc={metrics['auroc']:.4f} fpr={metrics['fpr']:.4f} "
                        f"safe_skip={metrics['safe_skip_ratio']:.4f} "
                        f"local_update={metrics['local_update_ratio']:.4f} "
                        f"full_recompute={metrics['full_recompute_ratio']:.4f} "
                        f"pruning={metrics['pruning_ratio']:.4f}"
                    )

    validation_selected_rows = select_validation_configs_by_mode(validation_results)
    print("\n=== Validation-Selected Configs ===")
    print(format_results_table(validation_selected_rows))

    print("\n=== Final Test Evaluation (Validation-Selected Configs Only) ===")
    all_results: List[Dict[str, float | str]] = []
    validation_eval_specs = build_unified_eval_specs(config, data_bundle, "val")
    test_eval_specs = build_unified_eval_specs(config, data_bundle, "test")
    validation_eval_specs_by_attack = {
        str(spec["attack_file"]): spec
        for spec in validation_eval_specs
    }
    for selected_index, selected_config in enumerate(validation_selected_rows):
        sigma_multiplier = float(selected_config["sigma_multiplier"])
        lambda_gate = float(selected_config["lambda_gate"])
        decision_threshold = float(selected_config["decision_threshold"])
        calibration_mode = str(selected_config.get("calibration_mode", "uncalibrated"))
        threshold_pair = profiled_thresholds.get(sigma_multiplier)
        if threshold_pair is None:
            threshold_pair = profile_thresholds(
                model=model,
                dataset=data_bundle.profiling_dataset,
                normal_indices=data_bundle.profiling_indices,
                device=device,
                sigma_multiplier=sigma_multiplier,
                delta_t_mode=config.stream_delta_t_mode,
            )
        threshold_p_tensor, threshold_t_tensor = threshold_pair

        for eval_spec_index, test_spec in enumerate(test_eval_specs):
            attack_label = str(test_spec["attack_file"])
            validation_spec = validation_eval_specs_by_attack.get(attack_label, validation_eval_specs[0])
            print(
                f"\n--- Final Test Eval | attack={attack_label} mode={calibration_mode} "
                f"sigma={sigma_multiplier:.3f} lambda={lambda_gate:.3f} threshold={decision_threshold:.6f} ---"
            )
            throughput = measure_pure_compute_throughput(
                model=model,
                dataset=data_bundle.test_dataset,
                eval_indices=test_spec["eval_indices"],
                eval_segments=test_spec["eval_segments"],
                threshold_p_tensor=threshold_p_tensor,
                threshold_t_tensor=threshold_t_tensor,
                lambda_gate=lambda_gate,
                enable_local_update=config.enable_local_update,
                warmup_steps=config.warmup_steps,
                alpha=config.alpha,
                device=device,
                frames_to_measure=config.throughput_frames,
                warmup_frames=config.throughput_warmup,
                stream_delta_t_mode=config.stream_delta_t_mode,
            )
            test_stream_outputs = collect_stream_outputs(
                model=model,
                dataset=data_bundle.test_dataset,
                eval_indices=test_spec["eval_indices"],
                eval_segments=test_spec["eval_segments"],
                threshold_p_tensor=threshold_p_tensor,
                threshold_t_tensor=threshold_t_tensor,
                lambda_gate=lambda_gate,
                enable_local_update=config.enable_local_update,
                warmup_steps=config.warmup_steps,
                alpha=config.alpha,
                device=device,
                stream_delta_t_mode=config.stream_delta_t_mode,
            )
            test_ratios = {
                "safe_skip_ratio": float(test_stream_outputs["safe_skip_ratio"]),
                "local_update_ratio": float(test_stream_outputs["local_update_ratio"]),
                "full_recompute_ratio": float(test_stream_outputs["full_recompute_ratio"]),
                "warmup_ratio": float(test_stream_outputs["warmup_ratio"]),
                "pruning_ratio": float(test_stream_outputs["pruning_ratio"]),
            }
            test_labels = [int(label) for label in test_stream_outputs["labels"]]
            test_variants = build_streaming_calibration_variants(
                stream_outputs=test_stream_outputs,
                temperature_scaling_result=temperature_scaling_result,
                temperature_scaling_active=temperature_scaling_active,
            )
            selected_test_variant = next(
                (variant for variant in test_variants if str(variant["calibration_mode"]) == calibration_mode),
                test_variants[0],
            )
            test_variant_probs = [float(prob) for prob in selected_test_variant["probs"]]
            test_variant_logit_margins = [float(margin) for margin in selected_test_variant["logit_margins"]]

            val_stream_outputs = collect_stream_outputs(
                model=model,
                dataset=data_bundle.val_dataset,
                eval_indices=validation_spec["eval_indices"],
                eval_segments=validation_spec["eval_segments"],
                threshold_p_tensor=threshold_p_tensor,
                threshold_t_tensor=threshold_t_tensor,
                lambda_gate=lambda_gate,
                enable_local_update=config.enable_local_update,
                warmup_steps=config.warmup_steps,
                alpha=config.alpha,
                device=device,
                stream_delta_t_mode=config.stream_delta_t_mode,
            )
            val_ratios = {
                "safe_skip_ratio": float(val_stream_outputs["safe_skip_ratio"]),
                "local_update_ratio": float(val_stream_outputs["local_update_ratio"]),
                "full_recompute_ratio": float(val_stream_outputs["full_recompute_ratio"]),
                "warmup_ratio": float(val_stream_outputs["warmup_ratio"]),
                "pruning_ratio": float(val_stream_outputs["pruning_ratio"]),
            }
            val_variants = build_streaming_calibration_variants(
                stream_outputs=val_stream_outputs,
                temperature_scaling_result=temperature_scaling_result,
                temperature_scaling_active=temperature_scaling_active,
            )
            selected_val_variant = next(
                (variant for variant in val_variants if str(variant["calibration_mode"]) == calibration_mode),
                val_variants[0],
            )
            validation_metrics = score_stream_outputs(
                labels=val_stream_outputs["labels"],
                probs=selected_val_variant["probs"],
                decision_threshold=decision_threshold,
                ratios=val_ratios,
            )

            mode_label = "Raw" if calibration_mode == "uncalibrated" else "Temperature Scaled"
            if attack_label == combined_attack_label(config):
                print(f"\n=== Final Test Probability Audit ({mode_label}) ===")
                for line in build_probability_audit(
                    labels=test_labels,
                    probs=test_variant_probs,
                    threshold=decision_threshold,
                    title=f"Final Test Probability Audit ({mode_label}):",
                ):
                    print(line)
                print(f"\n=== Final Test Logit Margin Audit ({mode_label}) ===")
                for line in build_logit_margin_audit(
                    labels=test_labels,
                    logit_margins=test_variant_logit_margins,
                    probability_threshold=decision_threshold,
                    title=f"Final Test Logit Margin Audit ({mode_label}):",
                ):
                    print(line)
                print(f"\n=== Final Test Consistency Audit ({mode_label}) ===")
                for line in build_probability_margin_consistency_audit(
                    probs=test_variant_probs,
                    logit_margins=test_variant_logit_margins,
                    probability_threshold=decision_threshold,
                    title=f"Final Test Probability-Margin Consistency Audit ({mode_label}):",
                ):
                    print(line)

            metrics = score_stream_outputs(
                labels=test_labels,
                probs=test_variant_probs,
                decision_threshold=decision_threshold,
                ratios=test_ratios,
            )
            metrics["sigma_multiplier"] = sigma_multiplier
            metrics["lambda_gate"] = lambda_gate
            metrics["stream_delta_t_mode"] = config.stream_delta_t_mode
            metrics["decision_threshold"] = decision_threshold
            metrics["calibration_mode"] = calibration_mode
            metrics["temperature"] = float(selected_test_variant["temperature"])
            metrics["validation_selected_threshold"] = decision_threshold
            metrics["is_validation_selected"] = True
            metrics["temperature_scaling_applied"] = temperature_scaling_active
            metrics["validation_nll_before"] = float(temperature_scaling_result.get("raw_nll", float("nan")))
            metrics["validation_nll_after"] = float(temperature_scaling_result.get("scaled_nll", float("nan")))
            metrics["validation_brier_before"] = float(temperature_scaling_result.get("raw_brier", float("nan")))
            metrics["validation_brier_after"] = float(temperature_scaling_result.get("scaled_brier", float("nan")))
            metrics["evaluation_split"] = "test"
            metrics["selection_split"] = "validation"
            metrics["hyperparam_selection"] = "validation_selected"
            metrics["threshold_selection"] = "validation_selected"
            metrics["threshold_diagnosis"] = str(selected_config.get("threshold_diagnosis", "unknown"))
            metrics["validation_accuracy"] = float(validation_metrics.get("accuracy", float("nan")))
            metrics["validation_precision"] = float(validation_metrics.get("precision", float("nan")))
            metrics["validation_recall"] = float(validation_metrics.get("recall", float("nan")))
            metrics["validation_f1"] = float(validation_metrics.get("f1", float("nan")))
            metrics["validation_auroc"] = float(validation_metrics.get("auroc", float("nan")))
            metrics["validation_fpr"] = float(validation_metrics.get("fpr", float("nan")))
            metrics["validation_pruning_ratio"] = float(validation_metrics.get("pruning_ratio", float("nan")))
            metrics["attack_file"] = attack_label
            metrics.update(throughput)
            all_results.append(metrics)
            print(
                f"test_selected[{selected_index}:{eval_spec_index}] attack={attack_label} "
                f"mode={calibration_mode} lambda={lambda_gate:.3f} "
                f"threshold={decision_threshold:.6f} sigma={sigma_multiplier:.3f} "
                f"dt_mode={config.stream_delta_t_mode} | "
                f"acc={metrics['accuracy']:.4f} precision={metrics['precision']:.4f} "
                f"recall={metrics['recall']:.4f} f1={metrics['f1']:.4f} "
                f"auroc={metrics['auroc']:.4f} fpr={metrics['fpr']:.4f} "
                f"safe_skip={metrics['safe_skip_ratio']:.4f} "
                f"local_update={metrics['local_update_ratio']:.4f} "
                f"full_recompute={metrics['full_recompute_ratio']:.4f} "
                f"pruning={metrics['pruning_ratio']:.4f} "
                f"full_fps={metrics['full_graph_fps']:.2f} ink_fps={metrics['inkstream_fps']:.2f} "
                f"speedup={metrics['speedup']:.4f}"
            )

    return all_results


def run_batch_file_protocol(
    config: MainConfig,
    device: torch.device,
    output_dir: Path,
) -> List[Dict[str, float | str]]:
    selected_rows: List[Dict[str, float | str]] = []

    for attack_file in config.attack_files:
        print(f"\n================ Attack: {attack_file} ================")
        attack_config = MainConfig(**{**asdict(config), "split_mode": "file_protocol", "attack_file": attack_file})
        data_bundle = prepare_file_protocol_data(attack_config)
        attack_output_dir = attack_artifact_dir(output_dir, attack_file)
        model = build_model(config=attack_config, device=device)
        run_config = attack_config
        if config.eval_only:
            checkpoint_path = attack_output_dir / "dual_stream_ids.pt"
            print(f"eval_only=True | loading checkpoint: {checkpoint_path}")
            load_checkpoint_into_model(model=model, checkpoint_path=checkpoint_path, device=device)
            run_config = clone_config(attack_config, epochs=0, eval_only=True)

        attack_results = run_single_experiment(
            config=run_config,
            model=model,
            data_bundle=data_bundle,
            device=device,
        )
        best_results = finalize_selected_results_by_mode(attack_results, attack_file=attack_file)
        save_run_config(output_dir=attack_output_dir, config=run_config)
        save_result_artifacts(output_dir=attack_output_dir, all_results=attack_results, model=model)
        if best_results:
            selected_rows.extend(best_results)
            print("\n=== Best Threshold For Attack ===")
            for best_result in best_results:
                print(format_single_result_line(best_result))

    print("\n=== Batch Summary Table (Selected Thresholds) ===")
    print(format_results_table(selected_rows))
    return selected_rows


def build_model(config: MainConfig, device: torch.device) -> DualStreamIDS:
    return DualStreamIDS(
        DualStreamIDSConfig(
            cnn_channels=config.cnn_channels,
            hidden_dim=config.hidden_dim,
            num_classes=2,
        )
    ).to(device)


def clone_config(config: MainConfig, **overrides: object) -> MainConfig:
    return MainConfig(**{**asdict(config), **overrides})


def combined_attack_label(config: MainConfig) -> str:
    return "ALL_ATTACKS"


def attack_artifact_dir(root_dir: Path, attack_file: str) -> Path:
    return root_dir / Path(attack_file).stem


def load_checkpoint_into_model(model: DualStreamIDS, checkpoint_path: Path, device: torch.device) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)


def save_run_config(output_dir: Path, config: MainConfig) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(asdict(config), handle, indent=2, ensure_ascii=False)


def save_result_artifacts(
    output_dir: Path,
    all_results: Sequence[Dict[str, float | str]],
    model: DualStreamIDS | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if model is not None:
        torch.save(model.state_dict(), output_dir / "dual_stream_ids.pt")
    with (output_dir / "evaluation_results.json").open("w", encoding="utf-8") as handle:
        json.dump(list(all_results), handle, indent=2, ensure_ascii=False)
    if all_results:
        fieldnames = list(all_results[0].keys())
        with (output_dir / "evaluation_results.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)


def run_single_config(
    config: MainConfig,
    device: torch.device,
    output_dir: Path,
) -> List[Dict[str, float | str]]:
    set_seed(config.seed)
    print(f"Seed: {config.seed}")

    model: DualStreamIDS | None = None

    if config.split_mode == "batch_file_protocol":
        all_results = run_batch_file_protocol(config=config, device=device, output_dir=output_dir)
    else:
        data_bundle = prepare_experiment_data(config)
        model = build_model(config=config, device=device)
        run_config = config
        if config.eval_only:
            checkpoint_path = output_dir / "dual_stream_ids.pt"
            print(f"eval_only=True | loading checkpoint: {checkpoint_path}")
            load_checkpoint_into_model(model=model, checkpoint_path=checkpoint_path, device=device)
            run_config = clone_config(config, epochs=0, eval_only=True)
        all_results = run_single_experiment(
            config=run_config,
            model=model,
            data_bundle=data_bundle,
            device=device,
        )
        attack_label = None
        if config.split_mode == "file_protocol":
            attack_label = config.attack_file
        elif config.split_mode == "unified_file_protocol":
            attack_label = combined_attack_label(config)
        selected_results = finalize_selected_results_by_mode(all_results, attack_file=attack_label)
        if selected_results:
            print("\n=== Final Selected Threshold ===")
            for selected_result in selected_results:
                print(format_single_result_line(selected_result))
            all_results = selected_results

    seeded_results = [dict(row, seed=int(config.seed)) for row in all_results]
    save_run_config(output_dir=output_dir, config=config)
    save_result_artifacts(output_dir=output_dir, all_results=seeded_results, model=model)
    print(f"\nArtifacts saved to: {output_dir.resolve()}")
    return seeded_results


def build_seed_summary_rows(
    seed_results: Dict[int, Sequence[Dict[str, float | str]]],
) -> List[Dict[str, float | str]]:
    metric_names = [
        "temperature",
        "sigma_multiplier",
        "lambda_gate",
        "decision_threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc",
        "fpr",
        "safe_skip_ratio",
        "local_update_ratio",
        "full_recompute_ratio",
        "pruning_ratio",
        "speedup",
    ]
    rows_by_attack: Dict[Tuple[str, str], List[Dict[str, float | str]]] = {}
    for seed, rows in seed_results.items():
        for row in rows:
            attack_key = str(row.get("attack_file", "single_run"))
            calibration_mode = str(row.get("calibration_mode", "uncalibrated"))
            rows_by_attack.setdefault((attack_key, calibration_mode), []).append(dict(row, seed=seed))

    summary_rows: List[Dict[str, float | str]] = []
    for (attack_key, calibration_mode), rows in sorted(rows_by_attack.items(), key=lambda item: item[0]):
        summary_row: Dict[str, float | str] = {
            "attack_file": attack_key,
            "calibration_mode": calibration_mode,
            "num_seeds": len(rows),
            "seeds": ",".join(str(int(row["seed"])) for row in sorted(rows, key=lambda row: int(row["seed"]))),
        }
        diagnoses = [str(row.get("threshold_diagnosis", "")) for row in rows if row.get("threshold_diagnosis")]
        selections = [str(row.get("threshold_selection", "")) for row in rows if row.get("threshold_selection")]
        summary_row["threshold_diagnosis_mode"] = max(set(diagnoses), key=diagnoses.count) if diagnoses else ""
        summary_row["threshold_selection_mode"] = max(set(selections), key=selections.count) if selections else ""

        for metric_name in metric_names:
            values = [float(row[metric_name]) for row in rows if metric_name in row]
            if not values:
                continue
            summary_row[f"{metric_name}_mean"] = float(statistics.mean(values))
            summary_row[f"{metric_name}_std"] = float(statistics.pstdev(values)) if len(values) > 1 else 0.0
            summary_row[f"{metric_name}_var"] = float(statistics.pvariance(values)) if len(values) > 1 else 0.0
        summary_rows.append(summary_row)
    return summary_rows


def format_seed_summary_table(rows: Sequence[Dict[str, float | str]]) -> str:
    if not rows:
        return "(empty)"

    columns = [
        "attack_file",
        "calibration_mode",
        "num_seeds",
        "seeds",
        "temperature_mean",
        "temperature_std",
        "sigma_multiplier_mean",
        "sigma_multiplier_std",
        "lambda_gate_mean",
        "lambda_gate_std",
        "decision_threshold_mean",
        "decision_threshold_std",
        "accuracy_mean",
        "accuracy_std",
        "precision_mean",
        "precision_std",
        "recall_mean",
        "recall_std",
        "f1_mean",
        "f1_std",
        "auroc_mean",
        "auroc_std",
        "fpr_mean",
        "fpr_std",
        "speedup_mean",
        "speedup_std",
        "threshold_diagnosis_mode",
    ]

    def stringify(value: object, column: str) -> str:
        if isinstance(value, float):
            if (
                "decision_threshold" in column
                or "temperature" in column
                or "sigma_multiplier" in column
                or "lambda_gate" in column
            ):
                return f"{value:.6f}"
            return f"{value:.4f}"
        return str(value)

    widths = {
        column: max(len(column), max(len(stringify(row.get(column, ""), column)) for row in rows))
        for column in columns
    }
    header = " | ".join(column.ljust(widths[column]) for column in columns)
    divider = "-+-".join("-" * widths[column] for column in columns)
    body = [
        " | ".join(stringify(row.get(column, ""), column).ljust(widths[column]) for column in columns)
        for row in rows
    ]
    return "\n".join([header, divider, *body])


def main() -> None:
    config = parse_args()

    output_dir = Path(config.artifacts_dir)
    output_dir.mkdir(exist_ok=True)
    log_path = output_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    log_handle = log_path.open("w", encoding="utf-8")
    sys.stdout = TeeStream(original_stdout, log_handle)
    sys.stderr = TeeStream(original_stderr, log_handle)

    try:
        _main_impl(config=config, output_dir=output_dir, log_path=log_path)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_handle.close()


def _main_impl(config: MainConfig, output_dir: Path, log_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Config: {json.dumps(asdict(config), indent=2, ensure_ascii=False)}")
    print(f"Log file: {log_path.resolve()}")
    deduped_seed_sweep = tuple(dict.fromkeys(int(seed) for seed in config.seed_sweep))
    if deduped_seed_sweep:
        print(f"Seed sweep enabled: seeds={list(deduped_seed_sweep)}")
        per_seed_results: Dict[int, Sequence[Dict[str, float | str]]] = {}
        for run_index, seed in enumerate(deduped_seed_sweep, start=1):
            print(f"\n================ Seed Run {run_index}/{len(deduped_seed_sweep)} | seed={seed} ================")
            seed_config = clone_config(config, seed=seed, seed_sweep=())
            seed_output_dir = output_dir / f"seed_{seed}"
            per_seed_results[seed] = run_single_config(
                config=seed_config,
                device=device,
                output_dir=seed_output_dir,
            )
        summary_rows = build_seed_summary_rows(per_seed_results)
        save_result_artifacts(output_dir=output_dir, all_results=summary_rows, model=None)
        with (output_dir / "seed_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary_rows, handle, indent=2, ensure_ascii=False)
        if summary_rows:
            fieldnames = list(summary_rows[0].keys())
            with (output_dir / "seed_summary.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(summary_rows)
        print("\n=== Seed Summary Table ===")
        print(format_seed_summary_table(summary_rows))
        print(f"\nAggregated artifacts saved to: {output_dir.resolve()}")
        return

    run_single_config(config=config, device=device, output_dir=output_dir)


if __name__ == "__main__":
    main()
