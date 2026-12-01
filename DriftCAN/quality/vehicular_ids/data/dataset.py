from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset


PathLike = Union[str, Path]


@dataclass(frozen=True)
class CarHackingDatasetConfig:
    """
    Car-Hacking 数据集配置。

    Attributes:
        root_dir: 数据集根目录，通常为 data/car-hacking。
        include_normal_txt: 是否自动把 normal_run_data.txt 纳入样本。
        include_attack_csv: 是否自动加载 *_dataset.csv 攻击文件。
        sort_unique_ids: 是否按十六进制 ID 排序后再建立 node_idx 映射。
            若为 False，则按首次出现顺序建立映射。
    """

    root_dir: PathLike
    include_normal_txt: bool = True
    include_attack_csv: bool = True
    sort_unique_ids: bool = True


class CarHackingCANDataset(Dataset):
    """
    用于处理车内网 CAN 总线 Car-Hacking 数据集的常规 Dataset。

    每次 __getitem__ 返回：
    - node_idx: int
    - payload_raw: Tensor, shape = [1, 8]
    - delta_t: Tensor, shape = [1, 1]
    - label: int
    - global_edge_index: Tensor, shape = [2, E]

    标签约定：
    - 0: 正常报文
    - 1: 攻击报文
    """

    CSV_COLUMNS: Sequence[str] = ("timestamp", "can_id", "label")

    TXT_PATTERN = re.compile(
        r"Timestamp:\s*(?P<timestamp>\d+\.\d+)\s+"
        r"ID:\s*(?P<can_id>[0-9a-fA-F]+)\s+"
        r"\d+\s+DLC:\s*(?P<dlc>\d+)\s+"
        r"(?P<payload>[0-9a-fA-F ]+)"
    )

    def __init__(
        self,
        config: Optional[CarHackingDatasetConfig] = None,
        file_paths: Optional[Sequence[PathLike]] = None,
        id_to_node_idx: Optional[Dict[str, int]] = None,
        *,
        _parsed_frame: Optional[pd.DataFrame] = None,
    ) -> None:
        super().__init__()

        if config is None and file_paths is None:
            raise ValueError("config 和 file_paths 不能同时为空。")

        self.config = config
        self.file_paths = self._resolve_file_paths(config=config, file_paths=file_paths)

        raw_df = self._load_files(self.file_paths) if _parsed_frame is None else _parsed_frame
        if id_to_node_idx is None:
            self.id_to_node_idx = self._build_id_mapping(
                raw_df["can_id"].tolist(),
                sort_unique_ids=config.sort_unique_ids if config is not None else True,
            )
        else:
            self.id_to_node_idx = dict(id_to_node_idx)
            unknown_ids = sorted(set(raw_df["can_id"].tolist()) - set(self.id_to_node_idx.keys()))
            if unknown_ids:
                raise ValueError(
                    "外部 id_to_node_idx 未覆盖当前数据集中的全部 can_id，"
                    f"缺失 ID 数量={len(unknown_ids)}，示例={unknown_ids[:5]}"
                )
        raw_df["node_idx"] = raw_df["can_id"].map(self.id_to_node_idx).astype("int64")
        raw_df["delta_t"] = self._compute_delta_t(raw_df)
        raw_df["label"] = raw_df["label"].astype("int64")

        self.num_nodes = len(self.id_to_node_idx)
        self.global_edge_index = self._build_fully_connected_edge_index(self.num_nodes)

        payload_values = raw_df[[f"data_{idx}" for idx in range(8)]].to_numpy(dtype="float32")
        node_idx_values = raw_df["node_idx"].to_numpy(dtype="int64")
        delta_t_values = raw_df["delta_t"].to_numpy(dtype="float32")
        timestamp_values = raw_df["timestamp"].to_numpy(dtype="float64")
        label_values = raw_df["label"].to_numpy(dtype="int64")

        """
        shape 约束说明：
        - payload_raw 必须固定为 [N, 1, 8]
        - delta_t 必须固定为 [N, 1, 1]

        这样做虽然比 [N, 8] / [N, 1] 多一维，但能和你后续要求的单样本输出格式完全对齐，
        同时可以减少 DataLoader 拼 batch 时因为 unsqueeze 时机不一致而出现的 shape 漂移。
        """
        self.payload_raw = torch.from_numpy(payload_values / 255.0).view(-1, 1, 8)
        self.delta_t = torch.from_numpy(delta_t_values).view(-1, 1, 1)
        self.timestamps = torch.from_numpy(timestamp_values).view(-1, 1)
        self.node_idx = torch.from_numpy(node_idx_values)
        self.labels = torch.from_numpy(label_values)

    @classmethod
    def from_shared_captures(cls, paths: Sequence[PathLike]) -> List["CarHackingCANDataset"]:
        """Parse each capture once and give all captures the same CAN ID mapping."""
        file_paths = [Path(path).resolve() for path in paths]
        parser = cls.__new__(cls)
        frames = [parser._load_files([path]) for path in file_paths]
        ids = sorted(set().union(*(frame["can_id"].unique() for frame in frames)))
        mapping = {can_id: idx for idx, can_id in enumerate(ids)}
        return [
            cls(file_paths=[path], id_to_node_idx=mapping, _parsed_frame=frame)
            for path, frame in zip(file_paths, frames)
        ]

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, index: int) -> Dict[str, Union[int, Tensor]]:
        return {
            "node_idx": int(self.node_idx[index].item()),
            "payload_raw": self.payload_raw[index].clone(),
            "delta_t": self.delta_t[index].clone(),
            "timestamp": self.timestamps[index].clone(),
            "label": int(self.labels[index].item()),
            "global_edge_index": self.global_edge_index,
        }

    @property
    def num_samples(self) -> int:
        return len(self)

    @property
    def num_attack_samples(self) -> int:
        return int((self.labels == 1).sum().item())

    @property
    def num_normal_samples(self) -> int:
        return int((self.labels == 0).sum().item())

    def get_id_mapping(self) -> Dict[str, int]:
        return dict(self.id_to_node_idx)

    @staticmethod
    def collate_fn(batch: Sequence[Dict[str, Union[int, Tensor]]]) -> Dict[str, Tensor]:
        """
        可选的 DataLoader 拼接函数。

        输出 shape:
        - node_idx: [B]
        - payload_raw: [B, 1, 8]
        - delta_t: [B, 1, 1]
        - timestamp: [B, 1]
        - label: [B]
        - global_edge_index: [2, E]

        注意：
        global_edge_index 是全局静态拓扑，整个 batch 共享同一份。
        因此这里直接取 batch 内第一条样本的 edge_index，而不是重复堆叠。
        """

        node_idx = torch.tensor([int(item["node_idx"]) for item in batch], dtype=torch.long)
        payload_raw = torch.stack([item["payload_raw"] for item in batch], dim=0)
        delta_t = torch.stack([item["delta_t"] for item in batch], dim=0)
        timestamp = torch.stack([item["timestamp"] for item in batch], dim=0)
        label = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
        global_edge_index = batch[0]["global_edge_index"]

        return {
            "node_idx": node_idx,
            "payload_raw": payload_raw,
            "delta_t": delta_t,
            "timestamp": timestamp,
            "label": label,
            "global_edge_index": global_edge_index,
        }

    def _resolve_file_paths(
        self,
        config: Optional[CarHackingDatasetConfig],
        file_paths: Optional[Sequence[PathLike]],
    ) -> List[Path]:
        if file_paths is not None:
            resolved = [Path(path).resolve() for path in file_paths]
            if not resolved:
                raise ValueError("file_paths 不能为空列表。")
            return resolved

        assert config is not None
        root = Path(config.root_dir).resolve()
        if not root.exists():
            raise FileNotFoundError(f"数据目录不存在: {root}")

        resolved: List[Path] = []
        if config.include_attack_csv:
            resolved.extend(sorted(root.glob("*_dataset.csv")))
        if config.include_normal_txt:
            normal_path = root / "normal_run_data.txt"
            if normal_path.exists():
                resolved.append(normal_path)

        if not resolved:
            raise FileNotFoundError(f"在目录 {root} 下未找到可用数据文件。")
        return resolved

    def _load_files(self, file_paths: Iterable[Path]) -> pd.DataFrame:
        frames = []
        for path in file_paths:
            suffix = path.suffix.lower()
            if suffix == ".csv":
                frames.append(self._load_attack_csv(path))
            elif suffix == ".txt":
                frames.append(self._load_normal_txt(path))
            else:
                raise ValueError(f"不支持的文件类型: {path}")

        dataset = pd.concat(frames, ignore_index=True)
        dataset = dataset.sort_values("timestamp", kind="stable").reset_index(drop=True)
        return dataset

    def _load_attack_csv(self, file_path: Path) -> pd.DataFrame:
        records: List[Dict[str, Union[float, str, int]]] = []
        with file_path.open("r", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            for line_number, row in enumerate(reader, start=1):
                if not row:
                    continue
                records.append(self._parse_attack_csv_row(row=row, line_number=line_number, file_path=file_path))

        return pd.DataFrame.from_records(
            records,
            columns=["timestamp", "can_id"] + [f"data_{idx}" for idx in range(8)] + ["label"],
        )

    def _parse_attack_csv_row(
        self,
        row: Sequence[str],
        line_number: int,
        file_path: Path,
    ) -> Dict[str, Union[float, str, int]]:
        """
        解析单行攻击 CSV。

        真实 Car-Hacking 数据并不保证每行都显式给出 8 个数据字节：
        - 当 DLC < 8 时，行内只保留实际出现的字节数
        - 但我们的模型输入要求 payload 固定为 8 字节

        因此这里采用：
        1. 根据 DLC 读取真实有效字节
        2. 若有效字节数不足 8，则在尾部补 0
        3. 若异常多于 8，则截断到 8

        这样可以把变长 CAN 帧统一映射到固定 shape=[8] 的张量，
        同时保留原始有效信息，避免直接假设所有 CSV 都是 8 字节而导致字段错位。
        """
        if len(row) < 5:
            raise ValueError(f"{file_path.name} 第 {line_number} 行字段过少，无法解析: {row}")

        timestamp = float(row[0])
        can_id = row[1].strip().lower()
        dlc = int(row[2])
        label_token = row[-1].strip().upper()
        payload_tokens = [token.strip() for token in row[3:-1]]

        if len(payload_tokens) < dlc:
            raise ValueError(
                f"{file_path.name} 第 {line_number} 行 payload 字节数小于 DLC，"
                f"DLC={dlc}, payload={payload_tokens}"
            )

        payload_tokens = payload_tokens[:dlc]
        payload_values = [int(token, 16) for token in payload_tokens]

        if len(payload_values) < 8:
            payload_values.extend([0] * (8 - len(payload_values)))
        elif len(payload_values) > 8:
            payload_values = payload_values[:8]

        return {
            "timestamp": timestamp,
            "can_id": can_id,
            "data_0": payload_values[0],
            "data_1": payload_values[1],
            "data_2": payload_values[2],
            "data_3": payload_values[3],
            "data_4": payload_values[4],
            "data_5": payload_values[5],
            "data_6": payload_values[6],
            "data_7": payload_values[7],
            "label": 0 if label_token == "R" else 1,
        }

    def _load_normal_txt(self, file_path: Path) -> pd.DataFrame:
        records: List[Dict[str, Union[float, str, int]]] = []
        skipped_lines = 0
        with file_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue

                matched = self.TXT_PATTERN.match(stripped)
                if matched is None:
                    """
                    原始 normal_run_data.txt 中存在极少量残缺行，
                    例如只记录了时间戳却没有完整的 ID / DLC / payload。

                    这些行无法恢复成合法 CAN 帧，强行解析只会中断整批数据处理。
                    因此这里选择安全地跳过，并继续读取后续有效样本。
                    """
                    skipped_lines += 1
                    continue

                payload_tokens = matched.group("payload").split()
                dlc = int(matched.group("dlc"))
                if len(payload_tokens) < dlc:
                    raise ValueError(
                        f"normal_run_data.txt 第 {line_number} 行 payload 字节数小于 DLC，"
                        f"DLC={dlc}, payload={payload_tokens}"
                    )

                payload_tokens = payload_tokens[:dlc]
                if len(payload_tokens) < 8:
                    payload_tokens.extend(["00"] * (8 - len(payload_tokens)))
                elif len(payload_tokens) > 8:
                    payload_tokens = payload_tokens[:8]

                record: Dict[str, Union[float, str, int]] = {
                    "timestamp": float(matched.group("timestamp")),
                    "can_id": matched.group("can_id").lower(),
                    "label": 0,
                }
                for idx, token in enumerate(payload_tokens):
                    record[f"data_{idx}"] = int(token, 16)
                records.append(record)

        if skipped_lines > 0:
            print(f"{file_path.name}: 跳过 {skipped_lines} 行残缺记录。")

        return pd.DataFrame.from_records(records)

    def _build_id_mapping(self, can_ids: Sequence[str], sort_unique_ids: bool) -> Dict[str, int]:
        unique_ids = list(pd.unique(pd.Series(can_ids, dtype="string")))
        if sort_unique_ids:
            unique_ids = sorted(unique_ids, key=lambda value: int(value, 16))
        return {can_id: idx for idx, can_id in enumerate(unique_ids)}

    def _compute_delta_t(self, df: pd.DataFrame) -> pd.Series:
        """
        按 node_idx 分组计算当前报文与该 ID 上一次出现报文的绝对时间差。

        为什么这里必须先按 timestamp 全局排序，再按 node_idx 分组 diff：
        - delta_t 的定义依赖“该 ID 在真实时间线上上一次出现的位置”
        - 如果不先做全局时间排序，那么来自不同文件的拼接顺序可能打乱真实时序
        - 一旦时序被打乱，delta_t 就会被错误放大或缩小，直接影响后续时间流建模

        第一条报文填 0：
        - 每个 node_idx 的首次出现没有前驱样本
        - 使用 fillna(0.0) 可以明确表示“无历史参考”
        """
        grouped = df.groupby("node_idx", sort=False)["timestamp"]
        return grouped.diff().abs().fillna(0.0)

    def _build_fully_connected_edge_index(self, num_nodes: int) -> Tensor:
        """
        构建全局静态全连接图。

        CAN 总线具有广播属性，因此初始拓扑可近似视作任意节点都能影响其它节点。
        这里构建的是带自环的有向全连接图：
        - 节点 i 到节点 j 一条边
        - 包含 i == j 的自环

        edge_index shape 固定为 [2, N*N]。
        """
        node_range = torch.arange(num_nodes, dtype=torch.long)
        src = node_range.repeat_interleave(num_nodes)
        dst = node_range.repeat(num_nodes)
        return torch.stack([src, dst], dim=0)


def build_default_car_hacking_dataset(root_dir: PathLike) -> CarHackingCANDataset:
    config = CarHackingDatasetConfig(root_dir=root_dir)
    return CarHackingCANDataset(config=config)


class MergedCANDataset(Dataset):
    """
    将多个共享同一 node 映射与全局拓扑的 CAN 数据集合并成一个逻辑数据集。

    设计目的：
    - 训练 / 验证 / 测试协议中，需要显式控制“正常样本段”和“攻击样本段”
    - 不能依赖全局时间排序后的隐式偏移
    - 因此这里按传入顺序拼接多个子数据集，保证索引偏移可解释、可控
    """

    def __init__(self, datasets: Sequence[CarHackingCANDataset]) -> None:
        if not datasets:
            raise ValueError("datasets 不能为空。")

        self.datasets = list(datasets)
        self.num_nodes = self.datasets[0].num_nodes
        self.global_edge_index = self.datasets[0].global_edge_index

        for dataset in self.datasets[1:]:
            if dataset.num_nodes != self.num_nodes:
                raise ValueError("MergedCANDataset 要求所有子数据集的 num_nodes 一致。")
            if not torch.equal(dataset.global_edge_index, self.global_edge_index):
                raise ValueError("MergedCANDataset 要求所有子数据集共享同一 global_edge_index。")

        self.offsets: List[int] = []
        running = 0
        for dataset in self.datasets:
            self.offsets.append(running)
            running += len(dataset)
        self.total_length = running
        self.labels = torch.cat([dataset.labels for dataset in self.datasets], dim=0)

    def __len__(self) -> int:
        return self.total_length

    def __getitem__(self, index: int) -> Dict[str, Union[int, Tensor]]:
        if index < 0 or index >= self.total_length:
            raise IndexError(f"索引越界: {index}")

        for dataset, offset in zip(reversed(self.datasets), reversed(self.offsets)):
            if index >= offset:
                return dataset[index - offset]
        raise IndexError(f"无法定位索引: {index}")

    @staticmethod
    def collate_fn(batch: Sequence[Dict[str, Union[int, Tensor]]]) -> Dict[str, Tensor]:
        return CarHackingCANDataset.collate_fn(batch)
