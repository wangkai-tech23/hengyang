from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - torch is required only at runtime
    torch = None


@dataclass(frozen=True)
class RoadPaths:
    road_root: Path
    ambient_dir: Path
    attack_dir: Path
    ambient_metadata: Path
    attack_metadata: Path


def discover_road_paths(explicit_root: str | os.PathLike[str] | None = None) -> RoadPaths:
    candidates = []

    if explicit_root:
        candidates.append(Path(explicit_root))

    env_root = os.getenv("ROAD_ROOT")
    if env_root:
        candidates.append(Path(env_root))

    # Prefer the real extracted ROAD folder over any Mac unzip artifacts.
    candidates.extend(
        [
            Path("data") / "road",
            Path("data") / "__MACOSX" / "road",
        ]
    )

    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)

        ambient_dir = candidate / "ambient"
        attack_dir = candidate / "attacks"
        ambient_metadata = ambient_dir / "capture_metadata.json"
        attack_metadata = attack_dir / "capture_metadata.json"
        if ambient_dir.is_dir() and attack_dir.is_dir():
            return RoadPaths(
                road_root=candidate,
                ambient_dir=ambient_dir,
                attack_dir=attack_dir,
                ambient_metadata=ambient_metadata,
                attack_metadata=attack_metadata,
            )

    searched = ", ".join(str(path) for path in candidates if path)
    raise FileNotFoundError(
        "Could not locate the ROAD dataset. Checked: "
        f"{searched}. Set ROAD_ROOT or pass --road-root explicitly."
    )


def load_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: str | os.PathLike[str], payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def get_ambient_logs(paths: RoadPaths) -> list[Path]:
    return sorted(paths.ambient_dir.glob("*.log"))


def get_attack_logs(
    paths: RoadPaths,
    include_modified: bool = True,
    include_behavioral: bool = True,
) -> list[Path]:
    metadata = load_json(paths.attack_metadata)
    selected: list[Path] = []

    for log_path in sorted(paths.attack_dir.glob("*.log")):
        key = log_path.stem
        info = metadata.get(key, {})

        if not include_modified and info.get("modified"):
            continue

        has_injection_interval = bool(info.get("injection_interval"))
        if not include_behavioral and not has_injection_interval:
            continue

        selected.append(log_path)

    return selected


def load_runtime_config(work_dir: str | os.PathLike[str]) -> dict[str, Any]:
    config_path = Path(work_dir) / "run_config.json"
    if config_path.exists():
        return load_json(config_path)
    return {}
