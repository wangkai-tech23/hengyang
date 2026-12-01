import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from feeders.feeder_can import CANFeeder
from model.model_can_ids import Model
from road_utils import discover_road_paths, get_ambient_logs, save_json, set_seed


class ResampledConcatDataset(Dataset):
    def __init__(self, datasets, max_samples_per_dataset=None, seed=42):
        self.datasets = list(datasets)
        self.max_samples_per_dataset = max_samples_per_dataset
        self.seed = seed
        self.index_pairs = []
        self.resample(epoch=0)

    def resample(self, epoch=0):
        rng = np.random.default_rng(self.seed + epoch)
        index_pairs = []

        for dataset_idx, dataset in enumerate(self.datasets):
            sample_count = len(dataset)
            if sample_count == 0:
                continue

            if self.max_samples_per_dataset and sample_count > self.max_samples_per_dataset:
                sample_indices = rng.choice(
                    sample_count,
                    size=self.max_samples_per_dataset,
                    replace=False,
                ).tolist()
            else:
                sample_indices = list(range(sample_count))

            index_pairs.extend((dataset_idx, int(sample_idx)) for sample_idx in sample_indices)

        rng.shuffle(index_pairs)
        self.index_pairs = index_pairs

    def __len__(self):
        return len(self.index_pairs)

    def __getitem__(self, index):
        dataset_idx, sample_idx = self.index_pairs[index]
        return self.datasets[dataset_idx][sample_idx]


def parse_args():
    parser = argparse.ArgumentParser(description="Train ROAD-adapted HPI-GCN SVDD model.")
    parser.add_argument("--road-root", default=None, help="ROAD dataset root. Defaults to ./data/road.")
    parser.add_argument("--work-dir", default="./work_dir/svdd_road_experiment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=50, help="Messages per graph slice.")
    parser.add_argument("--sequence-length", type=int, default=5, help="Graph slices per sample.")
    parser.add_argument("--stride", type=int, default=25, help="Window stride in messages.")
    parser.add_argument(
        "--max-windows-per-file",
        type=int,
        default=40000,
        help="Balanced per-file cap for each epoch. Use 0 to disable.",
    )
    parser.add_argument("--center-batches", type=int, default=200)
    parser.add_argument("--calibration-batches", type=int, default=128)
    parser.add_argument("--calibration-quantile", type=float, default=0.995)
    parser.add_argument("--feature-mode", choices=["all", "stat", "phys"], default="all")
    parser.add_argument("--no-ghost", action="store_true")
    parser.add_argument("--in-channels", type=int, default=6)
    parser.add_argument("--var-floor", type=float, default=0.01)
    parser.add_argument("--var-weight", type=float, default=0.01)
    parser.add_argument("--norm-weight", type=float, default=0.001)
    parser.add_argument("--aug-weight", type=float, default=0.05)
    parser.add_argument("--aug-margin", type=float, default=0.5)
    parser.add_argument("--save-every", type=int, default=5)
    return parser.parse_args()


def build_global_id_map(log_files):
    print(f"[Pre-scan] Scanning {len(log_files)} ambient files to build the global ID map...")
    unique_ids = set()

    for file_path in tqdm(log_files, desc="Scanning IDs"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) >= 3 and "#" in parts[2]:
                    try:
                        unique_ids.add(int(parts[2].split("#")[0], 16))
                    except ValueError:
                        continue

    sorted_ids = sorted(unique_ids)
    id_map = {can_id: index + 1 for index, can_id in enumerate(sorted_ids)}
    print(f"[Pre-scan] Found {len(sorted_ids)} ambient CAN IDs. Total graph nodes: {len(sorted_ids) + 1}.")
    return id_map, len(sorted_ids) + 1


def batch_to_device(batch, device):
    data, label, _ = batch
    node_features = data["node_features"].to(device)
    adjacency = data["adjacency"].to(device)
    labels = label.to(device)
    return node_features, adjacency, labels


def init_center(model, loader, device, max_batches):
    center = torch.zeros(model.center.shape[0], device=device)
    sample_count = 0

    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="Init center")):
            if batch_idx >= max_batches:
                break
            node_features, adjacency, _ = batch_to_device(batch, device)
            embeddings = model(node_features, adjacency)
            center += embeddings.sum(dim=0)
            sample_count += embeddings.shape[0]

    if sample_count == 0:
        raise RuntimeError("Center initialization failed because no samples were loaded.")

    center /= sample_count
    model.center.data.copy_(center)
    print(f"[Init] Center initialized from {sample_count} samples.")
    return center.detach().clone()


def synthesize_anomaly(node_features, adjacency):
    augmented_features = node_features.clone()
    augmented_adjacency = adjacency.clone()

    if augmented_features.shape[0] > 1:
        augmented_features = 0.6 * augmented_features + 0.4 * augmented_features.roll(shifts=1, dims=0)
        augmented_adjacency = 0.6 * augmented_adjacency + 0.4 * augmented_adjacency.roll(shifts=1, dims=0)

    if augmented_features.shape[2] > 1:
        augmented_features = augmented_features.flip(dims=[2])
        augmented_adjacency = augmented_adjacency.flip(dims=[1])

    if augmented_features.shape[3] > 1:
        permutation = torch.randperm(augmented_features.shape[3], device=augmented_features.device)
        augmented_features = augmented_features[:, :, :, permutation]
        augmented_adjacency = augmented_adjacency[:, :, permutation][:, :, :, permutation]

    augmented_features = augmented_features + 0.01 * torch.randn_like(augmented_features)
    return augmented_features, augmented_adjacency


def collect_score_stats(model, loader, device, max_batches, quantile):
    distances = []

    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc="Calibrate scores")):
            if batch_idx >= max_batches:
                break
            node_features, adjacency, _ = batch_to_device(batch, device)
            embeddings = model(node_features, adjacency)
            batch_distances = torch.sum((embeddings - model.center) ** 2, dim=1)
            distances.append(batch_distances.cpu().numpy())

    if not distances:
        raise RuntimeError("Could not collect ambient score statistics.")

    flat = np.concatenate(distances)
    median = float(np.median(flat))
    mad = float(np.median(np.abs(flat - median)) + 1e-6)
    stats = {
        "num_scores": int(flat.shape[0]),
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat) + 1e-6),
        "median": median,
        "mad": mad,
        "q95": float(np.quantile(flat, 0.95)),
        "q99": float(np.quantile(flat, 0.99)),
        "q995": float(np.quantile(flat, 0.995)),
        "q999": float(np.quantile(flat, 0.999)),
        "default_threshold": float(np.quantile(flat, quantile)),
        "default_threshold_quantile": quantile,
    }
    return stats


def main():
    args = parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    road_paths = discover_road_paths(args.road_root)
    ambient_logs = get_ambient_logs(road_paths)
    if not ambient_logs:
        raise ValueError(f"No ambient ROAD logs found under {road_paths.ambient_dir}.")

    print(f"[Paths] ROAD root: {road_paths.road_root}")
    print(f"[Paths] Ambient dir: {road_paths.ambient_dir}")
    print(f"[Paths] Work dir: {work_dir}")
    print(f"[Device] Using {device}")

    id_map, num_nodes = build_global_id_map(ambient_logs)
    save_json(work_dir / "id_map.json", {str(can_id): index for can_id, index in id_map.items()})

    feeder_args = {
        "W": args.window_size,
        "L": args.sequence_length,
        "s_step": args.stride,
        "feature_mode": args.feature_mode,
        "no_ghost": args.no_ghost,
    }
    model_args = {
        "in_channels": args.in_channels,
        "deploy": False,
        "num_point": num_nodes,
    }

    datasets = []
    dataset_summary = []
    for log_path in ambient_logs:
        dataset = CANFeeder(str(log_path), split="train", id_map=id_map, **feeder_args)
        if len(dataset) == 0:
            print(f"[Skip] {log_path.name} produced zero windows.")
            continue

        datasets.append(dataset)
        dataset_summary.append(
            {
                "file": log_path.name,
                "num_messages": len(dataset.messages),
                "num_windows": len(dataset),
                "num_nodes": dataset.num_nodes,
            }
        )

    if not datasets:
        raise RuntimeError("No valid ambient datasets were created for ROAD training.")

    epoch_cap = args.max_windows_per_file if args.max_windows_per_file > 0 else None
    train_dataset = ResampledConcatDataset(
        datasets,
        max_samples_per_dataset=epoch_cap,
        seed=args.seed,
    )
    train_dataset.resample(epoch=0)

    calibration_dataset = ResampledConcatDataset(
        datasets,
        max_samples_per_dataset=min(epoch_cap or 4000, 4000),
        seed=args.seed + 997,
    )
    calibration_dataset.resample(epoch=0)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.startswith("cuda"),
        "persistent_workers": args.num_workers > 0,
    }

    train_loader = DataLoader(train_dataset, shuffle=False, **loader_kwargs)
    calibration_loader = DataLoader(calibration_dataset, shuffle=False, **loader_kwargs)

    model = Model(**model_args).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    center = init_center(model, calibration_loader, device, args.center_batches)

    run_config = {
        "road_root": str(road_paths.road_root),
        "ambient_dir": str(road_paths.ambient_dir),
        "work_dir": str(work_dir),
        "device": device,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "num_workers": args.num_workers,
        "max_windows_per_file": args.max_windows_per_file,
        "feeder_args": feeder_args,
        "model_args": model_args,
        "dataset_summary": dataset_summary,
    }
    save_json(work_dir / "run_config.json", run_config)

    best_loss = float("inf")
    history = []

    print(f"[Train] Starting ROAD training for {args.epochs} epochs...")
    for epoch in range(1, args.epochs + 1):
        train_dataset.resample(epoch=epoch)
        model.train()

        epoch_losses = []
        epoch_distances = []
        epoch_margin_losses = []
        epoch_var_losses = []

        progress = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in progress:
            node_features, adjacency, labels = batch_to_device(batch, device)
            if torch.any(labels > 0):
                continue

            optimizer.zero_grad()

            embeddings = model(node_features, adjacency)
            distances = torch.sum((embeddings - center) ** 2, dim=1)
            distance_loss = distances.mean()

            variance = embeddings.var(dim=0, unbiased=False)
            variance_loss = F.relu(args.var_floor - variance).mean()

            norm_loss = embeddings.norm(dim=1).mean()

            anomaly_features, anomaly_adjacency = synthesize_anomaly(node_features, adjacency)
            anomaly_embeddings = model(anomaly_features, anomaly_adjacency)
            anomaly_distances = torch.sum((anomaly_embeddings - center) ** 2, dim=1)
            margin_target = distance_loss.detach() + args.aug_margin
            margin_loss = F.relu(margin_target - anomaly_distances).mean()

            loss = (
                distance_loss
                + args.var_weight * variance_loss
                + args.norm_weight * norm_loss
                + args.aug_weight * margin_loss
            )
            loss.backward()
            optimizer.step()

            epoch_losses.append(float(loss.item()))
            epoch_distances.append(float(distance_loss.item()))
            epoch_margin_losses.append(float(margin_loss.item()))
            epoch_var_losses.append(float(variance_loss.item()))
            progress.set_postfix(
                loss=f"{np.mean(epoch_losses):.5f}",
                dist=f"{np.mean(epoch_distances):.5f}",
                margin=f"{np.mean(epoch_margin_losses):.5f}",
            )

        if not epoch_losses:
            raise RuntimeError("Training produced no batches. Check ROAD paths and feeder settings.")

        mean_loss = float(np.mean(epoch_losses))
        history.append(
            {
                "epoch": epoch,
                "loss": mean_loss,
                "distance_loss": float(np.mean(epoch_distances)),
                "margin_loss": float(np.mean(epoch_margin_losses)),
                "variance_loss": float(np.mean(epoch_var_losses)),
            }
        )
        print(
            f"[Train] Epoch {epoch}: "
            f"loss={mean_loss:.6f}, "
            f"dist={np.mean(epoch_distances):.6f}, "
            f"margin={np.mean(epoch_margin_losses):.6f}, "
            f"var={np.mean(epoch_var_losses):.6f}"
        )

        if mean_loss < best_loss:
            best_loss = mean_loss
            torch.save(model.state_dict(), work_dir / "best_model.pth")
            print(f"[Checkpoint] Saved new best model at epoch {epoch} (loss={best_loss:.6f}).")

        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(model.state_dict(), work_dir / f"epoch_{epoch:03d}.pth")

    torch.save(model.state_dict(), work_dir / "last_model.pth")

    calibration_dataset.resample(epoch=args.epochs + 123)
    score_stats = collect_score_stats(
        model,
        calibration_loader,
        device,
        args.calibration_batches,
        args.calibration_quantile,
    )
    save_json(work_dir / "score_stats.json", score_stats)
    save_json(work_dir / "training_history.json", {"history": history, "best_loss": best_loss})

    print("[Done] ROAD training finished.")
    print(f"[Done] Best model: {work_dir / 'best_model.pth'}")
    print(
        "[Done] Ambient threshold statistics saved with default threshold "
        f"{score_stats['default_threshold']:.6f} "
        f"(quantile={score_stats['default_threshold_quantile']})."
    )


if __name__ == "__main__":
    main()
