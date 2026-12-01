import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from feeders.feeder_can import CANFeeder
from model.model_can_ids import Model
from road_utils import (
    discover_road_paths,
    get_attack_logs,
    get_ambient_logs,
    load_json,
    load_runtime_config,
    save_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ROAD with optional payload-deviation score fusion.")
    parser.add_argument("--road-root", default=None, help="ROAD dataset root. Defaults to ./data/road.")
    parser.add_argument("--work-dir", default="./work_dir/svdd_road_experiment")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--include-modified",
        dest="include_modified",
        action="store_true",
        default=True,
        help="Include *_masquerade attack logs. Enabled by default.",
    )
    parser.add_argument(
        "--exclude-modified",
        dest="include_modified",
        action="store_false",
        help="Skip *_masquerade attack logs.",
    )
    parser.add_argument(
        "--include-behavioral",
        dest="include_behavioral",
        action="store_true",
        default=True,
        help="Include accelerator captures with no injection_interval labels. Enabled by default.",
    )
    parser.add_argument(
        "--exclude-behavioral",
        dest="include_behavioral",
        action="store_false",
        help="Skip accelerator captures that have no injection_interval labels.",
    )
    parser.add_argument(
        "--masquerade-only",
        action="store_true",
        help="Only evaluate ROAD files whose metadata marks them as modified.",
    )
    parser.add_argument(
        "--score-mode",
        choices=["svdd", "fused"],
        default="svdd",
        help="Use plain SVDD distance or fuse it with a payload deviation score.",
    )
    parser.add_argument(
        "--payload-fusion-alpha",
        type=float,
        default=0.5,
        help="Weight on the SVDD z-score in fused mode. Final score = alpha*svdd + (1-alpha)*payload.",
    )
    parser.add_argument(
        "--payload-window-topk-ratio",
        type=float,
        default=0.2,
        help="Aggregate the top-k fraction of message payload scores inside each sample window.",
    )
    parser.add_argument(
        "--payload-byte-topk",
        type=int,
        default=2,
        help="Each message score averages the largest K byte deviations.",
    )
    parser.add_argument(
        "--payload-unknown-score",
        type=float,
        default=8.0,
        help="Fallback payload deviation score for CAN IDs unseen in ambient data.",
    )
    parser.add_argument(
        "--payload-byte-clip",
        type=float,
        default=20.0,
        help="Clip per-byte deviation z-scores to avoid a single byte dominating the whole window.",
    )
    parser.add_argument(
        "--rebuild-score-caches",
        action="store_true",
        help="Ignore cached ambient score stats and recompute them for the current checkpoint.",
    )
    parser.add_argument(
        "--recalibrate-center",
        action="store_true",
        help="Recompute the SVDD center from ambient files before evaluation.",
    )
    parser.add_argument("--center-files", type=int, default=3)
    parser.add_argument("--center-batches-per-file", type=int, default=50)
    parser.add_argument("--threshold", type=float, default=None, help="Override the anomaly threshold.")
    parser.add_argument("--score-stats-batches", type=int, default=128)
    parser.add_argument("--max-files", type=int, default=0, help="Only evaluate the first N matching attack files.")
    parser.add_argument(
        "--max-windows-per-file",
        type=int,
        default=0,
        help="Evenly sample up to N windows from each file for a quick smoke test.",
    )
    return parser.parse_args()


def batch_to_device(batch, device):
    data, label, index = batch
    if torch.is_tensor(index):
        index = index.cpu().numpy()
    else:
        index = np.asarray(index)
    return data["node_features"].to(device), data["adjacency"].to(device), label.cpu().numpy(), index


def load_id_map(work_dir):
    id_map_path = Path(work_dir) / "id_map.json"
    if not id_map_path.exists():
        raise FileNotFoundError(f"Missing ID map: {id_map_path}")
    return {int(key): value for key, value in load_json(id_map_path).items()}


def load_model(work_dir, model_args, device):
    model_path = Path(work_dir) / "best_model.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {model_path}")

    model = Model(**model_args).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def format_metric(value):
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return f"{value:.4f}"


def float_slug(value):
    return str(value).replace(".", "p")


def compute_distribution_stats(values, default_quantile=0.995):
    flat = np.asarray(values, dtype=np.float64)
    if flat.size == 0:
        raise RuntimeError("Cannot compute score statistics from an empty value list.")

    median = float(np.median(flat))
    mad = float(np.median(np.abs(flat - median)) + 1e-6)
    return {
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat) + 1e-6),
        "median": median,
        "mad": mad,
        "q95": float(np.quantile(flat, 0.95)),
        "q99": float(np.quantile(flat, 0.99)),
        "q995": float(np.quantile(flat, 0.995)),
        "default_threshold": float(np.quantile(flat, default_quantile)),
        "default_threshold_quantile": default_quantile,
        "num_scores": int(flat.shape[0]),
    }


def standardize_scores(scores, stats):
    center = float(stats["median"])
    scale = max(float(stats["mad"]), 1e-6)
    return (scores - center) / scale


def sample_evenly(total_count, sample_count):
    if total_count <= 0:
        return []
    if sample_count <= 0 or sample_count >= total_count:
        return list(range(total_count))
    return np.linspace(0, total_count - 1, num=sample_count, dtype=int).tolist()


def get_cache_paths(work_dir, args):
    payload_tag = f"topm{args.payload_byte_topk}_topw{float_slug(args.payload_window_topk_ratio)}"
    fused_tag = f"{payload_tag}_alpha{float_slug(args.payload_fusion_alpha)}"
    return {
        "svdd": work_dir / "score_stats.json",
        "payload_stats": work_dir / "payload_stats_road.npz",
        "payload_window": work_dir / f"payload_score_stats_{payload_tag}.json",
        "fused": work_dir / f"fused_score_stats_{fused_tag}.json",
    }


def parse_road_log_line(line):
    parts = line.split()
    if len(parts) < 3 or "#" not in parts[2]:
        return None

    try:
        can_id_str, payload_hex = parts[2].split("#", 1)
        if len(payload_hex) % 2 != 0:
            payload_hex = "0" + payload_hex
        return int(can_id_str, 16), bytes.fromhex(payload_hex)
    except ValueError:
        return None


def payload_to_uint8(payload_bytes, dlc=None):
    payload_arr = np.zeros(8, dtype=np.uint8)
    valid_len = min(len(payload_bytes) if dlc is None else dlc, 8)
    if valid_len > 0:
        payload_arr[:valid_len] = np.frombuffer(payload_bytes[:valid_len], dtype=np.uint8)
    return payload_arr, valid_len


def histogram_median(hist):
    total = int(hist.sum())
    if total <= 0:
        return 0
    target = (total + 1) // 2
    return int(np.searchsorted(np.cumsum(hist), target))


def build_payload_stats(ambient_logs, id_map, save_path):
    can_ids = np.asarray(sorted(id_map.keys()), dtype=np.int64)
    id_to_row = {int(can_id): row_idx for row_idx, can_id in enumerate(can_ids.tolist())}
    byte_positions = np.arange(8, dtype=np.int64)

    histograms = np.zeros((len(can_ids), 8, 256), dtype=np.int64)
    message_counts = np.zeros(len(can_ids), dtype=np.int64)

    print(f"[Payload] Building ambient payload histograms from {len(ambient_logs)} files...")
    for log_path in ambient_logs:
        print(f"[Payload] Parsing ambient payloads: {log_path.name}")
        with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parsed = parse_road_log_line(line)
                if parsed is None:
                    continue

                can_id, payload_bytes = parsed
                row_idx = id_to_row.get(can_id)
                if row_idx is None:
                    continue

                payload_arr, _ = payload_to_uint8(payload_bytes)
                histograms[row_idx, byte_positions, payload_arr] += 1
                message_counts[row_idx] += 1

    medians = np.zeros((len(can_ids), 8), dtype=np.float32)
    mads = np.ones((len(can_ids), 8), dtype=np.float32)

    print("[Payload] Converting histograms into per-ID byte medians and MADs...")
    for row_idx in tqdm(range(len(can_ids)), desc="Payload stats"):
        for byte_idx in range(8):
            hist = histograms[row_idx, byte_idx]
            if hist.sum() <= 0:
                continue

            median_value = histogram_median(hist)
            medians[row_idx, byte_idx] = float(median_value)

            present_values = np.nonzero(hist)[0]
            dev_hist = np.zeros(256, dtype=np.int64)
            if present_values.size > 0:
                deviations = np.abs(present_values - median_value)
                np.add.at(dev_hist, deviations, hist[present_values])
            mad_value = histogram_median(dev_hist)
            mads[row_idx, byte_idx] = float(max(mad_value, 1))

    np.savez_compressed(
        save_path,
        can_ids=can_ids,
        medians=medians,
        mads=mads,
        message_counts=message_counts,
    )
    return load_payload_stats(save_path)


def load_payload_stats(path):
    payload_npz = np.load(path)
    can_ids = payload_npz["can_ids"].astype(np.int64)
    medians = payload_npz["medians"].astype(np.float32)
    mads = payload_npz["mads"].astype(np.float32)
    message_counts = payload_npz["message_counts"].astype(np.int64)
    return {
        "can_ids": can_ids,
        "medians": medians,
        "mads": mads,
        "message_counts": message_counts,
        "id_to_row": {int(can_id): row_idx for row_idx, can_id in enumerate(can_ids.tolist())},
    }


def get_or_build_payload_stats(ambient_logs, id_map, cache_path, rebuild):
    if cache_path.exists() and not rebuild:
        print(f"[Payload] Loading cached payload stats from {cache_path.name}")
        return load_payload_stats(cache_path)
    return build_payload_stats(ambient_logs, id_map, cache_path)


def compute_message_payload_scores(messages, payload_stats, args):
    msg_scores = np.zeros(len(messages), dtype=np.float32)

    for msg_idx, message in enumerate(messages):
        row_idx = payload_stats["id_to_row"].get(message.id)
        if row_idx is None:
            msg_scores[msg_idx] = float(args.payload_unknown_score)
            continue

        payload_arr, valid_len = payload_to_uint8(message.payload, message.dlc)
        valid_len = max(1, valid_len)
        byte_values = payload_arr[:valid_len].astype(np.float32)
        medians = payload_stats["medians"][row_idx, :valid_len]
        mads = np.maximum(payload_stats["mads"][row_idx, :valid_len], 1.0)
        byte_scores = np.abs(byte_values - medians) / mads
        byte_scores = np.clip(byte_scores, 0.0, float(args.payload_byte_clip))

        topk = min(max(1, int(args.payload_byte_topk)), valid_len)
        if valid_len > topk:
            byte_scores = np.partition(byte_scores, valid_len - topk)[-topk:]
        msg_scores[msg_idx] = float(np.mean(byte_scores))

    return msg_scores


def compute_window_payload_scores(msg_payload_scores, sample_indices, dataset, topk_ratio):
    sample_indices = np.asarray(sample_indices, dtype=np.int64)
    window_scores = np.zeros(sample_indices.shape[0], dtype=np.float32)

    for batch_pos, sample_index in enumerate(sample_indices.tolist()):
        start_idx = int(sample_index) * dataset.s_step
        end_idx = min(start_idx + dataset.span, len(msg_payload_scores))
        if start_idx >= end_idx:
            continue

        current_scores = msg_payload_scores[start_idx:end_idx]
        topk = max(1, int(math.ceil(len(current_scores) * topk_ratio)))
        if len(current_scores) > topk:
            current_scores = np.partition(current_scores, len(current_scores) - topk)[-topk:]
        window_scores[batch_pos] = float(np.mean(current_scores))

    return window_scores


def compute_metrics(labels, scores, threshold):
    preds = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    negative_count = tn + fp
    positive_count = tp + fn
    unique_labels = np.unique(labels)

    metrics = {
        "threshold": float(threshold),
        "num_samples": int(labels.shape[0]),
        "num_positive_labels": int(labels.sum()),
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "fpr": float(fp / negative_count) if negative_count > 0 else math.nan,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if len(unique_labels) >= 2:
        metrics["auc"] = float(roc_auc_score(labels, scores))
    else:
        metrics["auc"] = math.nan

    if positive_count > 0:
        metrics["ap"] = float(average_precision_score(labels, scores))
    else:
        metrics["ap"] = math.nan

    return metrics


def compute_macro_auc_ap(results, predicate):
    subset = [item for item in results if predicate(item)]
    aucs = [item["metrics"]["auc"] for item in subset if not math.isnan(item["metrics"]["auc"])]
    aps = [item["metrics"]["ap"] for item in subset if not math.isnan(item["metrics"]["ap"])]
    return {
        "num_files": len(subset),
        "macro_auc": float(np.mean(aucs)) if aucs else math.nan,
        "macro_ap": float(np.mean(aps)) if aps else math.nan,
    }


def write_csv_report(path, results, overall_metrics):
    fieldnames = [
        "file",
        "score_mode",
        "modified",
        "has_injection_interval",
        "positive_windows",
        "total_windows",
        "threshold",
        "auc",
        "ap",
        "accuracy",
        "f1",
        "precision",
        "recall",
        "fpr",
        "tn",
        "fp",
        "fn",
        "tp",
        "score_mean",
        "score_std",
        "svdd_score_mean",
        "payload_score_mean",
    ]

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for item in results:
            metrics = item["metrics"]
            writer.writerow(
                {
                    "file": item["file"],
                    "score_mode": item["score_mode"],
                    "modified": item["modified"],
                    "has_injection_interval": item["has_injection_interval"],
                    "positive_windows": item["positive_windows"],
                    "total_windows": item["total_windows"],
                    "threshold": metrics["threshold"],
                    "auc": metrics["auc"],
                    "ap": metrics["ap"],
                    "accuracy": metrics["accuracy"],
                    "f1": metrics["f1"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "fpr": metrics["fpr"],
                    "tn": metrics["tn"],
                    "fp": metrics["fp"],
                    "fn": metrics["fn"],
                    "tp": metrics["tp"],
                    "score_mean": item["score_mean"],
                    "score_std": item["score_std"],
                    "svdd_score_mean": item["svdd_score_mean"],
                    "payload_score_mean": item["payload_score_mean"],
                }
            )

        writer.writerow(
            {
                "file": "OVERALL",
                "score_mode": "",
                "modified": "",
                "has_injection_interval": "",
                "positive_windows": overall_metrics["num_positive_labels"],
                "total_windows": overall_metrics["num_samples"],
                "threshold": overall_metrics["threshold"],
                "auc": overall_metrics["auc"],
                "ap": overall_metrics["ap"],
                "accuracy": overall_metrics["accuracy"],
                "f1": overall_metrics["f1"],
                "precision": overall_metrics["precision"],
                "recall": overall_metrics["recall"],
                "fpr": overall_metrics["fpr"],
                "tn": overall_metrics["tn"],
                "fp": overall_metrics["fp"],
                "fn": overall_metrics["fn"],
                "tp": overall_metrics["tp"],
                "score_mean": "",
                "score_std": "",
                "svdd_score_mean": "",
                "payload_score_mean": "",
            }
        )


def get_sampled_dataset(base_dataset, max_windows):
    if max_windows > 0 and len(base_dataset) > max_windows:
        sampled_indices = sample_evenly(len(base_dataset), max_windows)
        return Subset(base_dataset, sampled_indices)
    return base_dataset


def collect_ambient_svdd_score_stats(model, ambient_logs, id_map, feeder_args, device, batch_size, num_workers, max_batches):
    max_windows = max_batches * batch_size
    if max_windows <= 0:
        raise RuntimeError("score-stats-batches must be positive.")

    distances = []
    windows_per_file = max(1, int(math.ceil(max_windows / max(1, len(ambient_logs)))))

    with torch.no_grad():
        for log_path in ambient_logs:
            dataset = CANFeeder(str(log_path), split="train", id_map=id_map, **feeder_args)
            if len(dataset) == 0:
                continue

            sampled_indices = sample_evenly(len(dataset), min(windows_per_file, len(dataset)))
            loader = DataLoader(
                Subset(dataset, sampled_indices),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=device.startswith("cuda"),
                persistent_workers=num_workers > 0,
            )
            for batch in loader:
                node_features, adjacency, _, _ = batch_to_device(batch, device)
                embeddings = model(node_features, adjacency)
                distances.extend(torch.sum((embeddings - model.center) ** 2, dim=1).cpu().numpy().tolist())

    return compute_distribution_stats(distances)


def collect_ambient_payload_window_stats(ambient_logs, id_map, feeder_args, payload_stats, args, max_windows):
    window_scores = []
    windows_per_file = max(1, int(math.ceil(max_windows / max(1, len(ambient_logs)))))

    for log_path in ambient_logs:
        dataset = CANFeeder(str(log_path), split="train", id_map=id_map, **feeder_args)
        if len(dataset) == 0:
            continue

        msg_payload_scores = compute_message_payload_scores(dataset.messages, payload_stats, args)
        sampled_indices = sample_evenly(len(dataset), min(windows_per_file, len(dataset)))
        current_window_scores = compute_window_payload_scores(
            msg_payload_scores,
            sampled_indices,
            dataset,
            args.payload_window_topk_ratio,
        )
        window_scores.extend(current_window_scores.tolist())

    return compute_distribution_stats(window_scores)


def collect_ambient_fused_score_stats(
    model,
    ambient_logs,
    id_map,
    feeder_args,
    device,
    batch_size,
    num_workers,
    max_batches,
    payload_stats,
    svdd_score_stats,
    payload_window_stats,
    args,
):
    max_windows = max_batches * batch_size
    fused_scores = []
    windows_per_file = max(1, int(math.ceil(max_windows / max(1, len(ambient_logs)))))

    with torch.no_grad():
        for log_path in ambient_logs:
            dataset = CANFeeder(str(log_path), split="train", id_map=id_map, **feeder_args)
            if len(dataset) == 0:
                continue

            msg_payload_scores = compute_message_payload_scores(dataset.messages, payload_stats, args)
            sampled_indices = sample_evenly(len(dataset), min(windows_per_file, len(dataset)))
            loader = DataLoader(
                Subset(dataset, sampled_indices),
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=device.startswith("cuda"),
                persistent_workers=num_workers > 0,
            )

            for batch in loader:
                node_features, adjacency, _, sample_indices_np = batch_to_device(batch, device)
                embeddings = model(node_features, adjacency)
                svdd_raw = torch.sum((embeddings - model.center) ** 2, dim=1).cpu().numpy()
                payload_raw = compute_window_payload_scores(
                    msg_payload_scores,
                    sample_indices_np,
                    dataset,
                    args.payload_window_topk_ratio,
                )
                svdd_z = standardize_scores(svdd_raw, svdd_score_stats)
                payload_z = standardize_scores(payload_raw, payload_window_stats)
                final_scores = args.payload_fusion_alpha * svdd_z + (1.0 - args.payload_fusion_alpha) * payload_z
                fused_scores.extend(final_scores.tolist())

    return compute_distribution_stats(fused_scores)


def get_or_build_json_stats(cache_path, rebuild, builder_fn):
    if cache_path.exists() and not rebuild:
        print(f"[Cache] Loading {cache_path.name}")
        return load_json(cache_path)
    stats = builder_fn()
    save_json(cache_path, stats)
    return stats


def evaluate_file(
    model,
    log_path,
    id_map,
    feeder_args,
    device,
    batch_size,
    num_workers,
    max_windows_per_file,
    score_mode,
    payload_stats,
    svdd_score_stats,
    payload_window_stats,
    fusion_alpha,
    payload_window_topk_ratio,
):
    base_dataset = CANFeeder(str(log_path), split="test", id_map=id_map, **feeder_args)
    eval_dataset = get_sampled_dataset(base_dataset, max_windows_per_file)
    msg_payload_scores = None
    if score_mode == "fused":
        msg_payload_scores = compute_message_payload_scores(base_dataset.messages, payload_stats, args)

    loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.startswith("cuda"),
        persistent_workers=num_workers > 0,
    )

    final_scores = []
    all_labels = []
    svdd_scores = []
    payload_scores = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=log_path.name, leave=False):
            node_features, adjacency, labels, sample_indices_np = batch_to_device(batch, device)
            embeddings = model(node_features, adjacency)
            svdd_raw = torch.sum((embeddings - model.center) ** 2, dim=1).cpu().numpy()
            svdd_scores.extend(svdd_raw.tolist())
            all_labels.extend(labels.tolist())

            if score_mode == "fused":
                payload_raw = compute_window_payload_scores(
                    msg_payload_scores,
                    sample_indices_np,
                    base_dataset,
                    payload_window_topk_ratio,
                )
                payload_scores.extend(payload_raw.tolist())
                svdd_z = standardize_scores(svdd_raw, svdd_score_stats)
                payload_z = standardize_scores(payload_raw, payload_window_stats)
                batch_final_scores = fusion_alpha * svdd_z + (1.0 - fusion_alpha) * payload_z
            else:
                batch_final_scores = svdd_raw

            final_scores.extend(batch_final_scores.tolist())

    return {
        "scores": np.asarray(final_scores, dtype=np.float64),
        "labels": np.asarray(all_labels, dtype=np.int64),
        "svdd_scores": np.asarray(svdd_scores, dtype=np.float64),
        "payload_scores": np.asarray(payload_scores, dtype=np.float64) if payload_scores else None,
        "total_windows": len(eval_dataset),
    }


def print_summary_table(results, overall_metrics):
    table_width = 168
    print("\n" + "=" * table_width)
    print("ROAD evaluation summary")
    print("=" * table_width)
    print(
        f"{'file':45s} {'AUC':>8s} {'AP':>8s} {'Acc':>8s} {'F1':>8s} "
        f"{'Prec':>8s} {'Rec':>8s} {'FPR':>8s} {'TN':>7s} {'FP':>7s} {'FN':>7s} {'TP':>7s}"
    )
    print("-" * table_width)
    for item in results:
        metrics = item["metrics"]
        print(
            f"{item['file'][:45]:45s} "
            f"{format_metric(metrics['auc']):>8s} "
            f"{format_metric(metrics['ap']):>8s} "
            f"{format_metric(metrics['accuracy']):>8s} "
            f"{format_metric(metrics['f1']):>8s} "
            f"{format_metric(metrics['precision']):>8s} "
            f"{format_metric(metrics['recall']):>8s} "
            f"{format_metric(metrics['fpr']):>8s} "
            f"{metrics['tn']:>7d} {metrics['fp']:>7d} {metrics['fn']:>7d} {metrics['tp']:>7d}"
        )
    print("-" * table_width)
    print(
        f"{'OVERALL':45s} "
        f"{format_metric(overall_metrics['auc']):>8s} "
        f"{format_metric(overall_metrics['ap']):>8s} "
        f"{format_metric(overall_metrics['accuracy']):>8s} "
        f"{format_metric(overall_metrics['f1']):>8s} "
        f"{format_metric(overall_metrics['precision']):>8s} "
        f"{format_metric(overall_metrics['recall']):>8s} "
        f"{format_metric(overall_metrics['fpr']):>8s} "
        f"{overall_metrics['tn']:>7d} {overall_metrics['fp']:>7d} {overall_metrics['fn']:>7d} {overall_metrics['tp']:>7d}"
    )
    print("=" * table_width)


def main():
    global args
    args = parse_args()
    work_dir = Path(args.work_dir)
    runtime_config = load_runtime_config(work_dir)
    road_paths = discover_road_paths(args.road_root or runtime_config.get("road_root"))

    feeder_args = runtime_config.get(
        "feeder_args",
        {"W": 50, "L": 5, "s_step": 25, "feature_mode": "all", "no_ghost": False},
    )
    model_args = runtime_config.get("model_args", {"in_channels": 6, "deploy": False})

    device = "cuda" if torch.cuda.is_available() else "cpu"
    id_map = load_id_map(work_dir)
    model_args["num_point"] = max(id_map.values()) + 1

    print(f"[Paths] ROAD root: {road_paths.road_root}")
    print(f"[Paths] Attack dir: {road_paths.attack_dir}")
    print(f"[Paths] Work dir: {work_dir}")
    print(f"[Device] Using {device}")
    print(f"[Score] Mode: {args.score_mode}")

    model = load_model(work_dir, model_args, device)
    ambient_logs = get_ambient_logs(road_paths)
    if args.recalibrate_center:
        selected_files = ambient_logs[: args.center_files]
        center = torch.zeros_like(model.center, device=device)
        sample_count = 0
        print(f"[Calibrate] Recomputing center from {len(selected_files)} ambient files...")
        with torch.no_grad():
            for log_path in selected_files:
                dataset = CANFeeder(str(log_path), split="train", id_map=id_map, **feeder_args)
                loader = DataLoader(
                    dataset,
                    batch_size=args.batch_size,
                    shuffle=True,
                    num_workers=args.num_workers,
                    pin_memory=device.startswith("cuda"),
                    persistent_workers=args.num_workers > 0,
                )
                for batch_idx, batch in enumerate(loader):
                    if batch_idx >= args.center_batches_per_file:
                        break
                    node_features, adjacency, _, _ = batch_to_device(batch, device)
                    embeddings = model(node_features, adjacency)
                    center += embeddings.sum(dim=0)
                    sample_count += embeddings.shape[0]
        if sample_count <= 0:
            raise RuntimeError("Center recalibration failed because no ambient samples were processed.")
        center /= sample_count
        model.center.data.copy_(center)
        print(f"[Calibrate] Center updated from {sample_count} samples. Norm={torch.norm(center).item():.6f}")

    cache_paths = get_cache_paths(work_dir, args)
    svdd_score_stats = get_or_build_json_stats(
        cache_paths["svdd"],
        args.rebuild_score_caches,
        lambda: collect_ambient_svdd_score_stats(
            model,
            ambient_logs,
            id_map,
            feeder_args,
            device,
            args.batch_size,
            args.num_workers,
            args.score_stats_batches,
        ),
    )

    payload_stats = None
    payload_window_stats = None
    active_score_stats = svdd_score_stats

    if args.score_mode == "fused":
        payload_stats = get_or_build_payload_stats(
            ambient_logs,
            id_map,
            cache_paths["payload_stats"],
            args.rebuild_score_caches,
        )
        payload_window_stats = get_or_build_json_stats(
            cache_paths["payload_window"],
            args.rebuild_score_caches,
            lambda: collect_ambient_payload_window_stats(
                ambient_logs,
                id_map,
                feeder_args,
                payload_stats,
                args,
                args.score_stats_batches * args.batch_size,
            ),
        )
        active_score_stats = get_or_build_json_stats(
            cache_paths["fused"],
            args.rebuild_score_caches,
            lambda: collect_ambient_fused_score_stats(
                model,
                ambient_logs,
                id_map,
                feeder_args,
                device,
                args.batch_size,
                args.num_workers,
                args.score_stats_batches,
                payload_stats,
                svdd_score_stats,
                payload_window_stats,
                args,
            ),
        )

    threshold = args.threshold if args.threshold is not None else active_score_stats["default_threshold"]

    attack_logs = get_attack_logs(
        road_paths,
        include_modified=args.include_modified,
        include_behavioral=args.include_behavioral,
    )
    attack_metadata = load_json(road_paths.attack_metadata)

    if args.masquerade_only:
        attack_logs = [log_path for log_path in attack_logs if bool(attack_metadata.get(log_path.stem, {}).get("modified"))]

    if args.max_files > 0:
        attack_logs = attack_logs[: args.max_files]

    if not attack_logs:
        raise RuntimeError("No attack logs matched the selected filters.")

    print(f"[Threshold] Using fixed threshold {threshold:.6f}")
    print(
        f"[Eval] Selected {len(attack_logs)} attack logs "
        f"(include_modified={args.include_modified}, include_behavioral={args.include_behavioral}, masquerade_only={args.masquerade_only})"
    )

    results = []
    all_scores = []
    all_labels = []

    for log_path in attack_logs:
        print(f"[Eval] {log_path.name}")
        evaluated = evaluate_file(
            model,
            log_path,
            id_map,
            feeder_args,
            device,
            args.batch_size,
            args.num_workers,
            args.max_windows_per_file,
            args.score_mode,
            payload_stats,
            svdd_score_stats,
            payload_window_stats,
            args.payload_fusion_alpha,
            args.payload_window_topk_ratio,
        )

        scores = evaluated["scores"]
        labels = evaluated["labels"]
        svdd_scores = evaluated["svdd_scores"]
        payload_scores = evaluated["payload_scores"]

        metrics = compute_metrics(labels, scores, threshold)
        info = attack_metadata.get(log_path.stem, {})

        result = {
            "file": log_path.name,
            "score_mode": args.score_mode,
            "modified": bool(info.get("modified")),
            "has_injection_interval": bool(info.get("injection_interval")),
            "positive_windows": int(labels.sum()),
            "total_windows": int(labels.shape[0]),
            "metrics": metrics,
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores)),
            "svdd_score_mean": float(np.mean(svdd_scores)) if svdd_scores.size > 0 else math.nan,
            "payload_score_mean": float(np.mean(payload_scores)) if payload_scores is not None and payload_scores.size > 0 else math.nan,
        }
        results.append(result)
        all_scores.extend(scores.tolist())
        all_labels.extend(labels.tolist())

        print(
            f"         windows={result['positive_windows']}/{result['total_windows']} "
            f"AUC={format_metric(metrics['auc'])} "
            f"AP={format_metric(metrics['ap'])} "
            f"Acc={format_metric(metrics['accuracy'])} "
            f"F1={format_metric(metrics['f1'])}"
        )

    overall_metrics = compute_metrics(np.asarray(all_labels), np.asarray(all_scores), threshold)
    print_summary_table(results, overall_metrics)

    masquerade_macro = compute_macro_auc_ap(results, lambda item: item["modified"])
    print(
        "[Summary] Masquerade macro "
        f"({masquerade_macro['num_files']} files): "
        f"AUC={format_metric(masquerade_macro['macro_auc'])}, "
        f"AP={format_metric(masquerade_macro['macro_ap'])}"
    )

    csv_path = work_dir / f"road_eval_report_{args.score_mode}.csv"
    write_csv_report(csv_path, results, overall_metrics)
    report = {
        "road_root": str(road_paths.road_root),
        "work_dir": str(work_dir),
        "device": device,
        "score_mode": args.score_mode,
        "threshold": float(threshold),
        "svdd_score_stats": svdd_score_stats,
        "payload_window_stats": payload_window_stats,
        "active_score_stats": active_score_stats,
        "filters": {
            "include_modified": args.include_modified,
            "include_behavioral": args.include_behavioral,
            "masquerade_only": args.masquerade_only,
            "recalibrate_center": args.recalibrate_center,
        },
        "fusion": {
            "payload_fusion_alpha": args.payload_fusion_alpha,
            "payload_window_topk_ratio": args.payload_window_topk_ratio,
            "payload_byte_topk": args.payload_byte_topk,
            "payload_unknown_score": args.payload_unknown_score,
            "payload_byte_clip": args.payload_byte_clip,
        },
        "subset_summaries": {
            "masquerade_macro": masquerade_macro,
        },
        "overall": overall_metrics,
        "results": results,
    }
    json_path = work_dir / f"road_eval_report_{args.score_mode}.json"
    save_json(json_path, report)
    print(f"[Done] Saved reports to {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
