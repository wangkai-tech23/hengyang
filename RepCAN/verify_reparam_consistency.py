import argparse
import copy
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


DEFAULT_TEST_DATASETS = [
    "data/Car-Hacking/DoS_dataset.csv",
    "data/Car-Hacking/Fuzzy_dataset.csv",
    "data/Car-Hacking/gear_dataset.csv",
    "data/Car-Hacking/RPM_dataset.csv",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Verify output consistency before and after structural "
            "re-parameterization on the Car-Hacking dataset."
        )
    )
    parser.add_argument("--train-path", default="data/Car-Hacking/normal_run_data.txt")
    parser.add_argument("--test-datasets", nargs="+", default=DEFAULT_TEST_DATASETS)
    parser.add_argument("--model-path", default="./work_dir/svdd_experiment/best_model.pth")
    parser.add_argument("--work-dir", default="./work_dir/reparam_consistency")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--max-windows-per-dataset",
        type=int,
        default=0,
        help="Optional smoke-test cap. 0 means evaluate the full dataset.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--W", type=int, default=50, help="Messages per graph slice.")
    parser.add_argument("--L", type=int, default=5, help="Graph slices per sample.")
    parser.add_argument("--s-step", type=int, default=25, help="Sliding window stride.")
    parser.add_argument("--feature-mode", choices=["all", "stat", "phys"], default="all")
    parser.add_argument("--no-ghost", action="store_true")
    parser.add_argument("--no-static", action="store_true")
    parser.add_argument("--tcn-mode", choices=["multi", "single3", "single5"], default="multi")
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-4,
        help="Relative tolerance used by numpy.allclose for score consistency.",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-5,
        help="Absolute tolerance used by numpy.allclose for score consistency.",
    )
    return parser.parse_args()


def ensure_files(args):
    missing = []
    for path in [args.train_path, args.model_path, *args.test_datasets]:
        if not os.path.exists(path):
            missing.append(path)
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


def get_in_channels(feature_mode):
    if feature_mode == "stat":
        return 4
    if feature_mode == "phys":
        return 2
    return 6


def load_train_context(args):
    from feeders.feeder_can import CANFeeder

    feeder_args = {
        "W": args.W,
        "L": args.L,
        "s_step": args.s_step,
        "feature_mode": args.feature_mode,
        "no_ghost": args.no_ghost,
    }
    print(f"[Data] Loading normal training data for ID map: {args.train_path}")
    train_set = CANFeeder(args.train_path, split="train", **feeder_args)
    if len(train_set) == 0:
        raise RuntimeError("Training data produced zero windows.")
    return train_set, feeder_args


def build_models(args, num_nodes):
    from model.model_can_ids import Model

    model_args = {
        "num_point": num_nodes,
        "in_channels": get_in_channels(args.feature_mode),
        "deploy": False,
        "no_static": args.no_static,
        "tcn_mode": args.tcn_mode,
    }

    train_model = Model(**model_args).to(args.device)
    state_dict = torch.load(args.model_path, map_location=args.device)
    train_model.load_state_dict(state_dict)
    train_model.eval()

    deploy_model = copy.deepcopy(train_model)
    deploy_model.switch_to_deploy()
    deploy_model.eval()

    return train_model, deploy_model, model_args


def compute_basic_metrics(labels, scores):
    unique_labels = np.unique(labels)
    if unique_labels.shape[0] < 2:
        return {"auc": np.nan, "ap": np.nan}

    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(scores)
    ranks = np.empty(scores.shape[0], dtype=np.float64)

    # Average ranks for tied scores. This matches the Mann-Whitney AUC
    # definition and avoids an extra sklearn dependency in this verification.
    start = 0
    while start < scores.shape[0]:
        end = start + 1
        while end < scores.shape[0] and scores[order[end]] == scores[order[start]]:
            end += 1
        avg_rank = 0.5 * (start + end - 1) + 1.0
        ranks[order[start:end]] = avg_rank
        start = end

    pos_mask = labels == 1
    neg_mask = labels == 0
    pos_count = int(pos_mask.sum())
    neg_count = int(neg_mask.sum())
    auc = (float(ranks[pos_mask].sum()) - pos_count * (pos_count + 1) / 2.0) / (pos_count * neg_count)

    desc = np.argsort(-scores)
    sorted_labels = labels[desc]
    tp = np.cumsum(sorted_labels == 1)
    precision = tp / (np.arange(sorted_labels.shape[0]) + 1.0)
    ap = float(precision[sorted_labels == 1].sum() / pos_count)

    return {
        "auc": float(auc),
        "ap": ap,
    }


def update_diff_stats(stats, embedding_diff, score_diff, train_scores, deploy_scores):
    embedding_abs = np.abs(embedding_diff)
    score_abs = np.abs(score_diff)
    stats["num_samples"] += int(score_abs.shape[0])
    stats["embedding_l1_sum"] += float(embedding_abs.sum())
    stats["embedding_count"] += int(embedding_abs.size)
    stats["embedding_max_abs"] = max(stats["embedding_max_abs"], float(embedding_abs.max(initial=0.0)))
    stats["score_l1_sum"] += float(score_abs.sum())
    stats["score_max_abs"] = max(stats["score_max_abs"], float(score_abs.max(initial=0.0)))

    denom = np.maximum(np.abs(train_scores), 1e-12)
    rel = score_abs / denom
    stats["score_rel_sum"] += float(rel.sum())
    stats["score_max_rel"] = max(stats["score_max_rel"], float(rel.max(initial=0.0)))
    stats["embedding_sample_mean_abs"].extend(embedding_abs.mean(axis=1).tolist())
    stats["embedding_sample_max_abs"].extend(embedding_abs.max(axis=1).tolist())
    stats["score_abs"].extend(score_abs.tolist())
    stats["score_rel"].extend(rel.tolist())

    stats["train_scores"].extend(train_scores.tolist())
    stats["deploy_scores"].extend(deploy_scores.tolist())


def new_stats():
    return {
        "num_samples": 0,
        "embedding_l1_sum": 0.0,
        "embedding_count": 0,
        "embedding_max_abs": 0.0,
        "score_l1_sum": 0.0,
        "score_max_abs": 0.0,
        "score_rel_sum": 0.0,
        "score_max_rel": 0.0,
        "embedding_sample_mean_abs": [],
        "embedding_sample_max_abs": [],
        "score_abs": [],
        "score_rel": [],
        "train_scores": [],
        "deploy_scores": [],
        "labels": [],
    }


def percentile_dict(name, values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {
            f"{name}_p50": np.nan,
            f"{name}_p95": np.nan,
            f"{name}_p99": np.nan,
            f"{name}_p999": np.nan,
        }
    return {
        f"{name}_p50": float(np.quantile(values, 0.50)),
        f"{name}_p95": float(np.quantile(values, 0.95)),
        f"{name}_p99": float(np.quantile(values, 0.99)),
        f"{name}_p999": float(np.quantile(values, 0.999)),
    }


def finalize_stats(stats, args):
    num_samples = max(stats["num_samples"], 1)
    embedding_count = max(stats["embedding_count"], 1)
    train_scores = np.asarray(stats["train_scores"], dtype=np.float64)
    deploy_scores = np.asarray(stats["deploy_scores"], dtype=np.float64)
    labels = np.asarray(stats["labels"], dtype=np.int64)

    train_metrics = compute_basic_metrics(labels, train_scores)
    deploy_metrics = compute_basic_metrics(labels, deploy_scores)
    score_allclose = bool(np.allclose(train_scores, deploy_scores, rtol=args.rtol, atol=args.atol))

    result = {
        "num_samples": int(stats["num_samples"]),
        "embedding_mean_abs_diff": float(stats["embedding_l1_sum"] / embedding_count),
        "embedding_max_abs_diff": float(stats["embedding_max_abs"]),
        "score_mean_abs_diff": float(stats["score_l1_sum"] / num_samples),
        "score_max_abs_diff": float(stats["score_max_abs"]),
        "score_mean_rel_diff": float(stats["score_rel_sum"] / num_samples),
        "score_max_rel_diff": float(stats["score_max_rel"]),
        "score_allclose": score_allclose,
        "train_auc": train_metrics["auc"],
        "deploy_auc": deploy_metrics["auc"],
        "auc_abs_diff": (
            float(abs(train_metrics["auc"] - deploy_metrics["auc"]))
            if not np.isnan(train_metrics["auc"]) and not np.isnan(deploy_metrics["auc"])
            else np.nan
        ),
        "train_ap": train_metrics["ap"],
        "deploy_ap": deploy_metrics["ap"],
        "ap_abs_diff": (
            float(abs(train_metrics["ap"] - deploy_metrics["ap"]))
            if not np.isnan(train_metrics["ap"]) and not np.isnan(deploy_metrics["ap"])
            else np.nan
        ),
    }
    result.update(percentile_dict("embedding_sample_mean_abs_diff", stats["embedding_sample_mean_abs"]))
    result.update(percentile_dict("embedding_sample_max_abs_diff", stats["embedding_sample_max_abs"]))
    result.update(percentile_dict("score_abs_diff", stats["score_abs"]))
    result.update(percentile_dict("score_rel_diff", stats["score_rel"]))
    return result


def evaluate_dataset(args, dataset_path, id_map, feeder_args, train_model, deploy_model):
    from feeders.feeder_can import CANFeeder

    print(f"[Eval] {dataset_path}")
    dataset = CANFeeder(dataset_path, split="test", id_map=id_map, **feeder_args)
    if len(dataset) == 0:
        raise RuntimeError(f"{dataset_path} produced zero windows.")
    eval_dataset = dataset
    if args.max_windows_per_dataset > 0 and len(dataset) > args.max_windows_per_dataset:
        indices = np.linspace(
            0,
            len(dataset) - 1,
            num=args.max_windows_per_dataset,
            dtype=np.int64,
        ).tolist()
        eval_dataset = Subset(dataset, indices)
        print(f"[Eval] Using {len(eval_dataset)} evenly sampled windows for smoke test.")

    loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        persistent_workers=args.num_workers > 0,
    )

    stats = new_stats()
    center = train_model.center
    if not torch.allclose(center, deploy_model.center):
        raise RuntimeError("SVDD centers differ after deepcopy/deploy conversion.")

    with torch.no_grad():
        for data, labels, _ in tqdm(loader, desc=Path(dataset_path).name, leave=False):
            x = data["node_features"].to(args.device)
            adj = data["adjacency"].to(args.device)

            train_embeddings = train_model(x, adj)
            deploy_embeddings = deploy_model(x, adj)

            train_scores = torch.sum((train_embeddings - center) ** 2, dim=1)
            deploy_scores = torch.sum((deploy_embeddings - deploy_model.center) ** 2, dim=1)

            update_diff_stats(
                stats,
                (train_embeddings - deploy_embeddings).cpu().numpy(),
                (train_scores - deploy_scores).cpu().numpy(),
                train_scores.cpu().numpy(),
                deploy_scores.cpu().numpy(),
            )
            stats["labels"].extend(labels.cpu().numpy().astype(np.int64).tolist())

    summary = finalize_stats(stats, args)
    summary["dataset"] = dataset_path
    summary["file"] = Path(dataset_path).name
    return summary


def write_csv(path, rows):
    fieldnames = [
        "file",
        "num_samples",
        "embedding_mean_abs_diff",
        "embedding_max_abs_diff",
        "score_mean_abs_diff",
        "score_max_abs_diff",
        "score_mean_rel_diff",
        "score_max_rel_diff",
        "embedding_sample_mean_abs_diff_p50",
        "embedding_sample_mean_abs_diff_p95",
        "embedding_sample_mean_abs_diff_p99",
        "embedding_sample_mean_abs_diff_p999",
        "embedding_sample_max_abs_diff_p50",
        "embedding_sample_max_abs_diff_p95",
        "embedding_sample_max_abs_diff_p99",
        "embedding_sample_max_abs_diff_p999",
        "score_abs_diff_p50",
        "score_abs_diff_p95",
        "score_abs_diff_p99",
        "score_abs_diff_p999",
        "score_rel_diff_p50",
        "score_rel_diff_p95",
        "score_rel_diff_p99",
        "score_rel_diff_p999",
        "score_allclose",
        "train_auc",
        "deploy_auc",
        "auc_abs_diff",
        "train_ap",
        "deploy_ap",
        "ap_abs_diff",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def print_table(rows):
    header = (
        f"{'Dataset':22s} {'N':>8s} {'EmbMax':>11s} {'ScoreMax':>11s} "
        f"{'ScoreRelMax':>12s} {'AUC(pre)':>9s} {'AUC(dep)':>9s} {'dAUC':>9s}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['file'][:22]:22s} "
            f"{row['num_samples']:8d} "
            f"{row['embedding_max_abs_diff']:11.4e} "
            f"{row['score_max_abs_diff']:11.4e} "
            f"{row['score_max_rel_diff']:12.4e} "
            f"{row['train_auc']:9.6f} "
            f"{row['deploy_auc']:9.6f} "
            f"{row['auc_abs_diff']:9.4e}"
        )


def main():
    args = parse_args()
    ensure_files(args)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    train_set, feeder_args = load_train_context(args)
    train_model, deploy_model, model_args = build_models(args, train_set.num_nodes)
    print(f"[Model] Nodes={train_set.num_nodes}, in_channels={model_args['in_channels']}")
    print(f"[Model] Loaded training-state checkpoint: {args.model_path}")

    rows = []
    overall = new_stats()

    for dataset_path in args.test_datasets:
        row = evaluate_dataset(
            args,
            dataset_path,
            train_set.global_id_map,
            feeder_args,
            train_model,
            deploy_model,
        )
        rows.append(row)

        # Re-read compact row values into the overall accumulator through raw score
        # stats would require storing all scores. For table-level reporting, we
        # aggregate by weighted means/maxima from per-dataset summaries.
        overall["num_samples"] += row["num_samples"]
        overall["embedding_l1_sum"] += row["embedding_mean_abs_diff"] * row["num_samples"] * 64
        overall["embedding_count"] += row["num_samples"] * 64
        overall["embedding_max_abs"] = max(overall["embedding_max_abs"], row["embedding_max_abs_diff"])
        overall["score_l1_sum"] += row["score_mean_abs_diff"] * row["num_samples"]
        overall["score_max_abs"] = max(overall["score_max_abs"], row["score_max_abs_diff"])
        overall["score_rel_sum"] += row["score_mean_rel_diff"] * row["num_samples"]
        overall["score_max_rel"] = max(overall["score_max_rel"], row["score_max_rel_diff"])

    overall_row = {
        "file": "OVERALL",
        "num_samples": int(overall["num_samples"]),
        "embedding_mean_abs_diff": float(overall["embedding_l1_sum"] / max(overall["embedding_count"], 1)),
        "embedding_max_abs_diff": float(overall["embedding_max_abs"]),
        "score_mean_abs_diff": float(overall["score_l1_sum"] / max(overall["num_samples"], 1)),
        "score_max_abs_diff": float(overall["score_max_abs"]),
        "score_mean_rel_diff": float(overall["score_rel_sum"] / max(overall["num_samples"], 1)),
        "score_max_rel_diff": float(overall["score_max_rel"]),
        "score_allclose": all(row["score_allclose"] for row in rows),
        "train_auc": "",
        "deploy_auc": "",
        "auc_abs_diff": "",
        "train_ap": "",
        "deploy_ap": "",
        "ap_abs_diff": "",
    }
    rows.append(overall_row)

    csv_path = work_dir / "reparam_consistency_car_hacking.csv"
    json_path = work_dir / "reparam_consistency_car_hacking.json"
    write_csv(csv_path, rows)

    report = {
        "train_path": args.train_path,
        "test_datasets": args.test_datasets,
        "model_path": args.model_path,
        "model_args": model_args,
        "feeder_args": feeder_args,
        "tolerance": {"rtol": args.rtol, "atol": args.atol},
        "max_windows_per_dataset": args.max_windows_per_dataset,
        "rows": rows,
    }
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print_table(rows[:-1])
    print("\n[Overall]")
    print(f"  samples              : {overall_row['num_samples']}")
    print(f"  embedding max abs diff: {overall_row['embedding_max_abs_diff']:.6e}")
    print(f"  score max abs diff    : {overall_row['score_max_abs_diff']:.6e}")
    print(f"  score max rel diff    : {overall_row['score_max_rel_diff']:.6e}")
    print(f"  score allclose        : {overall_row['score_allclose']}")
    print(f"[Saved] {csv_path}")
    print(f"[Saved] {json_path}")


if __name__ == "__main__":
    main()
