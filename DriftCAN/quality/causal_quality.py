"""Chronological quality comparison using the DualStreamIDS backbone."""
import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn

from main import MainConfig, prepare_file_protocol_data, set_seed
from vehicular_ids.models.model import DualStreamIDS, DualStreamIDSConfig


class TimedIDS(DualStreamIDS):
    def encode_node_features(self, payload_raw, delta_t):
        return super().encode_node_features(payload_raw, torch.log1p(delta_t * 1000.0))

    def causal_logits(self, ids, payload, delta_t, state):
        """One exact all-neighbor max GraphSAGE update per frame."""
        fused = self.encode_node_features(payload, delta_t)["h_node_fused"]
        changed, inverse = torch.unique(ids, return_inverse=True)
        pos = torch.arange(1, len(ids) + 1, device=ids.device)
        latest = torch.zeros((len(ids), len(changed)), device=ids.device, dtype=torch.long)
        latest[pos - 1, inverse] = pos
        latest = latest.cummax(dim=0).values
        gathered = fused[(latest - 1).clamp(min=0)]
        live = torch.where(latest.unsqueeze(-1) > 0, gathered, state[changed].unsqueeze(0))
        changed_mask = torch.zeros(len(state), dtype=torch.bool, device=ids.device)
        changed_mask[changed] = True
        other_max = state.masked_fill(changed_mask.unsqueeze(-1), -torch.inf).amax(dim=0)
        neighbors = torch.maximum(live.amax(dim=1), other_max)
        graph = self.gnn.lin_l(neighbors) + self.gnn.lin_r(fused)
        with torch.no_grad():
            state[changed] = fused[latest[-1] - 1].detach()
        return self.classify_embeddings(graph)


@dataclass
class Segment:
    node: torch.Tensor
    payload: torch.Tensor
    dt: torch.Tensor
    y: torch.Tensor


def stream_segments(dataset, split_segments, device, cap=0):
    for indices in split_segments:
        if not indices:
            continue
        if cap and len(indices) > cap:
            start = (len(indices) - cap) // 2
            indices = indices[start:start + cap]
        source_pos = np.searchsorted(dataset.offsets, indices[0], side="right") - 1
        source = dataset.datasets[source_pos]
        idx = torch.as_tensor(np.asarray(indices) - dataset.offsets[source_pos])
        ids = source.node_idx[idx]
        ts = source.timestamps[idx].reshape(-1)
        order = ids.argsort(stable=True)
        sorted_ids = ids[order]
        ordered_ts = ts[order]
        dt = torch.zeros(len(indices))
        dt[order[1:]] = torch.where(
            sorted_ids[1:] == sorted_ids[:-1], ordered_ts[1:] - ordered_ts[:-1], 0.0
        ).float()
        yield Segment(ids.to(device), source.payload_raw[idx].to(device),
                      dt.reshape(-1, 1).to(device), source.labels[idx].to(device))


def run_classifier(model, segments, nodes, batch_size, optimizer=None):
    model.train(optimizer is not None)
    output, labels = [], []
    for segment in segments:
        state = segment.payload.new_zeros(nodes, model.config.hidden_dim)
        for start in range(0, len(segment.y), batch_size):
            batch = slice(start, start + batch_size)
            with torch.set_grad_enabled(optimizer is not None):
                logits = model.causal_logits(segment.node[batch], segment.payload[batch],
                                             segment.dt[batch], state)
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(logits, segment.y[batch])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                else:
                    output.append((logits[:, 1] - logits[:, 0]).detach())
        if optimizer is None:
            labels.append(segment.y)
    if optimizer is None:
        return torch.cat(labels).cpu().numpy(), torch.cat(output).cpu().numpy()


def validation_threshold(labels, margins, max_fpr):
    fpr, recall, thresholds = roc_curve(labels, margins, drop_intermediate=False)
    positive = (labels == 1).sum()
    tp = recall * positive
    fp = fpr * (len(labels) - positive)
    f1 = 2 * tp / np.maximum(positive + tp + fp, 1)
    allowed = np.flatnonzero((fpr <= max_fpr) & np.isfinite(thresholds))
    if not len(allowed):
        return float(np.nextafter(np.max(margins), np.float32(np.inf)))
    return float(thresholds[allowed[np.argmax(f1[allowed])]])


def metrics(labels, margins, threshold):
    pos = labels == 1
    pred = margins >= threshold
    tp = np.count_nonzero(pos & pred)
    fp = np.count_nonzero(~pos & pred)
    return {
        "f1": 2 * tp / (int(pos.sum()) + tp + fp),
        "auroc": float(roc_auc_score(labels, margins)),
        "fpr": fp / int((~pos).sum()),
        "recall": tp / int(pos.sum()),
        "threshold": threshold,
        "frames": len(labels),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("attack_file")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--train-cap", type=int, default=0)
    p.add_argument("--eval-cap", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--max-fpr", type=float, default=0.05)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    set_seed(7)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = MainConfig(attack_file=args.attack_file, split_mode="file_protocol",
                        split_gap_seconds=1.0, normal_test_samples=0,
                        attack_train_mode="envelope_full")
    print("Preparing", args.attack_file, device, flush=True)
    data = prepare_file_protocol_data(config)
    print(*data.audit_messages, sep="\n", flush=True)
    nodes = data.train_dataset.num_nodes
    train = list(stream_segments(data.train_dataset, data.train_segments, device, args.train_cap))
    val = list(stream_segments(data.val_dataset, data.val_segments, device, args.eval_cap))
    test = list(stream_segments(data.test_dataset, data.test_segments, device, args.eval_cap))
    for name, segments in (("train", train), ("val", val), ("test", test)):
        labels = torch.cat([s.y for s in segments])
        counts = labels.bincount(minlength=2).tolist()
        print(name, counts, flush=True)
        if min(counts) == 0:
            raise RuntimeError(f"{name} does not contain both labels")
    model = TimedIDS(DualStreamIDSConfig(hidden_dim=32)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    best = None
    from incremental_quality import compare_streams

    if args.checkpoint is None:
        for epoch in range(args.epochs):
            start = time.perf_counter()
            run_classifier(model, train, nodes, args.batch_size, opt)
            y, margin = run_classifier(model, val, nodes, args.batch_size)
            score = metrics(y, margin, validation_threshold(y, margin, args.max_fpr))
            print("epoch", epoch + 1, score, "seconds", round(time.perf_counter() - start, 1), flush=True)
            if best is None or (score["f1"], score["auroc"]) > (best["f1"], best["auroc"]):
                best = score
                torch.save(model.state_dict(), args.output / "checkpoint.pt")
        model.load_state_dict(torch.load(args.output / "checkpoint.pt", map_location=device, weights_only=True))
    else:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
        y, margin = run_classifier(model, val, nodes, args.batch_size)
        best = metrics(y, margin, validation_threshold(y, margin, args.max_fpr))
    y, reference = run_classifier(model, test, nodes, args.batch_size)
    margin, compute = compare_streams(model, test, nodes)
    np.testing.assert_allclose(margin, reference, rtol=1e-5, atol=1e-5)
    final = metrics(y, margin, best["threshold"])
    result = {
        "attack": args.attack_file, "validation": best,
        "full_graph_test": final, "incremental_test": final,
        "compute": compute,
    }
    print(json.dumps(result), flush=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
