"""Compare exact incremental max with full max on the same model and frames."""
import ctypes
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch


def load_kernel():
    lib = ctypes.CDLL(str(Path(__file__).with_name("stream_max.so")))
    kernel = lib.stream_max
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    kernel.argtypes = [f32, i64, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
                       ctypes.c_bool, f32]
    kernel.restype = ctypes.c_int64
    return kernel


@torch.inference_mode()
def run_stream(model, segments, nodes, incremental):
    kernel = load_kernel()
    model.eval()
    margins = []
    total_scans = 0
    graph_seconds = 0.0
    device = next(model.parameters()).device
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = perf_counter()
    for segment in segments:
        size = len(segment.y)
        encoded_batches = (
            model.encode_node_features(
                segment.payload[start:start + 16384], segment.dt[start:start + 16384]
            )["h_node_fused"] for start in range(0, size, 16384)
        )
        fused = torch.cat(list(encoded_batches))
        features = np.ascontiguousarray(fused.cpu().numpy(), dtype=np.float32)
        ids = np.ascontiguousarray(segment.node.cpu().numpy(), dtype=np.int64)
        maxima = np.empty_like(features)
        graph_started = perf_counter()
        scans = kernel(features, ids, size, nodes, features.shape[1], incremental, maxima)
        graph_seconds += perf_counter() - graph_started
        total_scans += scans
        for start in range(0, size, 16384):
            part = slice(start, start + 16384)
            neighbors = torch.from_numpy(maxima[part]).to(device)
            graph = model.gnn.lin_l(neighbors) + model.gnn.lin_r(fused[part])
            logits = model.classify_embeddings(graph)
            margins.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
    elapsed = perf_counter() - started
    return np.concatenate(margins), total_scans, graph_seconds, elapsed


def compare_streams(model, segments, nodes):
    warmup = [replace(
        s, node=s.node[:4096], payload=s.payload[:4096], dt=s.dt[:4096], y=s.y[:4096]
    ) for s in segments]
    run_stream(model, warmup, nodes, False)
    run_stream(model, warmup, nodes, True)
    times = {False: [], True: []}
    for order in [(False, True), (True, False), (False, True)]:
        results = {}
        for mode in order:
            margins, scans, graph_s, total_s = run_stream(model, segments, nodes, mode)
            times[mode].append((graph_s, total_s))
            results[mode] = (margins, scans)
        np.testing.assert_array_equal(results[False][0], results[True][0])
    full_graph_s, full_s = [median(values) for values in zip(*times[False])]
    fast_graph_s, fast_s = [median(values) for values in zip(*times[True])]
    _, full_scans = results[False]
    fast, fast_scans = results[True]
    return fast, {
        "scan_skip_ratio": 1 - fast_scans / full_scans,
        "graph_scan_speedup": full_graph_s / fast_graph_s,
        "pipeline_speedup": full_s / fast_s,
        "full_seconds": full_s,
        "incremental_seconds": fast_s,
        "full_scans": full_scans,
        "incremental_scans": fast_scans,
        "outputs_identical": True,
        "timing_repeats": len(times[False]),
    }
