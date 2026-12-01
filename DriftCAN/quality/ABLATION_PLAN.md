# Ablation protocol for the second contribution

Source: midterm report, section 2.2 and Figure 5. The first contribution,
RepCAN, already has separate ablation groups in section 2.1. This protocol
covers the second contribution and the later exact max update as separate
mechanisms.

## Backbone and graph context

Use the existing deduplicated four-attack split and chronological state
resets, with 9,686,080 training, 1,382,740 validation and 3,800,112 nominal
test frames. Repeat on the fixed 3,455,598-frame low-rate replay (seed 2026,
25% attack retention, all benign frames retained, causal deltas recomputed).
The nominal and low-rate replays use one validation-selected threshold per model.

- Full: Payload-CNN + Time-Encoder + max-GraphSAGE. Reuse the full checkpoint
  trained from scratch on this exact split and training configuration.
- Payload only: replace the time representation with zeros before fusion.
- Time only: replace the payload representation with zeros before fusion.
- No neighbor aggregation: keep both streams and retain the self-node
  transform, then classify without the neighbor transform.

Retrain each removed-component model from the same seed (7), for three
epochs, batch 1536, hidden width 32, AdamW with learning rate 0.001. Select
the checkpoint by validation F1 with AUROC as the tie breaker. Select model
decision thresholds on validation subject to FPR <= 5%. The detector performs
every causal graph update in this group, without a drift-gate comparison.
Report F1, AUROC, precision, recall, FPR and results within each attack band.
This experiment uses one training seed.

## Drift gating, threshold granularity, and EMA

Keep the full network weights and validation-selected classification
threshold fixed. Profile per-ID payload feature and time standard deviations
with only the standalone normal training interval. Multiply by 3 and use
a positive floor of 1e-6 for IDs with fewer than two samples. Use EMA alpha
0.1 and warm-up 1000 frames per contiguous replay segment.

Compare full graph scan, exact incremental max alone, payload-only gate,
time-only gate, dual gate with risk EMA freezing, dual gate with risk EMA
updates, and dual gate with uniform thresholds. The uniform thresholds
average the estimated valid-ID thresholds. The gates share lambda=1 for
the component comparisons; a separate validation-only sweep tries
0, 0.1, 0.25, 0.5, 1, 1.5, and 2. Select the highest cache reuse among
configurations within 0.5 percentage points of reference F1 and no more
than 0.05 percentage points above reference FPR. Lambda 0 disables cache
reuse and serves as a feasible fallback.

Report F1, AUROC, FPR, cache reuse and reuse on attack frames on both complete
test replays. The optimized batch evaluator represents a cached GraphSAGE
embedding by the last written self feature and the latest graph maximum.
Validate its branch and score results against the original Python engine.
Benchmark three interleaved runs on five fixed 16,384-frame windows taken
from the middle of the five low-rate test segments. Include encoding,
gate/update, graph projection and classification, and exclude CSV loading.
The paired latency comparison is specific to this batch implementation and
those fixed windows. Cache reuse and avoided physical full scans are distinct:
the latter can also come from exact incremental updates.

## Commands on AutoDL

```bash
conda activate stream
g++ -std=c++17 -O3 -Wall -Wextra -shared -fPIC -o gate_ablation.so gate_ablation.cpp
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u ablation_backbone.py --output results/midterm_ablation/backbone_recheck
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u ablation_gate.py --output results/midterm_ablation/gate_recheck
```

The first run writes under `results/midterm_ablation/backbone` and
`results/midterm_ablation/gate`. Both runners consume the preserved dataset
and validation metadata in `results/extended_metrics`.
