# CAN IDS quality run

This directory is a copy of the AutoDL source. The data directory points to the
original captures. Each run writes its own checkpoint and metrics directory.

The experiment uses distinct chronological train/validation/test segments from
the normal capture and from each attack envelope (first through last attack).
Both labels remain in each attack-envelope segment. Each split has a one-second
gap from the previous split, and streaming state resets between recordings.
Only validation predictions choose the checkpoint and decision threshold.
The threshold search considers all distinct logit margins and maximizes
validation F1 subject to validation FPR <= 5%.

Absolute timestamps stay in float64 until subtraction. The time encoder reads
log(1 + milliseconds). The full-graph reference uses one latest feature per CAN
ID at the time of each frame, including during training. Its one-layer max
GraphSAGE is algebraically reduced over the full graph with self-loops.

Exact incremental max tracks the current feature maximum. It scans all nodes
when an old maximum contributor decreases and updates the maximum directly in
all other cases. The comparison verifies identical margins on every test frame.
Scan skip ratio counts complete max scans avoided. Pipeline speedup times
batched feature encoding, graph aggregation, and classification on AutoDL
(GPU encoders and classifier, CPU graph kernel), excluding data loading. The
ratio is separate from the original Gated-EMA benchmark.

The test scope is the held-out time intervals within the same recordings. It
does not establish generalization to unseen cars or new captures.

## Reproduce

```bash
conda activate stream
g++ -std=c++17 -O3 -Wall -Wextra -shared -fPIC -o stream_max.so stream_max.cpp
for attack in DoS Fuzzy RPM gear; do
  batch=1024
  if [ "$attack" = "DoS" ]; then batch=384; fi
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u causal_quality.py \
    "${attack}_dataset.csv" --epochs 4 --batch-size "$batch" \
    --output "repro/${attack}"
done
```

See each output directory's `metrics.json` and `checkpoint.pt`.

## Extended metrics and shared captures

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u rerun_quality.py --output results/recheck
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u unified_quality.py --output results/recheck
```

The recheck reads the four saved checkpoints, fixes the previous validation
thresholds, and reports Accuracy, Precision, AUROC, F1, Recall, FPR, AP, MCC, and
confusion counts. The RPM audit independently counts reversed and tied score
pairs and measures repeated attack CAN ID/payload patterns.

The unified run deduplicates shared frames across the four CSV captures using
the timestamp, CAN ID, and normalized payload. It assigns each unique frame
to at most one split, using chronological train/validation/test intervals
within each attack's band, one-second gaps, and a separate pure-normal capture.
All recording time ranges are used except the purge gaps. This is within-capture
evaluation; class bands are separated in time, and held-out data for one class
can precede training data for another.

Preparation is test feature construction and transfer from parsed captures.
Inference includes encoding, exact incremental graph aggregation, classification
and transfers. Detection adds score thresholding. Timing is batched replay,
excludes raw files, and uses three repeated runs. CPU peak RSS includes resident
parsed/test data; GPU allocated peak and incremental allocation are reported
separately. Pruning is the fraction of full max scans avoided.

## RepCAN per-message timing and lower-rate replay

```bash
g++ -std=c++17 -O3 -Wall -Wextra -shared -fPIC -o stream_max_chunk.so stream_max_chunk.cpp
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u timing_stress.py --output results/rep_timing_recheck
```

Processing measures batch retrieval from already parsed captures, ID mapping,
online inter-arrival feature construction, and input tensor preparation.
Detection measures input transfer and the detector forward pass, with CUDA
synchronized around the timed region. Output export, thresholding, offline
capture parsing, and metrics are outside those timers. Inference is processing
plus detection. Each stage is divided by physical CAN messages and reported
in ms/message. The benchmark uses three repeats, batches of 512, and state
that persists across batches. Deployment RAM is process RSS after warm-up
and before opening any test data. GPU peak uses PyTorch allocated memory.

Low-rate replay is a separate stress scenario. All benign frames and their
timestamps are retained. Each originally labeled attack frame is kept with
probability 0.25 using seed 2026, and time intervals are recomputed on the
replayed stream. Models, thresholds, labels of retained frames, and original
nominal results are unchanged. Measured stress scores are reported as measured.

To reproduce the complete low-rate table (including matched full-scan speedup):

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u low_rate_metrics.py --output results/low_rate_recheck
```

Both detector modes replay the same retained frames with the same weights and
validation threshold. Detection speedup is full-scan detection time divided by
incremental detection time, with three alternating repeats and 512 messages per
batch. Exact scores are compared for each pair of runs.
