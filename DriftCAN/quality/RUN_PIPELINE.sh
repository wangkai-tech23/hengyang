#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
mkdir -p results
for kernel in stream_max stream_max_chunk gate_chunk gate_ablation gate_ablation_benchmark; do
  g++ -std=c++17 -O3 -Wall -Wextra -shared -fPIC -o "$kernel.so" "$kernel.cpp"
done
for attack in DoS Fuzzy RPM gear; do
  batch=1024
  if [ "$attack" = DoS ]; then batch=384; fi
  python -u causal_quality.py "${attack}_dataset.csv" --epochs 4 --batch-size "$batch" --output "results/${attack}_full"
done
python -u rerun_quality.py --output results/extended_metrics
python -u unified_quality.py --output results/extended_metrics
python -u timing_stress.py --output results/rep_timing_reference
python -u low_rate_metrics.py --output results/low_rate_complete
python -u low_rate_report.py --output results/low_rate_report
python -u aligned_mlp_comparison.py --output results/aligned_mlp
python -u ablation_backbone.py --output results/midterm_ablation/backbone
python -u ablation_gate.py --output results/midterm_ablation/gate
python -u finalize_ablation.py --output results/midterm_ablation/final_matched
python -u gate_main_tables.py --output results/gate_main_tables
python -u gate_tables_matched.py --output results/gate_tables_matched
