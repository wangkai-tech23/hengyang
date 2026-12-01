$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

python main.py `
  --split-mode batch_file_protocol `
  --training-mode target_node `
  --data-dir data/car-hacking `
  --epochs 10 `
  --batch-size 512 `
  --profiling-max-samples 200000 `
  --normal-test-samples 200000 `
  --throughput-frames 8192 `
  --throughput-warmup 512 `
  --warmup-steps 1000 `
  --lambda-gate 0.5 `
  --decision-threshold 0.9 `
  --sigma-multiplier 3.0
