# 基于时空双重感知与动态图剪枝的车载网入侵检测模型

本项目实现一个面向车载网入侵检测的研究型工程原型，核心包含两部分：

- `DualStreamIDS`
  训练阶段使用的双流时空感知 GNN 主干
- `GatedInkStreamEngine`
  部署阶段使用的门控近似推理引擎

## 技术栈

- Python 3.9+
- PyTorch
- PyTorch Geometric
- Pandas
- Scikit-learn

## 当前能力

- 车载网 `CAN` 日志解析与特征构建
- `payload + delta_t + max-GraphSAGE` 双流建模
- `Gated-EMA + warm-up + drift pruning`
- `file_protocol` 单攻击实验
- `batch_file_protocol` 多攻击类型批量实验
- 纯计算吞吐量测试
- 导出 `JSON / CSV` 结果表

## 项目结构

```text
vehicular_ids/
  data/
    dataset.py
    graph_builder.py
    schemas.py
  engines/
    inference.py
    gated_ink_stream.py
  models/
    model.py
    dual_stream_ids.py
  utils/
    state_memory.py
    tensor_checks.py
examples/
  run_demo.py
tests/
main.py
smoke_test.py
run_experiments.sh
run_experiments.ps1
```

## 快速检查

安装依赖：

```bash
pip install -r requirements.txt
```

运行烟雾测试：

```bash
python smoke_test.py
```

运行单元测试：

```bash
python -m unittest discover -s tests
```

## 实验模式

### 1. `chronological`

按单一数据集时间顺序切分 `train / val / test`。

适合：

- 本地联调
- 结构验证
- 小规模快速试跑

### 2. `file_protocol`

使用更接近 IDS 研究习惯的协议：

- `normal_run_data.txt` 作为训练/验证/阈值统计数据
- 指定某个攻击文件作为测试攻击流量
- 同时从正常流量尾部拼接一段正常样本进入测试集

适合：

- 单攻击类型实验
- 分析某一种攻击的指标与剪枝行为

### 3. `batch_file_protocol`

自动遍历多个攻击文件并汇总结果表。

当前默认遍历：

- `DoS_dataset.csv`
- `Fuzzy_dataset.csv`
- `RPM_dataset.csv`
- `gear_dataset.csv`

适合：

- 正式实验
- 批量生成论文/毕业设计结果表

## 训练模式

### 1. `batch_graph`

把一个 batch 视为一张小图进行训练。

优点：

- 简单
- 训练速度通常更快

缺点：

- 与部署阶段“目标节点 + 全局图缓存”的语义不完全一致

### 2. `target_node`

按时间顺序训练，并在 epoch 内持续维护 `global_node_features`。

优点：

- 更贴近部署阶段的流式图状态演化
- 更贴近本项目的设计目标

建议：

- 正式实验优先使用 `target_node`

## 实验运行

### 本地单攻击快速试跑

```bash
python main.py \
  --split-mode file_protocol \
  --training-mode target_node \
  --data-dir data/car-hacking \
  --attack-file DoS_dataset.csv \
  --epochs 1 \
  --batch-size 8 \
  --train-max-samples 32 \
  --eval-max-samples 16 \
  --profiling-max-samples 16 \
  --normal-test-samples 16 \
  --throughput-frames 8 \
  --throughput-warmup 2 \
  --warmup-steps 4 \
  --lambda-gate 0.5 \
  --decision-threshold 0.9 \
  --sigma-multiplier 3.0
```

注意：

- 这类超小参数只用于本地联调
- 不能作为正式实验结果

### AutoDL 单攻击正式实验

```bash
python main.py \
  --split-mode file_protocol \
  --training-mode target_node \
  --data-dir data/car-hacking \
  --attack-file DoS_dataset.csv \
  --epochs 10 \
  --batch-size 512 \
  --profiling-max-samples 200000 \
  --normal-test-samples 200000 \
  --throughput-frames 8192 \
  --throughput-warmup 512 \
  --warmup-steps 1000 \
  --lambda-gate 0.5 \
  --decision-threshold 0.9 \
  --sigma-multiplier 3.0
```

### AutoDL 批量正式实验

```bash
python main.py \
  --split-mode batch_file_protocol \
  --training-mode target_node \
  --data-dir data/car-hacking \
  --epochs 10 \
  --batch-size 512 \
  --profiling-max-samples 200000 \
  --normal-test-samples 200000 \
  --throughput-frames 8192 \
  --throughput-warmup 512 \
  --warmup-steps 1000 \
  --lambda-gate 0.5 \
  --decision-threshold 0.9 \
  --sigma-multiplier 3.0
```

## 结果文件

实验运行后会在 `artifacts/` 下输出：

- `dual_stream_ids.pt`
  单实验模式下保存的模型权重
- `evaluation_results.json`
  完整实验结果
- `evaluation_results.csv`
  适合直接导入 Excel / Pandas 的结果表

## 关键指标说明

- `accuracy / precision / recall / f1 / auroc / fpr`
  分类性能指标
- `safe_skip_ratio`
  安全分支直接复用缓存的比例
- `local_update_ratio`
  风险分支下只做局部更新、跳过全图重算的比例
- `full_recompute_ratio`
  必须执行全图 GNN 重算的比例
- `warmup_ratio`
  warm-up 阶段样本比例
- `pruning_ratio`
  总剪枝率，定义为：
  `safe_skip_ratio + local_update_ratio`
- `full_graph_fps / inkstream_fps / speedup`
  纯计算吞吐量对比

## AutoDL 建议参数

### 不要继续用本地裁剪参数

下面这些参数在本地只是为了验证代码链路，不适合正式实验：

- `--train-max-samples 32`
- `--eval-max-samples 16`
- `--profiling-max-samples 16`

正式实验中建议：

- 不传 `--train-max-samples`
- 不传 `--eval-max-samples`
- 或者把它们设成非常大的值，仅在显存/时间不够时再裁剪

### 推荐起步参数

如果 AutoDL 是常见的单卡 GPU 环境，建议从下面开始：

- `epochs=10`
- `batch-size=512`
- `profiling-max-samples=200000`
- `normal-test-samples=200000`
- `throughput-frames=8192`
- `throughput-warmup=512`
- `warmup-steps=1000`

### 如果显存吃紧

按这个顺序调小：

1. `batch-size`
2. `throughput-frames`
3. `profiling-max-samples`
4. `normal-test-samples`

建议显存压力下的保守配置：

- `batch-size=256`
- `profiling-max-samples=100000`
- `normal-test-samples=100000`

### 如果 GPU 较强

可以尝试：

- `epochs=15`
- `batch-size=1024`
- `profiling-max-samples=300000`
- `normal-test-samples=300000`

前提是显存和运行时长允许。

## 复制到 AutoDL 之后的步骤

### 1. 上传代码与数据

把整个项目目录复制到 AutoDL，例如：

```bash
./vehicular-ids
```

并确认数据目录存在：

```text
data/car-hacking/
  DoS_dataset.csv
  Fuzzy_dataset.csv
  RPM_dataset.csv
  gear_dataset.csv
  normal_run_data.txt
```

### 2. 进入项目目录

```bash
cd ./vehicular-ids
```

### 3. 创建并激活环境

如果 AutoDL 自带 Conda：

```bash
conda create -n vehicular_ids python=3.10 -y
conda activate vehicular_ids
```

### 4. 安装依赖

```bash
pip install -r requirements.txt
```

### 5. 先做一次烟雾检查

```bash
python smoke_test.py
python -m unittest discover -s tests
```

### 6. 先跑单攻击实验

```bash
python main.py \
  --split-mode file_protocol \
  --training-mode target_node \
  --data-dir data/car-hacking \
  --attack-file DoS_dataset.csv \
  --epochs 10 \
  --batch-size 512 \
  --profiling-max-samples 200000 \
  --normal-test-samples 200000 \
  --throughput-frames 8192 \
  --throughput-warmup 512 \
  --warmup-steps 1000 \
  --lambda-gate 0.5 \
  --decision-threshold 0.9 \
  --sigma-multiplier 3.0
```

### 7. 单攻击结果正常后，再跑批量实验

```bash
bash run_experiments.sh
```

或者：

```bash
python main.py \
  --split-mode batch_file_protocol \
  --training-mode target_node \
  --data-dir data/car-hacking \
  --epochs 10 \
  --batch-size 512 \
  --profiling-max-samples 200000 \
  --normal-test-samples 200000 \
  --throughput-frames 8192 \
  --throughput-warmup 512 \
  --warmup-steps 1000 \
  --lambda-gate 0.5 \
  --decision-threshold 0.9 \
  --sigma-multiplier 3.0
```

### 8. 查看结果

```bash
cat artifacts/evaluation_results.csv
```

重点看：

- `auroc`
- `f1`
- `safe_skip_ratio`
- `local_update_ratio`
- `full_recompute_ratio`
- `speedup`

## 一键脚本

Linux / AutoDL：

```bash
bash run_experiments.sh
```

Windows / PowerShell：

```powershell
.\run_experiments.ps1
```

## 说明

- 本工程强调 OOP、模块低耦合与张量形状安全
- 关键逻辑尤其是 EMA 更新、Warm-up、阈值判断、局部更新条件，均带有详细中文注释
- 当前版本已经具备研究原型能力，但正式论文级结果仍建议在 AutoDL 上使用完整数据和正常规模参数运行
