# 保留文件与功能

| 文件 | 功能 |
|---|---|
| `.gitignore` | 忽略数据、日志、环境、权重、编译产物与本机状态 |
| `README.md` | 环境、数据准备、运行入口、计算口径与来源说明 |
| `mainline/README.md` | 原项目使用说明 |
| `mainline/examples/run_demo.py` | 演示运行入口 |
| `mainline/main.py` | 训练、校准、流式评估和命令行主入口 |
| `mainline/requirements.txt` | 原包提供的 Python 依赖要求 |
| `mainline/run_experiments.ps1` | PowerShell 实验启动脚本与参数 |
| `mainline/run_experiments.sh` | Linux 实验启动脚本与参数 |
| `mainline/smoke_test.py` | 模型与流式引擎冒烟检查 |
| `mainline/tests/test_dataset.py` | 数据解析测试 |
| `mainline/tests/test_inference_step3.py` | 推理引擎测试 |
| `mainline/tests/test_main_pipeline.py` | 数据划分、指标和主流程测试 |
| `mainline/tests/test_model_step2.py` | 模型功能测试 |
| `mainline/tests/test_shapes.py` | 张量形状及另一套模型测试 |
| `mainline/tests/test_stateful_target_node.py` | 带状态目标节点测试 |
| `mainline/vehicular_ids/__init__.py` | Python 包初始化与导出 |
| `mainline/vehicular_ids/data/__init__.py` | Python 包初始化与导出 |
| `mainline/vehicular_ids/data/dataset.py` | CAN 文件解析、时间特征与数据集 |
| `mainline/vehicular_ids/data/graph_builder.py` | 滑动窗口动态图构建 |
| `mainline/vehicular_ids/data/schemas.py` | CAN 报文及图数据类型 |
| `mainline/vehicular_ids/engines/__init__.py` | Python 包初始化与导出 |
| `mainline/vehicular_ids/engines/gated_ink_stream.py` | 另一套门控流式引擎，示例及测试使用 |
| `mainline/vehicular_ids/engines/inference.py` | 主流式门控推理引擎 |
| `mainline/vehicular_ids/models/__init__.py` | Python 包初始化与导出 |
| `mainline/vehicular_ids/models/dual_stream_ids.py` | 另一套双流模型，示例及测试使用 |
| `mainline/vehicular_ids/models/model.py` | 主双流时空 GraphSAGE 模型 |
| `mainline/vehicular_ids/utils/__init__.py` | Python 包初始化与导出 |
| `mainline/vehicular_ids/utils/state_memory.py` | 节点状态存储 |
| `mainline/vehicular_ids/utils/tensor_checks.py` | 张量维度与形状检查 |
| `quality/ABLATION_PLAN.md` | 消融设置、选择规则与运行说明 |
| `quality/QUALITY_RUN.md` | 实验协议、运行顺序及计时口径说明 |
| `quality/RUN_PIPELINE.sh` | 构建五个 C++ 内核并按依赖顺序运行训练、评估、计时与消融 |
| `quality/ablation_backbone.py` | 主干网络消融 |
| `quality/ablation_gate.py` | 门控策略消融和验证集参数选择 |
| `quality/aligned_mlp_comparison.py` | 相同划分和阈值规则下的 MLP 基线 |
| `quality/causal_quality.py` | 时间顺序划分下的训练与评估 |
| `quality/finalize_ablation.py` | 按验证集参数运行消融 |
| `quality/gate_ablation.cpp` | 门控消融 C++ 内核 |
| `quality/gate_ablation_benchmark.cpp` | 门控消融计时 C++ 内核 |
| `quality/gate_chunk.cpp` | 分块门控 C++ 内核 |
| `quality/gate_main_tables.py` | 主实验门控评估表生成 |
| `quality/gate_tables_matched.py` | 采用相同编码和预测路径的对照评估 |
| `quality/incremental_quality.py` | 精确增量最大值与完整扫描比较 |
| `quality/low_rate_metrics.py` | 低攻击比例回放指标和速度比较 |
| `quality/low_rate_report.py` | 不平衡与低误报率指标报告 |
| `quality/main.py` | 训练、校准、流式评估和命令行主入口 |
| `quality/requirements.txt` | 原包提供的 Python 依赖要求 |
| `quality/rerun_quality.py` | 检查已有检测器、指标计算和统一训练 |
| `quality/smoke_test.py` | 模型与流式引擎冒烟检查 |
| `quality/stream_max.cpp` | 精确增量最大值 C++ 内核 |
| `quality/stream_max_chunk.cpp` | 分块流式最大值 C++ 内核 |
| `quality/tests/test_dataset.py` | 数据解析测试 |
| `quality/tests/test_inference_step3.py` | 推理引擎测试 |
| `quality/tests/test_main_pipeline.py` | 数据划分、指标和主流程测试 |
| `quality/tests/test_model_step2.py` | 模型功能测试 |
| `quality/tests/test_shapes.py` | 张量形状及另一套模型测试 |
| `quality/tests/test_stateful_target_node.py` | 带状态目标节点测试 |
| `quality/timing_stress.py` | 逐报文阶段计时与低攻击比例回放 |
| `quality/unified_quality.py` | 跨文件去重、统一数据划分及评估 |
| `quality/vehicular_ids/__init__.py` | Python 包初始化与导出 |
| `quality/vehicular_ids/data/__init__.py` | Python 包初始化与导出 |
| `quality/vehicular_ids/data/dataset.py` | CAN 文件解析、时间特征与数据集 |
| `quality/vehicular_ids/data/graph_builder.py` | 滑动窗口动态图构建 |
| `quality/vehicular_ids/data/schemas.py` | CAN 报文及图数据类型 |
| `quality/vehicular_ids/engines/__init__.py` | Python 包初始化与导出 |
| `quality/vehicular_ids/engines/gated_ink_stream.py` | 另一套门控流式引擎，示例及测试使用 |
| `quality/vehicular_ids/engines/inference.py` | 主流式门控推理引擎 |
| `quality/vehicular_ids/models/__init__.py` | Python 包初始化与导出 |
| `quality/vehicular_ids/models/dual_stream_ids.py` | 另一套双流模型，示例及测试使用 |
| `quality/vehicular_ids/models/model.py` | 主双流时空 GraphSAGE 模型 |
| `quality/vehicular_ids/utils/__init__.py` | Python 包初始化与导出 |
| `quality/vehicular_ids/utils/state_memory.py` | 节点状态存储 |
| `quality/vehicular_ids/utils/tensor_checks.py` | 张量维度与形状检查 |
| `FILES.md` | 逐文件功能清单 |
