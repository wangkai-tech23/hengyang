# DriftCAN

车载 CAN 报文入侵检测研究源码，包含载荷与时间双流模型、漂移门控和图聚合计算。

## 目录

`mainline/` 提供命令行训练、校准和流式评估。`quality/` 提供时间顺序划分、跨文件去重、统一模型、低频注入回放、消融和效率评估。

两个目录中的入口和数据接口存在差异，请分别在对应目录运行。`quality/` 的时间戳使用双精度，并提供共享 capture 加载接口。

## 环境和数据

建议 Python 3.10。进入相应目录执行 `python -m pip install -r requirements.txt`。

在运行目录下准备 `data/car-hacking/normal_run_data.txt`、`DoS_dataset.csv`、`Fuzzy_dataset.csv`、`RPM_dataset.csv` 和 `gear_dataset.csv`。使用 Car-Hacking 原始文件格式。数据文件名区分大小写。

## 功能检查

在 `mainline/` 或 `quality/` 中运行以下命令。单元测试使用代码生成的模拟报文。

```bash
python smoke_test.py
python -m unittest discover -s tests
```

命令行训练参数见 `mainline/README.md` 和 `mainline/run_experiments.sh`。

## 研究实验

`quality/` 的 C++ 内核和 `/proc/self/status` 内存采样流程面向 Linux。需要 g++ 编译器。进入 `quality/`，准备数据和依赖后执行 `bash RUN_PIPELINE.sh`。该脚本依次生成后续步骤读取的权重、capture 缓存、指标和消融结果，输出到 `quality/results/`。完整运行需要训练模型和回放数据。

输出目录已存在时，部分原始入口会拒绝覆盖。重新实验请先在本地另行保存已有结果，并在空的输出目录运行。

`QUALITY_RUN.md` 和 `ABLATION_PLAN.md` 保留实验协议，完整执行顺序以 `RUN_PIPELINE.sh` 为准。

精确增量最大值计算与漂移门控是不同的推理路径。`low_rate_metrics.py` 评估精确增量路径，`gate_main_tables.py` 和 `gate_tables_matched.py` 评估门控路径。报告时应标明路径、数据划分、阈值和计时范围。

`low_rate_report.py` 同时计算 Balanced Accuracy、标准化部分 AUC 和给定攻击占比下估计的 Precision，应保留完整指标名称。普通 ROC-AUC 和 Accuracy 由基础评估脚本提供。

`finalize_ablation.py` 与后续门控制表代码包含历史结果一致性断言。验证集选择的 lambda 或参考计数发生变化时可能触发断言，应核查对应实验条件。

训练与测试数值由实际运行生成。本源码包未验证论文表格数值的复现。原始包未提供项目级 LICENSE，授权信息需要项目作者进一步确认。
