# RepCAN

车载 CAN 报文入侵检测研究源码，使用 CAN 特征和动态图、静态图融合模型，支持结构重参数化和 Deep SVDD 训练。

## 环境和数据

建议 Python 3.10。执行 `python -m pip install -r requirements.txt`。PyTorch 的安装应与运行机器的 CPU/CUDA 环境匹配。

Car-Hacking 原始文件放入 `data/Car-Hacking/`，包括 `normal_run_data.txt`、`DoS_dataset.csv`、`Fuzzy_dataset.csv`、`RPM_dataset.csv` 和 `gear_dataset.csv`。

ROAD 数据放入 `data/road/`，需要原始 ambient、attacks 和 capture_metadata.json。标签和格式说明见 `docs/ROAD_DATASET.md`。

## 检查与运行

从项目根目录执行。

```bash
python test/test_model_build.py
python test/test_rep_gcn_dynamic.py
python verify_reparam_consistency.py --help
python train_svdd.py --help
python train_svdd_road.py --help
```

Car-Hacking 默认训练命令为 `python train_svdd.py`，权重输出到 `work_dir/ablation/ours_fusion/`。默认评估命令为 `python test_only.py`。`benchmark.py` 和 `benchmark_final.py` 的默认权重路径已与该训练输出对齐。修改消融参数时，需要同步选取对应权重及模型配置。

ROAD 训练和测试参数见 `python train_svdd_road.py --help`、`python test_road_final.py --help`。

## 评估口径

保留的 Car-Hacking 训练脚本按测试集 AUC 选择最佳权重，部分评估入口在当前评估数据上选择最佳 F1 阈值。使用独立留出评估时，应增加独立验证集，在验证集选择模型和阈值后固定到测试集。当前实现的这一限制需要随结果说明。

`benchmark.py`、`benchmark_final.py` 与 `benchmark_lightweight.py` 的计时、内存及计算量范围存在差异。使用结果时请核对各入口的测量代码。论文数值尚未通过本发布包重新训练验证。

## 来源

项目在 HPI-GCN 源码基础上进行 CAN 任务适配和修改，保留的上游说明见 `docs/UPSTREAM_README.md`。原始包未提供项目级 LICENSE，发布授权信息需要项目作者进一步确认。
