# 保留文件与功能

| 文件 | 功能 |
|---|---|
| `.gitignore` | 忽略数据、日志、环境、权重、编译产物与本机状态 |
| `README.md` | 环境、数据准备、运行入口、计算口径与来源说明 |
| `ablation_test.py` | 消融实验评估 |
| `benchmark.py` | 性能与分类指标基准 |
| `benchmark_final.py` | 训练与评估基准入口（与 benchmark.py 不同） |
| `benchmark_lightweight.py` | 参数量、计算量与推理性能评估 |
| `docs/ROAD_DATASET.md` | ROAD 原始数据格式与标签说明（不含报文） |
| `docs/UPSTREAM_README.md` | 上游 HPI-GCN 原始说明，保留来源线索 |
| `feeders/__init__.py` | CAN 数据包入口 |
| `feeders/feeder_can.py` | CAN 数据解析、窗口、特征和图构建 |
| `model/REP_block/REP_GCN.py` | 动态图与静态图融合的重参数化图卷积 |
| `model/REP_block/REP_TCN.py` | 可重参数化时序卷积 |
| `model/REP_block/__init__.py` | 重参数化模块导出 |
| `model/REP_block/transforms.py` | 卷积与批归一化等参数融合工具 |
| `model/__init__.py` | 模型包入口 |
| `model/model_can_ids.py` | CAN 检测模型及 SVDD 表示 |
| `requirements.txt` | 运行及基准测试直接依赖，版本参照原环境 |
| `road_utils.py` | ROAD 路径发现、元数据、随机种子与运行配置工具 |
| `test/test_model_build.py` | 模型前向、梯度与部署转换检查 |
| `test/test_rep_gcn_dynamic.py` | 动态图卷积检查 |
| `test_fuzzy_gear.py` | Fuzzy、gear 攻击评估 |
| `test_only.py` | 加载训练权重并评估 |
| `test_road_final.py` | ROAD 评估及融合评分 |
| `train_svdd.py` | Car-Hacking 数据训练及特征、Ghost Node、静态图和 TCN 消融入口 |
| `train_svdd_road.py` | ROAD 数据训练入口 |
| `verify_reparam_consistency.py` | 重参数化前后输出一致性检查 |
| `FILES.md` | 逐文件功能清单 |
