import os
import torch
import numpy as np
import argparse
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, confusion_matrix, 
    accuracy_score, precision_score, recall_score, average_precision_score
)
from tqdm import tqdm

# 引入项目模块
from feeders.feeder_can import CANFeeder
from model.model_can_ids import Model

# ==========================================
# 1. 动态配置 (复用 train_svdd 逻辑)
# ==========================================
def get_config():
    parser = argparse.ArgumentParser(description="Final Test Agent (Official Metrics)")
    parser.add_argument('--mode', type=str, default='all', choices=['all', 'stat', 'phys'], 
                        help='Feature Mode used during training')
    # === 【新增命令行参数】 ===
    parser.add_argument('--no_ghost', action='store_true', 
                        help='Ablation: Disable Ghost Node (Drop unknown IDs)')
    # 新增 no_static 参数
    parser.add_argument('--no_static', action='store_true', 
                        help='Ablation: Disable Static Graph Topology')
    # === 【新增命令行参数】 ===
    parser.add_argument('--tcn_mode', type=str, default='multi', choices=['single3', 'single5', 'multi'], 
                        help='Ablation: Multi-scale Receptive Field (TCN branches)')
    
    args = parser.parse_args()

    # 自动匹配路径
    if args.mode == 'stat':
        in_channels = 4
        work_subdir = 'variant_a_stat'
    elif args.mode == 'phys':
        in_channels = 2
        work_subdir = 'variant_b_phys'
    else:
        in_channels = 6
        work_subdir = 'ours_fusion'
        
    # === 【修改工作目录路径解析】 ===
    if args.no_ghost:
        work_subdir = f"{work_subdir}_wo_ghost"
    if args.no_static: # 新增目录区分以读取正确的权重
        work_subdir = f"{work_subdir}_wo_static"
    if args.tcn_mode != 'multi':
        work_subdir = f"{work_subdir}_{args.tcn_mode}" # 自动为 single3/single5 创建独立目录

    config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'batch_size': 64,
        'model_path': f'./work_dir/ablation/{work_subdir}/best_model.pth',
        'train_data': 'data/Car-Hacking/normal_run_data.txt',
        
        # 你的四个数据集
        'test_datasets': [
            'data/Car-Hacking/DoS_dataset.csv',
            'data/Car-Hacking/Fuzzy_dataset.csv',
            'data/Car-Hacking/gear_dataset.csv',
            'data/Car-Hacking/RPM_dataset.csv'
        ],
        
        'feeder_args': {
            'W': 50, 'L': 5, 's_step': 25,
            'feature_mode': args.mode, # 关键：透传模式
            'no_ghost': args.no_ghost # <--- 透传给 Feeder
        },
        'model_args': {
            'in_channels': in_channels, # 关键：透传通道
            'deploy': False,
            'no_static': args.no_static, # 透传给 Model
            'tcn_mode': args.tcn_mode # <--- 透传给 Model
        }
    }
    return config, args.mode

# ==========================================
# 2. 指标计算 (完全复刻 benchmark_final.py)
# ==========================================
def calculate_metrics(labels, scores):
    """
    计算最佳阈值下的所有分类指标
    逻辑来源: benchmark_final.py
    """
    if len(set(labels)) < 2: 
        return {'auc': 0.0, 'accuracy': 0.0, 'precision': 0.0, 
                'recall': 0.0, 'f1': 0.0, 'fpr': 0.0}
        
    auc = roc_auc_score(labels, scores)
    precisions, recalls, thresholds = precision_recall_curve(labels, scores)
    
    # 计算 F1 (使用 benchmark_final.py 的 1e-8 稳定性处理)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    
    # 修复阈值索引越界问题 (同 benchmark_final.py)
    if best_idx < len(thresholds):
        best_threshold = thresholds[best_idx]
    else:
        best_threshold = 1.0
    
    # 生成预测
    preds = (scores >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    
    return {
        'auc': auc,
        'accuracy': accuracy_score(labels, preds),
        'precision': precision_score(labels, preds),
        'recall': recall_score(labels, preds),
        'f1': f1_scores[best_idx],
        'fpr': fp / (fp + tn + 1e-8),
        'threshold': best_threshold,
        'conf_matrix': [tn, fp, fn, tp]
    }

def print_report(m, title="Report"):
    print(f"\n   📊 [{title}]")
    print(f"   ┌──────────────────────────────────────────────┐")
    print(f"   │ AUROC          : {m['auc']:.4f}              │")
    print(f"   │ F1-Score       : {m['f1']:.4f}               │")
    print(f"   ├──────────────────────────────────────────────┤")
    print(f"   │ Accuracy       : {m['accuracy']:.4f}            │")
    print(f"   │ Precision      : {m['precision']:.4f}           │")
    print(f"   │ Recall         : {m['recall']:.4f}              │")
    print(f"   │ FPR (误报率)    : {m['fpr']:.4f}                 │")
    print(f"   └──────────────────────────────────────────────┘")

# ==========================================
# 3. 评估与主流程
# ==========================================
def evaluate_dataset(model, loader, dataset_name):
    """跑单个数据集，返回分数列表"""
    model.eval()
    scores = []
    labels = []
    center = model.center
    
    print(f"   👉 正在扫描: {dataset_name} ...")
    with torch.no_grad():
        for data, label, _ in tqdm(loader, leave=False):
            x = data['node_features'].to(CONFIG['device'])
            adj = data['adjacency'].to(CONFIG['device'])
            output = model(x, adj)
            
            # 距离计算
            dist = torch.sum((output - center) ** 2, dim=1)
            
            scores.extend(dist.cpu().numpy())
            labels.extend(label.cpu().numpy())
            
    scores = np.array(scores)
    labels = np.array(labels)
    
    # 计算并打印该数据集的单项指标
    if len(set(labels)) >= 2:
        m = calculate_metrics(labels, scores)
        print_report(m, title=dataset_name)
    else:
        print(f"   ⚠️ [{dataset_name}] 样本单一，仅记录数据。")

    return scores, labels

CONFIG, MODE = get_config()

def main():
    print(f"🚀 [Test] 模式: {MODE.upper()} | 设备: {CONFIG['device']}")
    
    # 1. 恢复环境 (ID Map)
    try:
        train_set = CANFeeder(CONFIG['train_data'], split='train', **CONFIG['feeder_args'])
        id_map = train_set.global_id_map
        num_nodes = train_set.num_nodes
        print(f"   ✅ 环境恢复完毕 (Nodes: {num_nodes})")
    except Exception as e:
        print(f"❌ 环境加载失败: {e}")
        return
    
    # 2. 加载模型
    CONFIG['model_args']['num_point'] = num_nodes
    model = Model(**CONFIG['model_args']).to(CONFIG['device'])
    
    if os.path.exists(CONFIG['model_path']):
        print(f"   📂 加载权重: {CONFIG['model_path']}")
        model.load_state_dict(torch.load(CONFIG['model_path'], map_location=CONFIG['device']))
        
        # 切换到部署模式 (这一步也是 benchmark_final.py 的关键步骤)
        model.switch_to_deploy()
        print("   ✅ 模型已切换至 Deploy 模式")
    else:
        print(f"❌ 找不到模型: {CONFIG['model_path']}")
        return

    # 3. 全局数据容器
    global_scores = []
    global_labels = []

    # 4. 循环测试所有数据集
    print("\n[Step 3] 执行分项测试...")
    for csv_path in CONFIG['test_datasets']:
        if not os.path.exists(csv_path):
            print(f"   ⚠️ 跳过文件 (不存在): {csv_path}")
            continue
            
        test_set = CANFeeder(csv_path, split='test', id_map=id_map, **CONFIG['feeder_args'])
        test_loader = DataLoader(test_set, batch_size=CONFIG['batch_size'], shuffle=False)
        
        # 获取结果并存入全局容器
        s, l = evaluate_dataset(model, test_loader, os.path.basename(csv_path))
        global_scores.extend(s)
        global_labels.extend(l)

    # 5. 计算最终全局指标 (Total Metrics)
    print("\n" + "="*60)
    print("🏆 全局综合指标 (Overall Metrics - Same as Benchmark)")
    print("="*60)
    
    if len(global_labels) > 0:
        total_m = calculate_metrics(np.array(global_labels), np.array(global_scores))
        print_report(total_m, title="Overall Average")
        
        print(f"\n[Info] 统计详情:")
        print(f"   - 总样本数 : {len(global_labels)}")
        print(f"   - 攻击样本 : {np.sum(global_labels)}")
        print(f"   - 混淆矩阵 : {total_m['conf_matrix']} (TN, FP, FN, TP)")
    else:
        print("❌ 未收集到有效数据。")

if __name__ == "__main__":
    main()