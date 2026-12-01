import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import (
    roc_auc_score, average_precision_score, 
    precision_recall_curve, confusion_matrix, 
    accuracy_score, f1_score, precision_score, recall_score
)
from tqdm import tqdm
# 引入项目模块
from feeders.feeder_can import CANFeeder
from model.model_can_ids import Model

# ==========================================
# 配置区域 (Configuration)
# ==========================================
CONFIG = {
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'batch_size': 64,
    
    # 指向最佳模型
    'model_path': './work_dir/svdd_experiment/best_model.pth',
    
    # 必须加载训练集以恢复 Ghost Node 映射
    'train_data': 'data/Car-Hacking/normal_run_data.txt',
    
    # 【重点】只测试 Fuzzy 和 Gear
    'test_datasets': [
        'data/Car-Hacking/Fuzzy_dataset.csv',
        'data/Car-Hacking/gear_dataset.csv'
    ],
    
    'feeder_args': {'W': 50, 'L': 5, 's_step': 25},
    'model_args': {
        'in_channels': 6,   # 6通道
        'deploy': False
    }
}

# ==========================================
# 指标计算逻辑
# ==========================================
def calculate_all_metrics(labels, scores):
    try:
        auc = roc_auc_score(labels, scores)
        ap = average_precision_score(labels, scores)
    except:
        auc, ap = 0.0, 0.0

    precisions, recalls, thresholds = precision_recall_curve(labels, scores)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
        f1_scores = np.nan_to_num(f1_scores)
    
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else thresholds[-1]
    best_f1 = f1_scores[best_idx]

    preds = (scores >= best_threshold).astype(int)

    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)
    
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    fpr = fp / (fp + tn + 1e-8)

    return {
        'auc': auc, 'ap': ap, 'f1': best_f1,
        'accuracy': acc, 'precision': prec, 'recall': rec,
        'fpr': fpr, 'conf_mat': (tn, fp, fn, tp)
    }

def evaluate(model, loader, dataset_name):
    model.eval()
    scores = []
    labels = []
    center = model.center
    
    print(f"   👉 正在评估: {dataset_name} ...")
    with torch.no_grad():
        for data, label, _ in tqdm(loader, leave=False):
            x = data['node_features'].to(CONFIG['device'])
            adj = data['adjacency'].to(CONFIG['device'])
            
            output = model(x, adj)
            dist = torch.sum((output - center) ** 2, dim=1)
            
            scores.extend(dist.cpu().numpy())
            labels.extend(label.cpu().numpy())
            
    scores = np.array(scores)
    labels = np.array(labels)
    
    if len(set(labels)) < 2:
        print(f"   ⚠️ [{dataset_name}] 只有一种标签，跳过。")
        return

    m = calculate_all_metrics(labels, scores)
    
    print(f"\n   📊 [{dataset_name}] 专项测试报告:")
    print(f"   ┌──────────────────────────────────────────────┐")
    print(f"   │ AUROC          : {m['auc']:.4f} (⭐⭐⭐)      │")
    print(f"   │ F1-Score       : {m['f1']:.4f} (Best)           │")
    print(f"   ├──────────────────────────────────────────────┤")
    print(f"   │ Accuracy       : {m['accuracy']:.4f}            │")
    print(f"   │ Precision      : {m['precision']:.4f}           │")
    print(f"   │ Recall         : {m['recall']:.4f}              │")
    print(f"   │ FPR (误报率)    : {m['fpr']:.4f}                 │")
    print(f"   └──────────────────────────────────────────────┘")

def main():
    print(f"🚀 开始 Fuzzy & Gear 专项验证 (Device: {CONFIG['device']})")
    
    # 1. 恢复 ID 映射
    print("\n[Step 1] 恢复环境与 ID 映射...")
    try:
        train_set = CANFeeder(CONFIG['train_data'], split='train', **CONFIG['feeder_args'])
        id_map = train_set.global_id_map
        num_nodes = train_set.num_nodes
        print(f"   ✅ ID Map 恢复完成 (Ghost Index: {train_set.ghost_idx}, Total Nodes: {num_nodes})")
    except Exception as e:
        print(f"❌ 训练集加载失败: {e}")
        return
    
    # 2. 加载模型
    print("\n[Step 2] 加载最佳模型...")
    CONFIG['model_args']['num_point'] = num_nodes
    model = Model(**CONFIG['model_args']).to(CONFIG['device'])
    
    if os.path.exists(CONFIG['model_path']):
        try:
            model.load_state_dict(torch.load(CONFIG['model_path'], map_location=CONFIG['device']))
        except:
            model.load_state_dict(torch.load(CONFIG['model_path'], map_location=CONFIG['device'], weights_only=False))
            
        print(f"   ✅ 权重加载成功: {CONFIG['model_path']}")
        model.switch_to_deploy()
    else:
        print(f"❌ 未找到模型文件: {CONFIG['model_path']}")
        return

    # 3. 循环测试
    print("\n[Step 3] 执行测试循环...")
    for csv_path in CONFIG['test_datasets']:
        if not os.path.exists(csv_path):
            print(f"❌ 文件不存在: {csv_path}")
            continue
            
        try:
            test_set = CANFeeder(csv_path, split='test', id_map=id_map, **CONFIG['feeder_args'])
            test_loader = DataLoader(test_set, batch_size=CONFIG['batch_size'], shuffle=False)
            evaluate(model, test_loader, os.path.basename(csv_path))
        except Exception as e:
            print(f"❌ 测试出错: {e}")
            import traceback
            traceback.print_exc()
        print("-" * 50)

if __name__ == "__main__":
    main()