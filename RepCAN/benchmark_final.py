import os
import time
import torch
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

# 引入你的项目模块
from feeders.feeder_can import CANFeeder
from model.model_can_ids import Model

# ==========================================
# 1. 全局配置
# ==========================================
CONFIG = {
    # 正常数据 (用于训练速度测试 & ID映射恢复)
    'train_path': 'data/Car-Hacking/normal_run_data.txt',
    
    # 所有测试集 (请确保文件名完全正确!)
    'test_datasets': [
        'data/Car-Hacking/DoS_dataset.csv',
        'data/Car-Hacking/Fuzzy_dataset.csv',
        'data/Car-Hacking/gear_dataset.csv',
        'data/Car-Hacking/RPM_dataset.csv'
    ],
    
    # 训练好的模型路径
    'model_path': './work_dir/ablation/ours_fusion/best_model.pth',
    
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'batch_size': 64,  
    'num_workers': 4, # 开启多进程加速数据加载 (如果报错设为0)
    
    # 核心参数 (必须与训练时一致)
    'feeder_args': {'W': 50, 'L': 5, 's_step': 25},
    'model_args': {'in_channels': 6, 'deploy': False}
}

# ==========================================
# 2. 辅助函数
# ==========================================
def calculate_metrics(labels, scores):
    """计算最佳阈值下的所有分类指标"""
    if len(set(labels)) < 2: return {'auc': 0.0}
        
    auc = roc_auc_score(labels, scores)
    precisions, recalls, thresholds = precision_recall_curve(labels, scores)
    
    # 计算 F1
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    
    # 修复阈值索引越界问题
    if best_idx < len(thresholds):
        best_threshold = thresholds[best_idx]
    else:
        best_threshold = 1.0
    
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

def check_files():
    """预检文件是否存在，防止跑一半报错浪费钱"""
    missing = []
    if not os.path.exists(CONFIG['train_path']): missing.append(CONFIG['train_path'])
    if not os.path.exists(CONFIG['model_path']): missing.append(CONFIG['model_path'])
    for p in CONFIG['test_datasets']:
        if not os.path.exists(p): missing.append(p)
    
    if missing:
        print("❌ 错误：以下文件未找到，请检查路径！")
        for m in missing: print(f"   - {m}")
        return False
    return True

# ==========================================
# 3. 主程序
# ==========================================
def main():
    print(f"🚀 开始全能基准测试 (Device: {CONFIG['device']})")
    
    # 0. 安全检查
    if not check_files(): return

    # --- Step 1: 恢复环境 ---
    print("\n[Step 1] 恢复 ID 映射...")
    try:
        # 加载训练集以获取 ID Map
        train_set = CANFeeder(CONFIG['train_path'], split='train', **CONFIG['feeder_args'])
        id_map = train_set.global_id_map
        CONFIG['model_args']['num_point'] = train_set.num_nodes
        print(f"   ✅ ID 映射恢复成功: {len(id_map)} 个 ID")
        
        # 初始化模型 (deploy=False)
        model = Model(**CONFIG['model_args']).to(CONFIG['device'])
        
        # 加载权重
        state_dict = torch.load(CONFIG['model_path'], map_location=CONFIG['device'])
        model.load_state_dict(state_dict)
        print(f"   ✅ 模型权重已加载: {CONFIG['model_path']}")

    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return

    # --- Step 2: 测算 Training Time ---
    print("\n[Step 2] 测算 Training Time (运行 1 个 Epoch)...")
    # 开启多进程加载，测算更真实的 GPU 处理能力
    train_loader = DataLoader(train_set, batch_size=CONFIG['batch_size'], 
                              shuffle=True, drop_last=True, 
                              num_workers=CONFIG['num_workers'], pin_memory=True)
    
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 预热 GPU
    if CONFIG['device'] == 'cuda':
        in_ch = CONFIG['model_args']['in_channels']
        dummy_x = torch.randn(CONFIG['batch_size'], in_ch, 10, train_set.num_nodes).to('cuda')
        dummy_adj = torch.randn(CONFIG['batch_size'], 10, train_set.num_nodes, train_set.num_nodes).to('cuda')
        for _ in range(5): _ = model(dummy_x, dummy_adj)
        torch.cuda.synchronize()

    start_time = time.perf_counter()
    total_samples = 0
    
    for data, _, _ in train_loader:
        x = data['node_features'].to(CONFIG['device'])
        adj = data['adjacency'].to(CONFIG['device'])
        
        optimizer.zero_grad()
        output = model(x, adj)
        loss = torch.mean(torch.sum((output - model.center) ** 2, dim=1))
        loss.backward()
        optimizer.step()
        
        total_samples += x.shape[0]
    
    if CONFIG['device'] == 'cuda': torch.cuda.synchronize()
    train_time_ms = (time.perf_counter() - start_time) * 1000
    
    msgs_per_sample = CONFIG['feeder_args']['W'] * CONFIG['feeder_args']['L']
    train_speed = train_time_ms / (total_samples * msgs_per_sample)
    print(f"   ⚡ Training Time: {train_speed:.6f} ms/message")

    # ========================================================
    # 【核心修复】重新加载最佳权重！(回档)
    # ========================================================
    print("\n[System] 正在回档至最佳模型权重...")
    model.load_state_dict(torch.load(CONFIG['model_path'], map_location=CONFIG['device']))
    print("   ✅ 模型已重置，准备切换模式。")

    # --- Step 3: 切换到部署模式 ---
    print("\n[Step 3] 切换到部署模式 (Structural Re-parameterization)...")
    model.switch_to_deploy()
    model.eval()
    print("   ✅ 模型已融合分支 (1x1, BN, Static Graph 均已内化)")

    # --- Step 4: 测算 Inference Time & 全局指标 ---
    print("\n[Step 4] 测算 Inference Time (Pure Model) & 计算指标...")
    
    all_scores = []
    all_labels = []
    pure_infer_time_ms = 0.0
    total_infer_msgs = 0
    
    for csv_path in CONFIG['test_datasets']:
        print(f"   👉 Processing: {os.path.basename(csv_path)}")
        
        try:
            # 这里的 split=None 是为了兼容 feeder 逻辑
            test_set = CANFeeder(csv_path, split=None, id_map=id_map, **CONFIG['feeder_args'])
            test_loader = DataLoader(test_set, batch_size=CONFIG['batch_size'], 
                                     shuffle=False, num_workers=CONFIG['num_workers'], pin_memory=True)
            
            with torch.no_grad():
                for data, label, _ in tqdm(test_loader, leave=False):
                    x = data['node_features'].to(CONFIG['device'])
                    adj = data['adjacency'].to(CONFIG['device'])
                    
                    # 计时：只计 GPU 前向传播时间
                    if CONFIG['device'] == 'cuda': torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    
                    output = model(x, adj)
                    
                    if CONFIG['device'] == 'cuda': torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    pure_infer_time_ms += (t1 - t0) * 1000
                    
                    # 收集结果
                    dist = torch.sum((output - model.center) ** 2, dim=1)
                    all_scores.extend(dist.cpu().numpy())
                    all_labels.extend(label.cpu().numpy())
                    total_infer_msgs += x.shape[0] * msgs_per_sample
                    
        except Exception as e:
            print(f"      ⚠️ 跳过: {e}")

    infer_speed = pure_infer_time_ms / total_infer_msgs
    
    # 打印最终报告
    metrics = calculate_metrics(np.array(all_labels), np.array(all_scores))
    
    print("\n" + "="*60)
    print("🏆 最终基准测试报告 (Final Benchmark Report)")
    print("="*60)
    print(f"1. 效率指标 (Efficiency):")
    print(f"   - Training Time  : {train_speed:.6f} ms/message")
    print(f"   - Inference Time : {infer_speed:.6f} ms/message (Pure GPU)")
    print("-" * 60)
    print(f"2. 精度指标 (Global Performance - Weighted Average):")
    print(f"   - Accuracy       : {metrics['accuracy']:.4f}")
    print(f"   - Precision      : {metrics['precision']:.4f}")
    print(f"   - Recall         : {metrics['recall']:.4f}")
    print(f"   - F1-Score       : {metrics['f1']:.4f}")
    print(f"   - AUC            : {metrics['auc']:.4f}")
    print(f"   - FPR (误报率)    : {metrics['fpr']:.4f}")
    print("-" * 60)
    print(f"   * 混淆矩阵: TN={metrics['conf_matrix'][0]}, FP={metrics['conf_matrix'][1]}")
    print(f"               FN={metrics['conf_matrix'][2]}, TP={metrics['conf_matrix'][3]}")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()