import os
import time
import torch
import numpy as np
import psutil
import gc
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from feeders.feeder_can import CANFeeder
from model.model_can_ids import Model

CONFIG = {
    'train_path': 'data/Car-Hacking/normal_run_data.txt',
    'test_datasets': [
        'data/Car-Hacking/DoS_dataset.csv',
        'data/Car-Hacking/Fuzzy_dataset.csv',
        'data/Car-Hacking/gear_dataset.csv',
        'data/Car-Hacking/RPM_dataset.csv'
    ],
    'model_path': './work_dir/ablation/ours_fusion/best_model.pth',
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'batch_size': 64,  
    'num_workers': 4, 
    'feeder_args': {'W': 50, 'L': 5, 's_step': 25},
    'model_args': {'in_channels': 6, 'deploy': False}
}

def calculate_metrics(labels, scores):
    if len(set(labels)) < 2: return {'auc': 0.0}
    auc = roc_auc_score(labels, scores)
    precisions, recalls, thresholds = precision_recall_curve(labels, scores)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 1.0
    preds = (scores >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    return {
        'auc': auc, 'accuracy': accuracy_score(labels, preds),
        'precision': precision_score(labels, preds), 'recall': recall_score(labels, preds),
        'f1': f1_scores[best_idx], 'fpr': fp / (fp + tn + 1e-8)
    }

def get_model_static_memory_mb(model):
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / 1024 / 1024

def main():
    print(f"🚀 开始全能基准测试 (Device: {CONFIG['device']})")
    process = psutil.Process(os.getpid())
    
    # --- Step 1: 加载训练集并恢复 ID 映射 ---
    try:
        train_set = CANFeeder(CONFIG['train_path'], split='train', **CONFIG['feeder_args'])
        id_map = train_set.global_id_map
        CONFIG['model_args']['num_point'] = train_set.num_nodes
        
        model = Model(**CONFIG['model_args']).to(CONFIG['device'])
        model.load_state_dict(torch.load(CONFIG['model_path'], map_location=CONFIG['device']))
        
        # ⚠️ 极其关键：提取完必要信息后，立刻杀掉占内存的 train_set！
        del train_set
        gc.collect()
        
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        return

    # --- Step 2: 切换部署模式与 GPU 预热 ---
    print("\n[Step 2] 切换到部署模式并执行 GPU 预热...")
    model.switch_to_deploy()
    model.eval()
    if CONFIG['device'] == 'cuda':
        print("   -> 正在唤醒 CUDA Context...")
        dummy_x = torch.randn(CONFIG['batch_size'], CONFIG['model_args']['in_channels'], CONFIG['feeder_args']['L'], CONFIG['model_args']['num_point']).cuda()
        dummy_adj = torch.randn(CONFIG['batch_size'], CONFIG['feeder_args']['L'], CONFIG['model_args']['num_point'], CONFIG['model_args']['num_point']).cuda()
        with torch.no_grad():
            for _ in range(5): _ = model(dummy_x, dummy_adj)
        torch.cuda.synchronize()
        print("   ✅ GPU 预热完毕！")

    # =========================================================================
    # 🎯 核心测量点：此时模型已就绪，预热已完成，且没有任何测试集CSV污染内存
    # =========================================================================
    gc.collect()
    true_deploy_ram_mb = process.memory_info().rss / 1024 / 1024
    model_static_mb = get_model_static_memory_mb(model)
    print(f"   ✅ [系统已锁定真实部署内存] True Deployment RAM : {true_deploy_ram_mb:.2f} MB")
    
    msgs_per_sample = CONFIG['feeder_args']['W'] * CONFIG['feeder_args']['L']
    
    # --- Step 3: 测算 Inference Time & 全局指标 ---
    print("\n[Step 3] 执行测试循环并测算端到端时间...")
    all_scores, all_labels = [], []
    total_load_time_sec = 0.0
    total_test_time_sec = 0.0
    total_messages = 0
    
    if CONFIG['device'] == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        
    for csv_path in CONFIG['test_datasets']:
        if not os.path.exists(csv_path): continue
        print(f"   👉 Processing: {os.path.basename(csv_path)}")
        
        test_set = CANFeeder(csv_path, split=None, id_map=id_map, **CONFIG['feeder_args'])
        test_loader = DataLoader(test_set, batch_size=CONFIG['batch_size'], 
                                 shuffle=False, num_workers=CONFIG['num_workers'], pin_memory=True)
        
        t_load_start = time.perf_counter()
        with torch.no_grad():
            for data, label, _ in tqdm(test_loader, leave=False):
                t_load_end = time.perf_counter()
                total_load_time_sec += (t_load_end - t_load_start)
                
                # === 严格测算推理开销 ===
                if CONFIG['device'] == 'cuda': torch.cuda.synchronize()
                t_test_start = time.perf_counter()
                
                x = data['node_features'].to(CONFIG['device'])
                adj = data['adjacency'].to(CONFIG['device'])
                output = model(x, adj)
                
                if CONFIG['device'] == 'cuda': torch.cuda.synchronize()
                t_test_end = time.perf_counter()
                total_test_time_sec += (t_test_end - t_test_start)
                
                dist = torch.sum((output - model.center) ** 2, dim=1)
                all_scores.extend(dist.cpu().numpy())
                all_labels.extend(label.cpu().numpy())
                total_messages += x.shape[0] * msgs_per_sample
                
                t_load_start = time.perf_counter()
        
        # 释放内存防止爆内存
        del test_set
        del test_loader
        gc.collect()

    # ================= 计算最终指标 =================
    total_time_sec = total_load_time_sec + total_test_time_sec
    load_ms_per_msg = (total_load_time_sec / total_messages) * 1000
    test_ms_per_msg = (total_test_time_sec / total_messages) * 1000
    total_ms_per_msg = (total_time_sec / total_messages) * 1000
    throughput = 1000 / total_ms_per_msg if total_ms_per_msg > 0 else 0
    
    metrics = calculate_metrics(np.array(all_labels), np.array(all_scores))
    
    # ================= 完美对齐要求的输出格式 =================
    print("\n" + "="*60)
    print("🏆 最终基准测试报告 (Performance & Efficiency Benchmark)")
    print("="*60)
    
    print("1. 内存消耗分析 (Memory Consumption):")
    print(f"   ✅ [系统已锁定真实部署内存] True Deployment RAM : {true_deploy_ram_mb:.2f} MB")
    print(f"   [补充] Model Parameters Size : {model_static_mb:.4f} MB")
    if CONFIG['device'] == 'cuda':
        print(f"   [补充] Peak VRAM (GPU 显存)  : {torch.cuda.max_memory_allocated() / 1024 / 1024:.4f} MB")
    
    print("-" * 60)
    print("2. 运行时间性能 (Running Time per Message):")
    print(f"   - 总测试报文数   : {total_messages:,} 条")
    print(f"   - Loading Time   : {load_ms_per_msg:.6f} ms (数据加载与构图)")
    print(f"   - Inference Time : {test_ms_per_msg:.6f} ms (Host-to-Device拷贝 + 前向传播)")
    print(f"   - Total Time     : {total_ms_per_msg:.6f} ms")
    print(f"   -> 系统吞吐量    : {throughput:,.0f} msgs/sec")
    
    print("-" * 60)
    print("3. 精度指标 (Global Performance):")
    print(f"   - Accuracy       : {metrics['accuracy']:.4f}")
    print(f"   - Precision      : {metrics['precision']:.4f}")
    print(f"   - Recall         : {metrics['recall']:.4f}")
    print(f"   - F1-Score       : {metrics['f1']:.4f}")
    print(f"   - AUC            : {metrics['auc']:.4f}")
    print(f"   - FPR (误报率)    : {metrics['fpr']:.4f}")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()