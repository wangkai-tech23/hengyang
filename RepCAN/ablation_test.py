import torch
import numpy as np
import os
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from feeders.feeder_can import CANFeeder
from model.model_can_ids import Model

# 配置
CONFIG = {
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'model_path': './work_dir/svdd_experiment/best_model.pth',
    'train_path': 'data/Car-Hacking/normal_run_data.txt',
    # 目标一定是 Fuzzy，因为我们要修它
    'fuzzy_path': 'data/Car-Hacking/Fuzzy_dataset.csv',
    'feeder_args': {'W': 50, 'L': 5, 's_step': 25},
    'model_args': {'in_channels': 6, 'deploy': False}
}

def get_auc(model, loader, mask_channels=[]):
    """
    mask_channels: list, 要屏蔽的特征通道索引列表。
    """
    model.eval()
    scores, labels = [], []
    center = model.center
    
    with torch.no_grad():
        for data, label, _ in loader:
            x = data['node_features'].to(CONFIG['device']) # (B, 6, T, V)
            adj = data['adjacency'].to(CONFIG['device'])
            
            # --- 特征屏蔽逻辑 ---
            if mask_channels:
                for ch in mask_channels:
                    x[:, ch, :, :] = 0.0
            # -------------------
            
            output = model(x, adj)
            dist = torch.sum((output - center) ** 2, dim=1)
            scores.extend(dist.cpu().numpy())
            labels.extend(label.cpu().numpy())
            
    # 防止只有一类标签报错
    if len(set(labels)) < 2: return 0.0
    return roc_auc_score(labels, scores)

def main():
    print("🚀 开始特征消融实验 (Target: Fuzzy Dataset)...")
    
    # 1. 准备数据
    if not os.path.exists(CONFIG['fuzzy_path']):
        print(f"❌ 找不到文件: {CONFIG['fuzzy_path']}")
        return

    # 先加载训练集恢复 ID Map
    print("   [1/2] 恢复 ID 映射...")
    train_set = CANFeeder(CONFIG['train_path'], split='train', **CONFIG['feeder_args'])
    CONFIG['model_args']['num_point'] = train_set.num_nodes
    
    print("   [2/2] 加载 Fuzzy 测试集...")
    test_set = CANFeeder(CONFIG['fuzzy_path'], split='test', id_map=train_set.global_id_map, **CONFIG['feeder_args'])
    loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0) # worker设为0更稳定
    
    # 2. 加载模型
    model = Model(**CONFIG['model_args']).to(CONFIG['device'])
    if os.path.exists(CONFIG['model_path']):
        model.load_state_dict(torch.load(CONFIG['model_path'], map_location=CONFIG['device']))
    else:
        print("❌ 模型权重不存在")
        return
    
    # 3. 基准测试 (Baseline)
    base_auc = get_auc(model, loader, mask_channels=[])
    print(f"\n📊 [Baseline] 原始模型 (6特征): AUC = {base_auc:.4f}")
    print("-" * 60)
    
    # 4. 单特征消融
    features = ['Entropy', 'Period', 'Jitter', 'Load', 'Diff (New)', 'Wavelet (New)']
    single_results = []
    
    print("🔍 [Phase 1] 单特征屏蔽测试:")
    for i, fname in enumerate(features):
        auc = get_auc(model, loader, mask_channels=[i])
        diff = auc - base_auc
        
        # 判定
        if diff > 0.005:
            status = "🔺 提升 (该特征是噪声!)"
        elif diff < -0.005:
            status = "🔻 下降 (该特征有用)"
        else:
            status = "🔸 持平 (该特征无感)"
            
        print(f"   Ch{i} [{fname:12s}]: AUC = {auc:.4f} ({diff:+.4f}) {status}")
        single_results.append((fname, diff))

    print("-" * 60)
    
    # 5. 组合消融
    print("🔍 [Phase 2] 组合屏蔽测试:")
    combos = [
        ([4, 5], "屏蔽 Diff+Wavelet (只看旧特征)"),
        ([0, 1, 2, 3], "屏蔽 旧特征 (只看 Diff+Wavelet)"),
        ([3, 4, 5], "屏蔽 Load+Diff+Wavelet (只看统计)")
    ]
    
    for chans, desc in combos:
        auc = get_auc(model, loader, mask_channels=chans)
        diff = auc - base_auc
        print(f"   {desc:30s}: AUC = {auc:.4f} ({diff:+.4f})")

    # 6. 自动建议
    print("\n" + "="*60)
    print("💡 自动诊断结论:")
    
    # 找最大的提升
    max_gain = max(single_results, key=lambda x: x[1])
    if max_gain[1] > 0.01:
        print(f"⚠️  发现真凶: [{max_gain[0]}]！")
        print(f"   -> 屏蔽它之后 AUC 提升了 {max_gain[1]:.4f}。")
        print(f"   -> 建议: 在 feeder 中对该特征进行 Log/RobustScaler 归一化，或在模型中降低其权重。")
    else:
        print("✅  所有特征似乎都是正向或中性的（屏蔽后没有大幅提升）。")
        print("   -> 问题可能不在特征本身，而在于 Ghost Node 的训练机制或 Alpha/Beta 权重。")
        print("   -> 请继续运行 diagnose_ghost_node.py 检查数据分布。")
    print("="*60)

if __name__ == "__main__":
    main()