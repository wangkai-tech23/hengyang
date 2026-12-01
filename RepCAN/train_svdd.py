#训练！！还有使用一个数据集进行测试！
import os
import sys
import torch
import torch.optim as optim
import numpy as np
import random
import csv
import argparse # <--- 新增
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm

# 引入项目模块
from feeders.feeder_can import CANFeeder
from model.model_can_ids import Model

# ==========================================
# 1. 动态配置 (Configuration)
# ==========================================
def get_config():
    parser = argparse.ArgumentParser(description="Ablation Study: Feature Modality& Ghost Node")
    parser.add_argument('--mode', type=str, default='all', choices=['all', 'stat', 'phys'], 
                        help='Feature Mode: all(Fusion), stat(Variant A), phys(Variant B)')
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

    # 根据模式自动设定通道数
    if args.mode == 'stat':
        in_channels = 4 # Entropy, MP, PJ, Load
        work_subdir = 'variant_a_stat'
    elif args.mode == 'phys':
        in_channels = 2 # Diff, Wavelet
        work_subdir = 'variant_b_phys'
    else:
        in_channels = 6 # All
        work_subdir = 'ours_fusion'
        
    # === 【修改工作目录，避免覆盖正常模型】 ===
    if args.no_ghost:
        work_subdir = f"{work_subdir}_wo_ghost"
    if args.no_static: # 新增目录区分
        work_subdir = f"{work_subdir}_wo_static"
    if args.tcn_mode != 'multi':
        work_subdir = f"{work_subdir}_{args.tcn_mode}" # 自动为 single3/single5 创建独立目录

    config = {
        'seed': 42,
        'train_path': 'data/Car-Hacking/normal_run_data.txt',
        'test_path': 'data/Car-Hacking/DoS_dataset.csv',
        'work_dir': f'./work_dir/ablation/{work_subdir}', # 自动区分保存路径
        
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'num_epochs': 20,
        'batch_size': 64,
        'lr': 0.001,
        'weight_decay': 1e-4,
        
        'model_args': {
            'num_point': None, 
            'in_channels': in_channels, # <--- 动态变化
            'deploy': False,
            'no_static': args.no_static, # 透传给 Model
            'tcn_mode': args.tcn_mode # <--- 透传给 Model
        },
        'feeder_args': {
            'W': 50, 'L': 5, 's_step': 25,
            'feature_mode': args.mode, # <--- 传入 Feeder
            'no_ghost': args.no_ghost # <--- 透传给 Feeder
        }
    }
    return config, args.mode

# ==========================================
# 2. 工具函数 (Utils)
# ==========================================
def set_seed(seed):
    """设置全局随机种子，确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[Init] Random Seed set to {seed}")

def ensure_dir(path):
    if not os.path.exists(path):
        try:
            os.makedirs(path)
        except Exception as e:
            print(f"❌ 无法创建目录 {path}: {e}")
            sys.exit(1)

def save_model(model, path):
    """安全的模型保存函数"""
    try:
        torch.save(model.state_dict(), path)
        return True
    except Exception as e:
        print(f"⚠️ 模型保存失败 ({path}): {e}")
        return False

# ==========================================
# 3. 损失函数 (Simplified SVDD)
# ==========================================
def svdd_loss(output, center):
    """
    Simplified SVDD Loss: || f(x) - c ||^2
    """
    distance = torch.sum((output - center) ** 2, dim=1)
    loss = torch.mean(distance)
    return loss

# ==========================================
# 4. 训练流程
# ==========================================
def train(model, loader, optimizer, epoch):
    model.train()
    total_loss = 0
    center = model.center
    
    pbar = tqdm(loader, desc=f'Epoch {epoch}/{CONFIG["num_epochs"]} [Train]')
    for batch_idx, (data, label, _) in enumerate(pbar):
        # SVDD 只能用纯正常数据训练 (Label=0)
        if label.sum() > 0:
            raise ValueError(f"🚨 致命错误：训练集中发现了 {label.sum().item()} 个异常样本！")

        x = data['node_features'].to(CONFIG['device'])
        adj = data['adjacency'].to(CONFIG['device'])
        
        output = model(x, adj)
        # 1. 主损失 (SVDD)
        loss_main = svdd_loss(output, center)
        
        # 2. 【新增】Beta 正则化损失
        # 目的：强迫模型保持对动态图的关注 (Beta >= 0.3)
        loss_reg = 0.0
        if hasattr(model.spatial_gcn, 'beta'):
            beta_val = model.spatial_gcn.beta
            # 如果 beta 绝对值小于 0.3，产生惩罚
            # 使用 relu 确保 beta > 0.3 时损失为 0
            loss_reg = torch.relu(0.3 - torch.abs(beta_val)) * 0.1 # 权重 0.1
            
        loss = loss_main + loss_reg
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f"{loss.item():.6f}"})
        
    return total_loss / len(loader)

# ==========================================
# 5. 评估流程
# ==========================================
def evaluate(model, loader):
    model.eval()
    scores = []
    labels = []
    center = model.center
    
    with torch.no_grad():
        for data, label, _ in tqdm(loader, desc='[Eval]', leave=False):
            x = data['node_features'].to(CONFIG['device'])
            adj = data['adjacency'].to(CONFIG['device'])
            
            output = model(x, adj)
            # 计算欧氏距离平方作为异常分数
            dist = torch.sum((output - center) ** 2, dim=1)
            
            # 转 CPU 存入列表
            scores.extend(dist.cpu().numpy())
            labels.extend(label.cpu().numpy())
            
    try:
        # 如果只有一类数据（比如只测试正常数据），无法计算 AUC
        if len(set(labels)) < 2:
            return 0.0, 0.0
        auc = roc_auc_score(labels, scores)
        ap = average_precision_score(labels, scores)
        return auc, ap
    except Exception as e:
        print(f"⚠️ 评估指标计算出错: {e}")
        return 0.0, 0.0

# ==========================================
# 6. 主程序
# ==========================================
def main():
    # === 【新增这行】 ===
    global CONFIG 
    # ==================
    # 1. 获取配置
    CONFIG, mode = get_config() # <--- 获取动态配置
    
    set_seed(CONFIG['seed'])
    ensure_dir(CONFIG['work_dir'])
    
    print(f"🚀 [Experiment 1] 当前模式: {mode.upper()}")
    print(f"   - Input Channels: {CONFIG['model_args']['in_channels']}")
    print(f"   - Save Directory: {CONFIG['work_dir']}")
    
    # 初始化 CSV 日志
    log_file = os.path.join(CONFIG['work_dir'], 'training_log.csv')
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Train_Loss', 'Test_AUC', 'Test_AP'])
    
    print(f"🚀 运行设备: {CONFIG['device']}")
    
    # 2. 加载数据
    print("\n[Step 1] 加载数据集...")
    try:
        # 加载训练集
        train_set = CANFeeder(data_path=CONFIG['train_path'], split='train', **CONFIG['feeder_args'])
        train_loader = DataLoader(train_set, batch_size=CONFIG['batch_size'], shuffle=True, drop_last=True)
        
        # 加载 Center 初始化专用 Loader (不打乱)
        center_loader = DataLoader(train_set, batch_size=CONFIG['batch_size'], shuffle=False, drop_last=False)
        
        # 打印关键信息确认
        print(f"   ✅ 训练集加载完成: {len(train_set)} 样本")
        print(f"   ✅ ID Map Size: {len(train_set.global_id_map)} (Real IDs)")
        print(f"   ✅ Total Nodes: {train_set.num_nodes} (Including Ghost)")
        
    except Exception as e:
        print(f"❌ 训练集加载失败: {e}")
        return

    try:
        # 加载测试集 (必须传入训练集的 id_map)
        test_set = CANFeeder(data_path=CONFIG['test_path'], split='test', 
                             id_map=train_set.global_id_map, **CONFIG['feeder_args'])
        test_loader = DataLoader(test_set, batch_size=CONFIG['batch_size'], shuffle=False)
        print(f"   ✅ 测试集加载完成: {len(test_set)} 样本 ({os.path.basename(CONFIG['test_path'])})")
    except Exception as e:
        print(f"⚠️ 测试集加载失败: {e} (仅运行训练模式)")
        test_loader = None

    # 3. 初始化模型
    print("\n[Step 2] 初始化模型...")
    # 【关键】将 Feeder 计算出的节点数赋值给模型配置
    CONFIG['model_args']['num_point'] = train_set.num_nodes
    
    model = Model(**CONFIG['model_args']).to(CONFIG['device'])
    print(f"   ✅ 模型初始化成功 (Input: {CONFIG['model_args']['in_channels']}ch, Nodes: {train_set.num_nodes})")
    
    optimizer = optim.Adam(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])

    # 4. 初始化中心
    print("\n[Step 3] 初始化 SVDD 中心...")
    model.init_center(center_loader, device=CONFIG['device'])

    # 5. 开始循环
    print(f"\n[Step 4] 开始训练 ({CONFIG['num_epochs']} Epochs)...")
    best_auc = 0.0
    
    for epoch in range(1, CONFIG['num_epochs'] + 1):
        # Train
        avg_loss = train(model, train_loader, optimizer, epoch)
        
        # Eval
        auc, ap = 0.0, 0.0
        if test_loader:
            auc, ap = evaluate(model, test_loader)
            if auc > best_auc:
                best_auc = auc
                # 保存最佳模型
                save_model(model, os.path.join(CONFIG['work_dir'], 'best_model.pth'))
                print(f"   ★ Best Model Saved (AUC: {best_auc:.4f})")
        
        print(f"   Epoch {epoch} | Loss: {avg_loss:.6f} | AUC: {auc:.4f}")
        
        # 写入日志
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, avg_loss, auc, ap])

    # 6. 结束工作
    save_model(model, os.path.join(CONFIG['work_dir'], 'final_model.pth'))
    
    # 验证重参数化 (可选，用于确认部署功能是否正常)
    print("\n[Step 5] 导出部署模型 (验证架构)...")
    model.switch_to_deploy()
    if save_model(model, os.path.join(CONFIG['work_dir'], 'deploy_model.pth')):
        print("✅ 部署模型已生成 (deploy_model.pth)")

if __name__ == "__main__":
    main()