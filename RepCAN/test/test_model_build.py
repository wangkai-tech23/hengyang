import sys
import os
import torch
import numpy as np
sys.path.append('.')
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from model.model_can_ids import Model

def test_full_model_pipeline():
    print("="*60)
    print("🚀 开始测试完整 IDS 模型流水线 (Stage 2+)")
    print("="*60)
    
    # 0. 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"运行设备: {device}")

    # 1. 模拟 Stage 1 的 Batch 数据
    B, C, T, V = 4, 4, 10, 27
    x = torch.randn(B, C, T, V).to(device)
    adj = torch.rand(B, T, V, V).to(device) # 动态图
    print(f"输入形状: x={x.shape}, adj={adj.shape}")
    
    # 2. 初始化模型
    model = Model(num_point=V, in_channels=C, deploy=False).to(device)
    print("模型初始化成功。")
    
    # -----------------------------------------------------
    # 测试 1: 前向传播与梯度回传 (Training Check)
    # -----------------------------------------------------
    print("\n[测试 1] 训练模式前向与反向传播...")
    model.train()
    out = model(x, adj)
    print(f"  输出形状: {out.shape}") # 预期 (B, 64)
    
    # 模拟 SVDD Loss: 距离中心的平方和
    center = model.center
    dist = torch.sum((out - center) ** 2, dim=1)
    loss = torch.mean(dist)
    
    # 反向传播
    loss.backward()
    
    # 检查梯度是否存在
    has_grad = True
    # 检查输入层梯度 (spatial_embed)
    if model.spatial_embed[0].weight.grad is None: has_grad = False
    # 检查投影层梯度 (projection)
    if model.projection.weight.grad is None: has_grad = False
    
    if has_grad:
        print("  ✅ 梯度检查通过！模型是可训练的。")
    else:
        print("  ❌ 梯度丢失！请检查网络连接。")
        return

    # -----------------------------------------------------
    # 测试 2: SVDD Center 初始化 (Init Check)
    # -----------------------------------------------------
    print("\n[测试 2] SVDD Center 初始化...")
    # 伪造一个简单的 DataLoader (list of batches)
    dummy_loader = [
        ({'node_features': torch.randn(B, C, T, V), 'adjacency': torch.rand(B, T, V, V)}, None, None),
        ({'node_features': torch.randn(B, C, T, V), 'adjacency': torch.rand(B, T, V, V)}, None, None)
    ]
    
    # 记录初始化前的 center (全0)
    old_center = model.center.clone()
    
    # 执行初始化
    model.init_center(dummy_loader, device=device)
    
    # 验证 center 变了
    if not torch.equal(model.center, old_center):
        print(f"  ✅ SVDD Center 更新成功: {model.center[:3].cpu().numpy()}...")
    else:
        print("  ❌ SVDD Center 未更新！")

    # -----------------------------------------------------
    # 测试 3: 重参数化与推理一致性 (Deploy Check)
    # -----------------------------------------------------
    print("\n[测试 3] 重参数化 (Deploy) 测试...")
    model.eval()
    
    # 记录 Deploy 前的输出
    with torch.no_grad():
        out_train_mode = model(x, adj)
    
    # 切换到部署模式
    model.switch_to_deploy()
    
    # 记录 Deploy 后的输出
    with torch.no_grad():
        out_deploy_mode = model(x, adj)
        
    # 计算误差
    diff = (out_train_mode - out_deploy_mode).abs().max()
    print(f"  融合前后最大误差: {diff.item():.6f}")
    
    if diff < 1e-4:
        print("  ✅ 部署模式一致性验证通过！")
    else:
        print("  ⚠️ 警告：融合误差较大，请检查 RepGCN/TCN 实现。")

    print("\n✅ 所有测试完成。Model Ready to Train!")

if __name__ == "__main__":
    test_full_model_pipeline()