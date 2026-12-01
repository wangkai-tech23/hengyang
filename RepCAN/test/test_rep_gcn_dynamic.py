import sys
import os

# 1. 路径配置
sys.path.append('.') 
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import torch
import torch.nn as nn
# 引用你刚才保存的新版代码
from model.REP_block.REP_GCN import REP_GCN0 

def test_rep_gcn_dynamic():
    print("🚀 开始测试动态图 RepGCN (双流融合版)...")
    
    # 自动选择设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"运行设备: {device}")

    # -------------------------------------------
    # 1. 初始化环境
    # -------------------------------------------
    B, C, T, V = 2, 4, 5, 27
    print(f"输入维度: B={B}, C={C}, T={T}, V={V}")

    # 初始化模型 (训练模式 deploy=False)
    # heads=3 表示有3个静态图分支
    layer = REP_GCN0(heads=3, num_point=V, deploy=False).to(device)
    print(f"模型初始化完成。包含静态参数 PA: {hasattr(layer, 'PA')}")

    # 构造数据
    x = torch.randn(B, C, T, V, device=device, requires_grad=True)
    # 构造动态图 (Batch, Time, Node, Node)
    adj_dynamic = torch.randn(B, T, V, V, device=device)

    # -------------------------------------------
    # 2. 测试双流融合 (Fusion Test)
    # -------------------------------------------
    print("\n[测试 1] 传入动态图，验证是否融合静态图...")
    
    # 前向传播
    y = layer(x, adj_dynamic=adj_dynamic)
    
    print(f"  输出形状: {y.shape}")
    assert y.shape == (B, C, T, V), f"输出维度错误: {y.shape}"

    # 反向传播
    loss = y.sum()
    loss.backward()

    # --- 核心验证点 ---
    # 检查输入 x 的梯度
    if x.grad is not None:
        print("  ✅ 输入特征 x 收到梯度")
    else:
        print("  ❌ 输入特征 x 梯度丢失！")

    # 检查静态参数 PA 的梯度
    # 如果实现了融合 (A_final = A_static + A_dynamic)，那么 PA 必须有梯度
    if hasattr(layer, 'PA') and layer.PA.grad is not None:
        grad_norm = layer.PA.grad.norm().item()
        if grad_norm > 0:
            print(f"  ✅ 静态参数 PA 收到梯度 (Norm={grad_norm:.6f})")
            print("     👉 结论：双流融合逻辑生效！模型同时利用了动态图和静态图。")
        else:
            print("  ⚠️ 警告：PA 梯度为 0，请检查计算图。")
    else:
        print("  ❌ 错误：静态参数 PA 未收到梯度！说明模型只用了动态图，抛弃了静态图。")

    # -------------------------------------------
    # 3. 测试纯静态模式 (Static Only)
    # -------------------------------------------
    print("\n[测试 2] 不传动态图 (None)，退回纯静态模式...")
    layer.zero_grad()
    x.grad.zero_()
    
    y_static = layer(x, adj_dynamic=None)
    loss_static = y_static.sum()
    loss_static.backward()
    
    if layer.PA.grad is not None:
        print("  ✅ 纯静态模式运行正常")
    else:
        print("  ❌ 纯静态模式梯度丢失")

    # -------------------------------------------
    # 4. 测试重参数化 (Reparameterization)
    # -------------------------------------------
    print("\n[测试 3] 切换到部署模式 (switch_to_deploy)...")
    layer.switch_to_deploy()
    
    # 验证 PA 是否消失，A 是否出现
    has_PA = hasattr(layer, 'PA')
    has_A = hasattr(layer, 'A')
    print(f"  是否存在多头参数 PA: {has_PA} (预期: False)")
    print(f"  是否存在融合参数 A : {has_A} (预期: True)")
    
    if not has_PA and has_A:
        print("  ✅ 结构重参数化成功！分支已合并。")
    else:
        print("  ❌ 重参数化失败。")

    # 部署后再次推理验证
    y_deploy = layer(x, adj_dynamic=adj_dynamic)
    print("  ✅ 部署模式推理成功")

if __name__ == "__main__":
    test_rep_gcn_dynamic()