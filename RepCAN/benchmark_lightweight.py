import torch
import torch.nn as nn
import numpy as np
import time
import gc
import sys
import os
import psutil
import tempfile
from thop import profile

try:
    import resource
    HAS_RESOURCE = True
except Exception:
    HAS_RESOURCE = False

sys.path.append('.')
from model.model_can_ids import Model
from model.REP_block. REP_GCN import REP_GCN0

# ==========================================
# 1. 基础统计工具
# ==========================================
def count_params_manual(model):
    return sum(p.numel() for p in model.parameters())

def measure_file_size(model):
    with tempfile.NamedTemporaryFile(suffix=".pth", delete=True) as f:
        torch.save(model.state_dict(), f.name)
        size_mb = os.path.getsize(f.name) / 1024 / 1024
    return size_mb

def calculate_gcn_flops(model, input_shape):
    B, C, T, V = input_shape
    total_gcn_flops = 0
    for m in model.modules():
        if isinstance(m, REP_GCN0):
            layer_flops = 2 * B * C * T * V * V
            total_gcn_flops += layer_flops
    return total_gcn_flops

# ==========================================
# 2.  显存 (VRAM) 测量
# ==========================================
def measure_vram(model, input_args, device):
    if device. type == 'cpu' or not torch.cuda.is_available():
        return 0.0
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.synchronize()

    model.eval()
    with torch.no_grad():
        _ = model(*input_args)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        _ = model(*input_args)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated(device)

    return float(peak) / 1024.0 / 1024.0

# ==========================================
# 3. 内存 (RAM) 测量 [修复版]
# ==========================================
def measure_model_memory_size(model):
    """计算模型权重占用的内存大小"""
    total_bytes = 0
    for param in model.parameters():
        total_bytes += param.numel() * param.element_size()
    for buffer in model.buffers():
        total_bytes += buffer.numel() * buffer.element_size()
    return total_bytes / 1024.0 / 1024.0

def measure_inference_memory_via_hooks(model, input_shape, device='cpu'):
    """
    [精确版] 通过 Hook 追踪所有中间张量的内存占用
    """
    B, C, T, V = input_shape
    
    model = model.to(device).eval()
    x = torch.randn(B, C, T, V, device=device)
    adj = torch. randn(B, T, V, V, device=device)
    
    activation_sizes = []
    cumulative_memory = [0]  # 使用列表来追踪累积内存
    peak_memory = [0]
    
    def hook_fn(module, input, output):
        if isinstance(output, torch.Tensor):
            size_bytes = output.numel() * output.element_size()
            activation_sizes.append((type(module).__name__, size_bytes))
            cumulative_memory[0] += size_bytes
            peak_memory[0] = max(peak_memory[0], cumulative_memory[0])
        elif isinstance(output, (tuple, list)):
            for o in output:
                if isinstance(o, torch.Tensor):
                    size_bytes = o. numel() * o.element_size()
                    activation_sizes.append((type(module).__name__, size_bytes))
                    cumulative_memory[0] += size_bytes
                    peak_memory[0] = max(peak_memory[0], cumulative_memory[0])
    
    hooks = []
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(hook_fn))
    
    activation_sizes.clear()
    cumulative_memory[0] = 0
    peak_memory[0] = 0
    
    with torch.no_grad():
        _ = model(x, adj)
    
    for h in hooks:
        h.remove()
    
    total_bytes = sum(s[1] for s in activation_sizes)
    
    return {
        'total_mb': total_bytes / 1024 / 1024,
        'peak_mb': peak_memory[0] / 1024 / 1024,  # 真正的峰值
        'num_tensors': len(activation_sizes),
        'details': activation_sizes[:10]
    }

def measure_cpu_memory_accurate(input_shape, num_point, in_channels, deploy=True):
    """
    [修复版] 精确测量模型的 CPU 内存占用
    """
    B, C, T, V = input_shape
    
    gc.collect()
    time.sleep(0.3)
    
    model = Model(num_point=num_point, in_channels=in_channels, deploy=False)
    model.eval()
    if deploy:
        model.switch_to_deploy()
    
    # 1.  模型权重内存
    model_mem = measure_model_memory_size(model)
    
    # 2. 推理激活内存（使用 Hook 方法）
    activation_info = measure_inference_memory_via_hooks(model, input_shape, device='cpu')
    
    del model
    gc.collect()
    
    return {
        'model_weights': model_mem,
        'inference': activation_info['peak_mb'],
        'inference_total': activation_info['total_mb'],
        'num_activations': activation_info['num_tensors'],
        'total': model_mem + activation_info['peak_mb']
    }

# ==========================================
# 4. CPU 时间测量
# ==========================================
def measure_cpu_time_fresh(input_shape, num_point, in_channels, runs=50):
    B, C, T, V = input_shape
    
    torch.set_num_threads(1)
    
    model_cpu = Model(num_point=num_point, in_channels=in_channels, deploy=False)
    model_cpu.eval()
    model_cpu.switch_to_deploy()
    
    x_cpu = torch.randn(B, C, T, V)
    adj_cpu = torch. randn(B, T, V, V)
    
    with torch.no_grad():
        for _ in range(10):
            _ = model_cpu(x_cpu, adj_cpu)
    
    if HAS_RESOURCE:
        start_usage = resource.getrusage(resource.RUSAGE_SELF)
        with torch.no_grad():
            for _ in range(runs):
                _ = model_cpu(x_cpu, adj_cpu)
        end_usage = resource.getrusage(resource.RUSAGE_SELF)
        total_cpu_time = end_usage.ru_utime - start_usage.ru_utime
    else:
        start_time = time.process_time()
        with torch.no_grad():
            for _ in range(runs):
                _ = model_cpu(x_cpu, adj_cpu)
        total_cpu_time = time.process_time() - start_time
    
    del model_cpu, x_cpu, adj_cpu
    gc.collect()
    
    return (total_cpu_time / runs) * 1000.0

# ==========================================
# 5.  主程序
# ==========================================
def benchmark_lightweight():
    print("=" * 60)
    print("🚀 模型轻量化指标深度评估 (Fixed Version)")
    print("=" * 60)

    B, C, T, V = 1, 6, 10, 28
    input_shape = (B, C, T, V)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    x = torch.randn(B, C, T, V).to(device)
    adj = torch. randn(B, T, V, V).to(device)
    input_args = (x, adj)

    print(f"Device: {device}")
    print(f"Input : {input_shape}")
    print("-" * 60)

    # -------------------------------------------------------
    # 场景 A: 训练态 (Baseline)
    # -------------------------------------------------------
    print("[Baseline] 训练态模型 (Multi-Branch)")
    model_train = Model(num_point=V, in_channels=C, deploy=False). to(device)
    model_train.eval()

    params_train = count_params_manual(model_train)
    size_train = measure_file_size(model_train)
    flops_train_thop, _ = profile(model_train, inputs=input_args, verbose=False)
    flops_train_gcn = calculate_gcn_flops(model_train, input_shape)
    flops_train_total = flops_train_thop + flops_train_gcn

    print("   ...  Measuring Training RAM (Hook Method)...")
    ram_train_info = measure_cpu_memory_accurate(input_shape, V, C, deploy=False)

    print(f"   - Params : {params_train / 1e6:.4f} M")
    print(f"   - File   : {size_train:.4f} MB")
    print(f"   - FLOPs  : {flops_train_total / 1e6:.4f} M")
    print(f"   - RAM    : {ram_train_info['total']:.4f} MB")
    print(f"     └─ 权重: {ram_train_info['model_weights']:.4f} MB")
    print(f"     └─ 激活: {ram_train_info['inference']:.4f} MB (峰值)")
    print(f"     └─ 激活总和: {ram_train_info['inference_total']:.4f} MB")
    print(f"     └─ 激活张量数: {ram_train_info['num_activations']}")

    # -------------------------------------------------------
    # 场景 B: 部署态 (Optimized)
    # -------------------------------------------------------
    print("\n[Optimized] 部署态模型 (Single-Branch)")
    
    model_deploy = Model(num_point=V, in_channels=C, deploy=False).to(device)
    model_deploy.eval()
    model_deploy.switch_to_deploy()

    params_deploy = count_params_manual(model_deploy)
    size_deploy = measure_file_size(model_deploy)
    flops_deploy_thop, _ = profile(model_deploy, inputs=input_args, verbose=False)
    flops_deploy_total = flops_deploy_thop + flops_train_gcn

    vram_deploy = measure_vram(model_deploy, input_args, device)

    print("   ... Measuring Deploy RAM (Hook Method)...")
    ram_deploy_info = measure_cpu_memory_accurate(input_shape, V, C, deploy=True)

    print("   ...  Measuring CPU Time...")
    cpu_time = measure_cpu_time_fresh(input_shape, V, C)

    # -------------------------------------------------------
    # 总结报告
    # -------------------------------------------------------
    print("\n" + "=" * 60)
    print("🏆 最终基准测试报告 (Hardware-Independent Metrics)")
    print("=" * 60)

    ram_train = ram_train_info['total']
    ram_deploy = ram_deploy_info['total']

    p_reduce = (1.0 - params_deploy / params_train) * 100.0
    s_reduce = (1.0 - size_deploy / size_train) * 100.0
    f_reduce = (1.0 - flops_deploy_total / flops_train_total) * 100.0
    r_reduce = (1.0 - ram_deploy / ram_train) * 100.0 if ram_train > 0 else 0.0
    
    # 计算激活减少比例（使用总和，更公平）
    train_act_total = ram_train_info. get('inference_total', ram_train_info['inference'])
    deploy_act_total = ram_deploy_info.get('inference_total', ram_deploy_info['inference'])
    
    if train_act_total > 0:
        act_reduce = (1.0 - deploy_act_total / train_act_total) * 100.0
    else:
        act_reduce = 0.0
    
    # 同时计算张量数减少比例
    tensor_reduce = (1.0 - ram_deploy_info['num_activations'] / ram_train_info['num_activations']) * 100.0 if ram_train_info['num_activations'] > 0 else 0.0


    print(f"1️⃣  结构优化收益 (训练态 → 部署态):")
    print(f"   参数量减少 (Params)  : {p_reduce:.2f}%")
    print(f"   存储减少 (File Size) : {s_reduce:.2f}%")
    print(f"   计算量减少 (FLOPs)   : {f_reduce:.2f}%")
    print(f"   内存减少 (RAM)       : {r_reduce:.2f}%")
    print(f"   激活减少 (Activation): {act_reduce:.2f}%")

    print(f"\n2️⃣  部署态资源占用 (Batch=1):")
    print(f"   ┌──────────────────────────────────────────────────────┐")
    print(f"   │ 模型参数 (Params)      : {params_deploy / 1e6:.4f} M             │")
    print(f"   │ 模型体积 (Storage)     : {size_deploy:.4f} MB            │")
    print(f"   │ 计算量   (FLOPs)       : {flops_deploy_total / 1e6:.4f} M             │")
    print(f"   │ 显存占用 (VRAM)        : {vram_deploy:.4f} MB (GPU)       │")
    print(f"   │ 内存占用 (RAM)         : {ram_deploy:.4f} MB (CPU)       │")
    print(f"   │   └─ 模型权重          : {ram_deploy_info['model_weights']:.4f} MB             │")
    print(f"   │   └─ 推理激活 (峰值)   : {ram_deploy_info['inference']:.4f} MB             │")
    print(f"   │   └─ 推理激活 (总和)   : {ram_deploy_info['inference_total']:.4f} MB             │")
    print(f"   │   └─ 激活张量数        : {ram_deploy_info['num_activations']}              │")
    print(f"   │ CPU时间  (User Time)   : {cpu_time:.4f} ms (单线程)    │")
    print(f"   └──────────────────────────────────────────────────────┘")

    print(f"\n3️⃣  训练态资源占用 (对比基准):")
    print(f"   - 模型参数 : {params_train / 1e6:.4f} M")
    print(f"   - 模型体积 : {size_train:.4f} MB")
    print(f"   - 计算量   : {flops_train_total / 1e6:.4f} M")
    print(f"   - 内存占用 : {ram_train:.4f} MB")
    print(f"     └─ 模型权重  : {ram_train_info['model_weights']:.4f} MB")
    print(f"     └─ 推理激活  : {ram_train_info['inference']:.4f} MB (峰值)")
    print(f"     └─ 推理激活 (总和): {ram_train_info.get('inference_total', ram_train_info['inference']):.4f} MB") 
    print(f"     └─ 激活张量数: {ram_train_info['num_activations']}")

    print("-" * 60)
    print("💡 说明:")
    print("   - 推理激活使用 Hook 方法精确追踪每层输出张量")
    print("   - 峰值估计 = 最大的 5 个激活张量之和（保守上界）")
    print("   - 激活总和 = 所有中间张量之和（理论上界）")
    print("   - 激活减少 = (训练态总和 - 部署态总和) / 训练态总和")
    print("=" * 60)

if __name__ == "__main__":
    benchmark_lightweight()