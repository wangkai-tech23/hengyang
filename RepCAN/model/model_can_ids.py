import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from model.REP_block.REP_GCN import REP_GCN0
from model.REP_block.REP_TCN import REPTcn_Block

class Model(nn.Module):
    """
    CAN-IDS 定制版模型 (Robust Version)
    集成: Ghost Node 适配, 6通道特征适配, 安全检查
    """
    def __init__(self, num_class=1, num_point=None, in_channels=6, 
                 deploy=False, graph_args=dict(), no_static=False,tcn_mode='multi', **kwargs):
        super(Model, self).__init__()
        
        # 1. 安全检查: 节点数必须显式传入
        if num_point is None:
            # 为了兼容旧脚本，如果没传，暂时回退到 27，但打印警告
            print("⚠️ [Model Warning] num_point 未指定，默认为 27。请确保这与 Feeder (含 Ghost Node) 一致！")
            num_point = 27
        
        self.deploy = deploy
        self.in_channels = in_channels # 默认为 6 (Entropy, Period, Jitter, Load, Diff, Wavelet)
        self.num_point = num_point
        self.no_static = no_static # 记录
        self.tcn_mode = tcn_mode # 记录参数
        
        # -----------------------------------------------------
        # 2. 维度提升层 (Embedding)
        # -----------------------------------------------------
        # 输入归一化: 针对 (N * C) 个特征进行 BatchNorm
        # 注意: 如果加载旧权重(4ch)，这里会报错，必须重新训练
        self.data_bn = nn.BatchNorm1d(num_point * in_channels) 
        
        self.spatial_embed = nn.Sequential(
            nn.Conv2d(in_channels, 64, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # -----------------------------------------------------
        # 3. 空间特征提取 (Spatial GCN)
        # -----------------------------------------------------
        # 传入节点数，用于构建静态图参数 (N, N)传入 no_static 参数
        self.spatial_gcn = REP_GCN0(heads=3, num_point=num_point, deploy=deploy, no_static=no_static)
        
        # -----------------------------------------------------
        # 4. 图池化 (Graph Pooling)
        # -----------------------------------------------------
        self.graph_pool = nn.AdaptiveAvgPool2d((None, 1))
        
        # -----------------------------------------------------
        # 5. 时序特征提取 (Temporal TCN)
        # -----------------------------------------------------
        self.temporal_net = nn.Sequential(
            # Layer 1
            REPTcn_Block(64, 64, kernel_size=5, stride=1, padding=2, deploy=deploy, tcn_mode=self.tcn_mode),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            # Layer 2 (下采样)
            REPTcn_Block(64, 128, kernel_size=5, stride=2, padding=2, deploy=deploy, tcn_mode=self.tcn_mode),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            # Layer 3
            REPTcn_Block(128, 128, kernel_size=5, stride=1, padding=2, deploy=deploy, tcn_mode=self.tcn_mode)
        )
        
        # -----------------------------------------------------
        # 6. SVDD 检测头
        # -----------------------------------------------------
        self.global_pool = nn.AdaptiveAvgPool2d(1) 
        self.projection = nn.Linear(128, 64, bias=False) 
        
        # SVDD 中心 (Buffer, 不参与梯度更新)
        self.register_buffer('center', torch.zeros(64))

    def forward(self, x, adj_dynamic=None):
        """
        x: (B, C, T, V)
        adj_dynamic: (B, T, V, V)
        """
        # 维度适配
        if x.dim() == 5: 
            x = x.squeeze(-1)
        
        N, C, T, V = x.size()
        
        # --- [核心修复] 运行时形状安全检查 ---
        # 如果 Feeder 输出了 6 通道，但模型是按 4 通道初始化的，这里会拦截
        if C != self.in_channels:
            raise ValueError(f"❌ 通道数不匹配! Model期望: {self.in_channels}, 输入数据: {C}。\n"
                             f"   -> 提示: 你是否使用了旧的配置文件？现在默认应该是 6。")
                             
        # 如果 Feeder 计算出的节点数 (含Ghost) 与模型初始化时不一致
        if V != self.num_point:
            raise ValueError(f"❌ 节点数不匹配! Model期望: {self.num_point}, 输入数据: {V}。\n"
                             f"   -> 原因: Feeder 启用了 Ghost Node (N+1)，但 Model 仍使用旧 N 初始化。\n"
                             f"   -> 修复: 在 main.py 中确保 CONFIG['model_args']['num_point'] = train_set.num_nodes")

        # 1. 输入归一化
        x = x.permute(0, 3, 1, 2).contiguous().view(N, V * C, T)
        x = self.data_bn(x)
        x = x.view(N, V, C, T).permute(0, 2, 3, 1).contiguous() 

        # 2. 空间流
        x = self.spatial_embed(x)
        x = self.spatial_gcn(x, adj_dynamic) 
        
        # 3. 聚合
        x = self.graph_pool(x)
        
        # 4. 时间流
        x = self.temporal_net(x)
        
        # 5. 投影
        x = self.global_pool(x)
        x = x.view(N, -1)
        out = self.projection(x)
        
        return out

    def init_center(self, loader, device='cpu', eps=0.1):
        print("正在初始化 SVDD 中心 c ...")
        n_samples = 0
        c = torch.zeros(self.projection.out_features, device=device)
        self.eval()
        
        with torch.no_grad():
            for data, _, _ in tqdm(loader, desc="Init Center"):
                # 兼容字典或元组输入
                if isinstance(data, dict):
                    x = data['node_features'].to(device)
                    adj = data['adjacency'].to(device)
                else:
                    x, adj = data[0].to(device), data[1].to(device)

                outputs = self.forward(x, adj)
                n_samples += x.shape[0]
                c += torch.sum(outputs, dim=0)
        
        c /= n_samples
        # 防止中心塌缩
        c[(abs(c) < eps) & (c < 0)] = -eps
        c[(abs(c) < eps) & (c > 0)] = eps
        
        self.center = c
        self.train()
        print(f"SVDD 中心初始化完成. Norm: {torch.norm(self.center):.4f}")

    def switch_to_deploy(self):
        """切换部署模式"""
        if self.deploy: return
        
        if hasattr(self.spatial_gcn, 'switch_to_deploy'):
            self.spatial_gcn.switch_to_deploy()
        
        for m in self.temporal_net.modules():
            if hasattr(m, 'switch_to_deploy'):
                m.switch_to_deploy()
        
        self.deploy = True
        self.eval()
        print("模型已切换至部署模式 (Deploy Mode): 分支已融合。")