import torch
from torch import nn, einsum
from .transforms import *

class REP_GCN0(nn.Module):
    """
    支持动态图与静态图融合的重参数化 GCN 层
    修复: 
    1. 保护 beta 参数不被误 detach
    2. 增强 get_equivalent_kernel_bias 的鲁棒性
    """
    def __init__(self, heads=3, num_point=27, deploy=False, nonlinear=None, no_static=False):
        super(REP_GCN0, self).__init__()
        # ⚠️ 必须在最早的地方进行属性绑定，防止后面的 if 语句报错
        self.no_static = no_static
        self.deploy = deploy
        if nonlinear is None:
            self.nonlinear = nn.Identity()
        else:
            self.nonlinear = nonlinear
        self.heads = heads
        self.num_point = num_point
        
        # --- 静态图部分 (Static Graph) ---
        if not self.no_static: # 只有在非消融状态下才初始化静态图参数
            if deploy:
                # 部署时，只保留融合后的 A
                self.A = nn.Parameter(torch.zeros(self.num_point, self.num_point))
            else:
                # 训练时，使用多头静态图 PA
                self.PA = torch.nn.Parameter(torch.Tensor(torch.rand(self.heads, self.num_point, self.num_point) * 0.2 + 0.9))
                # alpha: 静态图权重 (将在部署时融合)
                self.alpha = nn.Parameter(torch.tensor(1.0)) 
            
        # --- 动态图部分 (Dynamic Graph) ---
        # beta: 动态图权重 (必须保留，用于运行时调节)
        self.beta = nn.Parameter(torch.tensor(2.0))

    def get_equivalent_kernel_bias(self):
        if self.no_static: return None # 消融模式下无等效静态图
        """
        计算等效静态图权重
        修复: 增加对 deploy 状态的检查，防止报错
        """
        # 情况A: 已经是部署模式，直接返回 A
        if self.deploy or hasattr(self, 'A'):
            return self.A.data
            
        # 情况B: 训练模式，计算融合权重
        if hasattr(self, 'PA') and hasattr(self, 'alpha'):
            return self.alpha * torch.sum(self.PA, 0)
            
        # 情况C: 异常状态 (不应该发生)
        return torch.zeros(self.num_point, self.num_point)

    def switch_to_deploy(self):
        """
        重参数化：将多分支静态图合并，并吸收 alpha 参数
        修复: 不再粗暴 detach 所有参数，保护 beta
        """
        if self.deploy or self.no_static: # 消融模式下无需融合
            self.deploy = True
            return

        # 1. 计算融合后的静态图 (alpha * sum(PA))
        kernel = self.get_equivalent_kernel_bias()
        
        # 2. 注册新参数 A (使用 detach 切断与旧参数的梯度联系)
        self.A = nn.Parameter(kernel.detach())
        
        # 3. 精准删除旧参数 (PA 和 alpha)
        # 注意：不要使用 self.parameters().detach_()，那样会冻结 beta！
        if hasattr(self, 'PA'):
            del self.PA
        if hasattr(self, 'alpha'):
            del self.alpha
            
        # 4. 更新状态
        self.deploy = True
        # print("RepGCN switched to deploy mode. (Beta preserved)")

    def forward(self, inputs, adj_dynamic=None):
        """
        inputs:      (B, C, T, V) 输入节点特征
        adj_dynamic: (B, T, V, V) 动态邻接矩阵 (来自 Feeder 的时序图)
        """
        # 1. 如果开启了无静态图的消融实验
        if self.no_static:
            if adj_dynamic is None:
                raise ValueError("在 no_static 模式下，必须提供 adj_dynamic！")
            # 完全依赖动态图: A_final = beta * A_dynamic
            A_final = self.beta * adj_dynamic
            res = einsum('btvu, bctu -> bctv', A_final, inputs)
            return self.nonlinear(res)
        
        # 1. 获取静态图 A_static
        if self.deploy:
            A_static = self.A
        else:
            # 训练态：显式计算 alpha * sum(PA)
            A_static = torch.sum(self.PA, 0)
            
        # 2. 双流融合逻辑 (Dual-Stream Fusion)
        if adj_dynamic is not None:
            # 确保设备一致
            if A_static.device != adj_dynamic.device:
                A_static = A_static.to(adj_dynamic.device)
                
            if self.deploy:
                # [部署模式]
                # A_static 已经包含了 alpha
                # Formula: A_final = A_static_fused + beta * A_dynamic
                A_final = A_static + (self.beta * adj_dynamic)
            else:
                # [训练模式]
                # Formula: A_final = alpha * A_static + beta * A_dynamic
                A_final = (self.alpha * A_static) + (self.beta * adj_dynamic)
            
            # 3. 动态图卷积
            # Einsum: A[b,t,v,u] * X[b,c,t,u] -> Out[b,c,t,v]
            res = einsum('btvu, bctu -> bctv', A_final, inputs)
            
        else:
            # 退化情况：仅使用静态图 (如无动态输入)
            # 如果是训练态，别忘了乘 alpha
            if not self.deploy:
                A_static = self.alpha * A_static
            
            # 静态图卷积
            # Einsum: A[i,v] * X[b,c,t,v] -> Out[b,c,t,i]
            res = einsum('iv, bctv -> bcti', A_static, inputs)

        return self.nonlinear(res)