import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from collections import defaultdict, Counter
import math
import re
import json
import os
from typing import List, Dict, Tuple, Any

# 依赖检查
try:
    import pywt
except ImportError:
    print("❌ 严重警告: 未检测到 PyWavelets 库！请运行 pip install PyWavelets")
    pywt = None

class CANMessage:
    # 使用 slots 极大降低内存占用
    __slots__ = ['id', 'timestamp', 'payload', 'dlc']
    def __init__(self, can_id: int, timestamp: float, payload: bytes, dlc: int = None):
        self.id = can_id
        self.timestamp = timestamp
        self.payload = payload
        self.dlc = dlc or len(payload)

class GraphData:
    def __init__(self, adjacency_matrix: np.ndarray, node_features: np.ndarray):
        self.A = adjacency_matrix
        self.X = node_features

class CANFeeder(Dataset):
    """
    CANFeeder (Final Robust Version - Chinese Comments)
    1. 内存: Lazy Mode (只存文本，不预算图，解决内存爆炸)
    2. 标签: 预生成全量 Label 数组，窗口判断严谨 (Sum > 0)
    3. 特征: 完整保留物理特征 (Diff/Wavelet/Log1p)
    4. 提示: 恢复详细的 Print 输出
    """
    
    def __init__(self, data_path, split='train', W=200, L=10, s_step=None, debug=False, id_map=None, feature_mode='all', no_ghost=False):
        self.data_path = data_path
        self.split = split
        self.W = W
        self.L = L
        self.s_step = s_step if s_step else max(1, W // 2)
        self.debug = debug
        self.id_map = id_map
        self.feature_mode = feature_mode  # <--- 新增这行
        self.no_ghost = no_ghost # <--- 新增这行
        
        self.global_id_map = {}
        self.ghost_idx = 0
        self.num_nodes = 0
        self.messages = [] 
        # [修复] 预先生成标签数组，内存占用极小(int8)，但查询极快且准
        self.labels = np.array([], dtype=np.int8) 
        self.start_time = 0.0
        
        self.load_data()
        
    def load_data(self):
        print(f"[{self.split}] 正在加载原始报文 (Lazy Mode): {os.path.basename(self.data_path)} ...")
        self.messages = self._load_raw_messages()
        
        if not self.messages:
            print(f"⚠️ [警告] 数据加载为空: {self.data_path}")
            self.num_sequences = 0
            return

        # --- 1. 构建 ID Map ---
        if self.id_map is None:
            # [训练模式] 主动构建 ID 映射
            all_unique_ids = sorted(list(set(msg.id for msg in self.messages)))
            self.global_id_map = {cid: i+1 for i, cid in enumerate(all_unique_ids)}
            
            # 【恢复 Print】详细 ID 信息
            print(f"[{self.split}] ID映射构建完毕:")
            print(f"   - Ghost Node Index: {self.ghost_idx} (Reserved)")
            print(f"   - Real IDs Count  : {len(all_unique_ids)} (Indices 1~{len(all_unique_ids)})")
        else:
            # [测试模式] 继承映射表
            # 防御性修复: 检查是否占用了 0 号位
            if 0 in self.id_map.values():
                print(f"⚠️ [警告] 检测到传入 ID Map 包含索引 0 (与 Ghost 冲突)！")
                print(f"   -> 正在自动执行偏移修复 (All Indices +1)...")
                self.global_id_map = {k: v + 1 for k, v in self.id_map.items()}
            else:
                self.global_id_map = self.id_map
            print(f"[{self.split}] 继承 ID 映射表 (Size: {len(self.global_id_map)})")
            
        max_idx = max(self.global_id_map.values()) if self.global_id_map else 0
        self.num_nodes = max_idx + 1
        
        # --- 2. 计算序列数量 ---
        self.total_msgs = len(self.messages)
        self.span = self.W * self.L
        if self.total_msgs < self.span:
            self.num_sequences = 0
        else:
            self.num_sequences = (self.total_msgs - self.span) // self.s_step + 1
            
        print(f"[{self.split}] 准备就绪: {self.num_sequences} 个样本")

    # =========================================================
    #  Parsers
    # =========================================================
    def _load_raw_messages(self) -> List[CANMessage]:
        if self.data_path.endswith('.log'):
            json_path = os.path.join(os.path.dirname(self.data_path), 'capture_metadata.json')
            if os.path.exists(json_path): return self._parse_road_log(json_path)
            json_path_up = os.path.join(os.path.dirname(os.path.dirname(self.data_path)), 'capture_metadata.json')
            if os.path.exists(json_path_up): return self._parse_road_log(json_path_up)
            
            print("⚠️ 未找到 capture_metadata.json，尝试作为普通 TXT 解析...")
            return self._parse_txt_log()
        elif self.data_path.endswith('.txt'): return self._parse_txt_log()
        elif self.data_path.endswith('.csv'): return self._parse_csv_log()
        
        raise NotImplementedError(f"不支持的文件格式: {self.data_path}")

    def _parse_road_log(self, metadata_path) -> List[CANMessage]:
        print(f"   -> 检测到 ROAD 数据集，正在加载元数据: {metadata_path}")
        try:
            with open(metadata_path, 'r') as f: metadata = json.load(f)
        except Exception as e:
            print(f"❌ 元数据读取失败: {e}")
            return []
        
        filename_key = os.path.basename(self.data_path).replace('.log', '')
        info = metadata.get(filename_key, {})
        raw_intervals = info.get('injection_interval', [])
        if raw_intervals and not isinstance(raw_intervals[0], list):
            raw_intervals = [raw_intervals]
        
        messages = []
        try:
            with open(self.data_path, 'r') as f:
                for line in f:
                    parts = line.split()
                    if len(parts) < 3: continue
                    try:
                        timestamp = float(parts[0].strip('()'))
                        if '#' in parts[2]:
                            id_str, pay_str = parts[2].split('#')
                            if len(pay_str) % 2 != 0: pay_str = '0' + pay_str
                            payload = bytes.fromhex(pay_str)
                            messages.append(CANMessage(int(id_str, 16), timestamp, payload))
                    except: continue
        except Exception as e:
            print(f"⚠️ 解析 Log 文件失败: {os.path.basename(self.data_path)} -> {e}")
            return []
        
        # [修复] 补全标签生成逻辑
        if messages: 
            self.start_time = messages[0].timestamp
            self.labels = np.zeros(len(messages), dtype=np.int8)
            
            if raw_intervals:
                ts_array = np.array([m.timestamp for m in messages])
                elapsed_times = ts_array - self.start_time
                for start, end in raw_intervals:
                    mask = (elapsed_times >= start) & (elapsed_times <= end)
                    self.labels[mask] = 1
            
            # 【恢复 Print】打印解析结果
            print(f"ROAD 解析成功: {len(messages)} 条 (攻击样本: {np.sum(self.labels)})")
            
        return messages

    def _parse_txt_log(self) -> List[CANMessage]:
        messages = []
        success_count = 0
        fail_count = 0
        
        try:
            with open(self.data_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    parts = line.split()
                    if len(parts) < 6: continue 

                    try:
                        if 'ID:' in parts:
                            ts_str = parts[1].replace(':', '')
                            timestamp = float(ts_str)
                            id_idx = parts.index('ID:') + 1
                            can_id = int(parts[id_idx], 16)
                            
                            if 'DLC:' in parts:
                                dlc_idx = parts.index('DLC:') + 1
                                dlc = int(parts[dlc_idx])
                                payload_start = dlc_idx + 1
                            else:
                                dlc = 8
                                payload_start = id_idx + 1
                        else:
                            timestamp = float(parts[0])
                            can_id = int(parts[1], 16)
                            dlc = int(parts[2])
                            payload_start = 3

                        payload_end = min(payload_start + dlc, len(parts))
                        payload_hexs = parts[payload_start : payload_end]
                        valid_hexs = []
                        for h in payload_hexs:
                            if len(h) <= 2 and all(c in '0123456789abcdefABCDEF' for c in h):
                                valid_hexs.append(int(h, 16))
                        
                        valid_payload = bytes(valid_hexs)
                        messages.append(CANMessage(can_id, timestamp, valid_payload, len(valid_payload)))
                        success_count += 1
                        
                    except Exception:
                        fail_count += 1
                        continue
        except Exception as e:
             print(f"⚠️ 解析 TXT 文件失败: {e}")

        # 【恢复 Print】详细统计
        print(f"TXT 解析完成: 成功 {success_count} 条, 失败/跳过 {fail_count} 条")
        self.labels = np.zeros(len(messages), dtype=np.int8)
        return messages

    def _parse_csv_log(self) -> List[CANMessage]:
        def safe_hex_to_int(x):
            try:
                s = str(x).strip()
                if s.lower().startswith('0x') or any(c in 'abcdef' for c in s.lower()):
                    return int(s, 16)
                return int(float(s))
            except: return 0

        print(f"正在智能解析 CSV (强制宽列模式): {self.data_path} ...")
        
        try:
            col_names = ['timestamp', 'canid', 'dlc', 
                         'data0', 'data1', 'data2', 'data3', 'data4', 'data5', 'data6', 'data7', 
                         'flag']

            df = pd.read_csv(self.data_path, header=None, names=col_names, on_bad_lines='skip', low_memory=False)

            first_val = str(df.iloc[0]['timestamp']).lower()
            if 'time' in first_val or 'stamp' in first_val:
                df = df.iloc[1:]

            timestamps = pd.to_numeric(df['timestamp'], errors='coerce').fillna(0.0).values
            can_ids = df['canid'].astype(str).apply(safe_hex_to_int).values
            dlcs = pd.to_numeric(df['dlc'], errors='coerce').fillna(8).astype(int).values
            
            payload_cols = ['data0', 'data1', 'data2', 'data3', 'data4', 'data5', 'data6', 'data7']
            payloads_np = df[payload_cols].fillna(0).astype(str).applymap(safe_hex_to_int).values

            if 'flag' in df.columns:
                raw_flags = df['flag']
            else:
                raw_flags = df.iloc[:, -1]
                
            flags_str = raw_flags.astype(str).str.strip().str.upper()
            self.labels = np.where(flags_str.str.contains('T') | flags_str.str.contains('ATTACK'), 1, 0).astype(np.int8)

            messages = []
            for cid, ts, p_data, dlc in zip(can_ids, timestamps, payloads_np, dlcs):
                real_dlc = min(dlc, 8)
                valid_payload = bytes(p_data[:real_dlc].tolist())
                messages.append(CANMessage(cid, ts, valid_payload, real_dlc))
            
            # 【恢复 Print】
            print(f"CSV 解析成功: {len(messages)} 条 (攻击样本: {np.sum(self.labels)})")
            return messages

        except Exception as e:
            print(f"❌ CSV 解析失败: {e}")
            return []

    # =========================================================
    #  Lazy GetItem (实时计算)
    # =========================================================
    def __len__(self):
        return self.num_sequences

    def __getitem__(self, index):
        # 1. 窗口索引
        start_idx = index * self.s_step
        end_idx = start_idx + self.span
        
        # 边界修正
        if end_idx > len(self.messages):
            print(f"⚠️ 样本 {index} 不完整: {len(self.messages) - start_idx}/{self.span}")   
            end_idx = len(self.messages)
            
        # 2. 标签计算 (修复：窗口内有1即为1)
        label = 0
        if len(self.labels) > 0: 
            if np.sum(self.labels[start_idx:end_idx]) > 0:
                label = 1

        # 3. 实时构建图序列
        nf_list = []
        adj_list = []
        
        # [修复] 对齐全局索引切片
        for t in range(self.L):
            curr_start = start_idx + t * self.W
            curr_end = curr_start + self.W
            
            # 直接从大列表取，逻辑最清晰
            sub_msgs = self.messages[curr_start : curr_end]
            
            # 调用原版逻辑
            adj, x = self._build_directed_attributed_graph(sub_msgs)
            nf_list.append(x)
            adj_list.append(adj)
            
        # 4. 转 Tensor
        nf_t = torch.tensor(np.stack(nf_list), dtype=torch.float32).permute(2, 0, 1)
        adj_t = torch.tensor(np.stack(adj_list), dtype=torch.float32)
        adj_t = torch.log1p(adj_t)
        adj_t = torch.clamp(adj_t, max=10.0)
        
        return {'node_features': nf_t, 'adjacency': adj_t}, label, index

    # =========================================================
    #  原版构图逻辑 (完全保留)
    # =========================================================
    def _build_directed_attributed_graph(self, window_messages: List[CANMessage]) -> Tuple[np.ndarray, np.ndarray]:
        num_nodes = self.num_nodes
        id_to_idx = self.global_id_map
        ghost_idx = self.ghost_idx
        
        edges_delta_t = defaultdict(list)
        mapped_msgs = []
        id_bucket = defaultdict(list)
        
        for m in window_messages:
            # === 【新增消融逻辑】 ===
            if self.no_ghost and (m.id not in id_to_idx):
                continue # 丢弃未知的 OOV 节点，不参与后续构图与特征计算
            # =======================
            idx = id_to_idx.get(m.id, ghost_idx)
            mapped_msgs.append((idx, m))
            id_bucket[idx].append(m)
            
        # 构边 (均值+方差权重)
        for k in range(1, len(mapped_msgs)):
            (src_idx, msg_prev), (dst_idx, msg_curr) = mapped_msgs[k-1], mapped_msgs[k]
            dt = msg_curr.timestamp - msg_prev.timestamp
            edges_delta_t[(src_idx, dst_idx)].append(dt)
            
        adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
        for (i, j), dts in edges_delta_t.items():
            cnt = len(dts)
            w = cnt / (float(np.mean(dts)) + float(np.std(dts)) + 1e-6)
            adj[i, j] = w
            
        # 特征 (Entropy, Diff, Wavelet, Log1p)
        # === 【修改开始】动态确定特征维度 ===
        if self.feature_mode == 'stat':
            feat_dim = 4
        elif self.feature_mode == 'phys':
            feat_dim = 2
        else:
            feat_dim = 6
            
        node_feats = np.zeros((num_nodes, feat_dim), dtype=np.float32) # <--- 使用变量
        # === 【修改结束】 ===
        #total_msgs = len(window_messages) if len(window_messages) > 0 else 1
        
        # === 【消融实验严密隔离：重构有效窗口基数】 ===
        if getattr(self, 'no_ghost', False):
            # 仅统计存活下来的已知节点报文数，彻底屏蔽对攻击流量规模的感知
            total_msgs = sum(len(msgs) for msgs in id_bucket.values())
            if total_msgs == 0: 
                total_msgs = 1 # 防御极端情况：整个窗口全是未知攻击，全部被丢弃
        else:
            total_msgs = len(window_messages) if len(window_messages) > 0 else 1
        # ===============================================
        
        for idx, msgs in id_bucket.items():
            # (1) Entropy
            all_b = []
            for m in msgs: all_b.extend(m.payload)
            entropy = 0.0
            if all_b:
                cnt = Counter(all_b)
                l = len(all_b)
                raw_ent = -sum((c/l)*math.log2(c/l) for c in cnt.values())
                entropy = math.log1p(raw_ent)
                
            # (2) Period
            mp, pj = 0.0, 0.0
            if len(msgs) > 1:
                ts = [m.timestamp for m in msgs]
                diffs = np.diff(ts)
                mp = np.mean(diffs)
                pj = np.std(diffs)
                
            # (3) Load
            load = len(msgs) / total_msgs
            
            # (4) Physics
            # Use all payload bytes instead of only the first two so ROAD attacks
            # that modify later bytes are still reflected in the physical channel.
            pay_diff, wavelet = 0.0, 0.0
            payload_rows = []
            for m in msgs:
                row = np.zeros(8, dtype=np.float32)
                if m.dlc > 0:
                    valid_payload = np.frombuffer(m.payload[:m.dlc], dtype=np.uint8).astype(np.float32)
                    row[:len(valid_payload)] = valid_payload
                payload_rows.append(row)
                
            if len(payload_rows) > 1:
                payload_arr = np.stack(payload_rows, axis=0)
                diffs = np.abs(np.diff(payload_arr, axis=0))
                pay_diff = math.log1p(float(np.mean(diffs)))
                
                if pywt:
                    try:
                        wavelet_energy = []
                        for byte_idx in range(payload_arr.shape[1]):
                            series = payload_arr[:, byte_idx]
                            if np.count_nonzero(series) == 0:
                                continue
                            _, cD = pywt.dwt(series, 'haar')
                            if len(cD) > 0:
                                wavelet_energy.append(float(np.mean(cD**2)))
                        if wavelet_energy:
                            wavelet = math.log1p(float(np.mean(wavelet_energy)))
                    except:
                        pass
            
            # === 【修改开始】 ===
            full_features = [entropy, mp, pj, load, pay_diff, wavelet]
            
            if self.feature_mode == 'stat':
                # Variant A: 仅统计 (Entropy, Period, Jitter, Load) -> 前4个
                # 注意: Load 属于流量统计，建议归入 Stat
                node_feats[idx] = full_features[:4] 
                
            elif self.feature_mode == 'phys':
                # Variant B: 仅物理 (Diff, Wavelet) -> 后2个
                node_feats[idx] = full_features[4:]
                
            else:
                # Ours: 全特征
                node_feats[idx] = full_features
            # === 【修改结束】 ===
            
        return adj, node_feats
