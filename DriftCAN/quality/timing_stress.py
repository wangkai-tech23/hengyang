"""Measure deployment stages per CAN message and evaluate a fixed low-rate replay."""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from causal_quality import TimedIDS
from rerun_quality import ATTACKS, SOURCES, score, split_capture, read_rss_mib
from unified_quality import load_captures
from vehicular_ids.models.model import DualStreamIDSConfig


def load_kernel():
    lib = ctypes.CDLL(str(Path(__file__).with_name('stream_max_chunk.so')))
    kernel = lib.stream_max_chunk
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
    i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    kernel.argtypes = [f32,i64,ctypes.c_int64,ctypes.c_int,ctypes.c_int,ctypes.c_bool,f32,f32,f32]
    kernel.restype = ctypes.c_int64
    return kernel


class Replay:
    def __init__(self, model, nodes, device):
        self.model = model
        self.device = device
        self.nodes = nodes
        self.kernel = load_kernel()
        self.width = model.config.hidden_dim
        self.reset()

    def reset(self):
        self.state = np.zeros((self.nodes,self.width), dtype=np.float32)
        self.peak = np.zeros(self.width,dtype=np.float32)
        self.last = np.full(self.nodes,np.nan,dtype=np.float64)

    def prepare(self, ids, timestamps, payload):
        order = ids.argsort(kind='stable')
        ordered_ids = ids[order]
        ts = timestamps[order]
        first = np.r_[True,ordered_ids[1:] != ordered_ids[:-1]]
        last = np.r_[first[1:],True]
        previous = np.r_[0.,ts[:-1]]
        previous[first] = self.last[ordered_ids[first]]
        sorted_dt = np.nan_to_num(ts-previous,nan=0.)
        self.last[ordered_ids[last]] = ts[last]
        dt = np.empty(len(ids),dtype=np.float32)
        dt[order] = sorted_dt
        return np.ascontiguousarray(ids,dtype=np.int64),torch.from_numpy(dt[:,None]),payload.contiguous()

    @torch.inference_mode()
    def detect(self, prepared, incremental=True):
        ids,dt,payload = prepared
        fused=self.model.encode_node_features(payload.to(self.device),dt.to(self.device))['h_node_fused']
        features=np.ascontiguousarray(fused.cpu().numpy())
        maxima=np.empty_like(features)
        scans=self.kernel(features,ids,len(ids),self.nodes,self.width,incremental,maxima,self.state,self.peak)
        graph=self.model.gnn.lin_l(torch.from_numpy(maxima).to(self.device))+self.model.gnn.lin_r(fused)
        logits=self.model.classify_embeddings(graph)
        return logits,scans


def sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def open_model(path,device):
    model=TimedIDS(DualStreamIDSConfig(hidden_dim=32)).to(device)
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    return model.eval()


def warm_model(path,device,batch):
    model=open_model(path,device)
    replay=Replay(model,2048,device)
    dummy=(np.zeros(batch,dtype=np.int64),torch.zeros(batch,1),torch.zeros(batch,1,8))
    for _ in range(5):
        replay.detect(dummy)
    sync(device)
    del dummy
    gc.collect()
    return read_rss_mib()


def reference_parts(row,sources):
    normal,*captures=sources
    if len(row['split_audit'])==2:
        i=SOURCES.index(next(k for k in row['split_audit'] if k!=SOURCES[0]))
        collection=[(SOURCES[0],normal),(SOURCES[i],sources[i])]
    else:
        from unified_quality import merge_attack_captures
        merged,_,_,_=merge_attack_captures(captures)
        collection=[(SOURCES[0],normal)]+[(k,merged) for k in row['split_audit'] if k!=SOURCES[0]]
    ids=torch.unique(torch.cat([src.node_idx.unique() for _,src in collection]))
    remap=np.full(normal.num_nodes,-1,dtype=np.int64)
    remap[ids.numpy()]=np.arange(len(ids))
    parts=[]
    for key,src in collection:
        audit=row['split_audit'][key][-1]
        part=slice(audit['first_row'],audit['last_row']+1)
        ts=src.timestamps[part].view(-1).numpy()
        src_ids=src.node_idx[part].numpy()
        labels=src.labels[part].numpy()
        assert len(ts)==audit['normal']+audit['attack']
        assert float(ts[0])==audit['first_timestamp'] and float(ts[-1])==audit['last_timestamp']
        parts.append((src_ids,ts,src.payload_raw[part],labels))
    return parts,remap,len(ids)


def test_stream(replay,parts,remap,batch,seed=None,incremental=True):
    scores,labels=[],[]
    seconds=np.zeros(2)
    scans=0
    rng=np.random.default_rng(seed)
    for ids,ts,payload,y in parts:
        replay.reset()
        if seed is not None:
            kept=np.flatnonzero((y==0)|(rng.random(len(y))<.25))
            ids,ts,payload,y=ids[kept],ts[kept],payload[torch.from_numpy(kept)],y[kept]
        for start in range(0,len(y),batch):
            sl=slice(start,start+batch)
            start_p=perf_counter()
            prepared=replay.prepare(remap[ids[sl]],ts[sl],payload[sl])
            seconds[0]+=perf_counter()-start_p
            sync(replay.device)
            start_d=perf_counter()
            logits,n=replay.detect(prepared,incremental)
            sync(replay.device)
            seconds[1]+=perf_counter()-start_d
            scans+=n
            scores.append((logits[:,1]-logits[:,0]).cpu().numpy())
            labels.append(y[sl])
    return np.concatenate(labels),np.concatenate(scores),seconds,scans


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic=True
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    old=Path('results/extended_metrics')
    checkpoints={name:Path('results')/f'{name}_full'/'checkpoint.pt' for name in ATTACKS}
    checkpoints['Car-Hacking unified']=old/'checkpoint.pt'
    memory={}
    for name,path in checkpoints.items():
        memory[name]=warm_model(path,device,args.batch_size)
        if device.type=='cuda':
            torch.cuda.empty_cache()
    sources=load_captures(old/'capture_arrays.pt')
    baseline=json.loads((old/'summary.json').read_text())['rows']
    result={}
    for name,path in checkpoints.items():
        started=perf_counter()
        row=baseline[name]
        threshold=row['test']['threshold']
        parts,remap,nodes=reference_parts(row,sources)
        replay=Replay(open_model(path,device),nodes,device)
        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats()
        timings=[]
        for _ in range(3):
            y,m,t,scans=test_stream(replay,parts,remap,args.batch_size)
            timings.append(t)
        processing,detection=[median(values)*1000/len(y) for values in zip(*timings)]
        peak_vram=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0.
        current=score(y,m,threshold)
        for key in ('frames','tp','tn','fp','fn'):
            assert current[key]==row['test'][key],(name,key,current[key],row['test'][key])
        y2,m2,_,_=test_stream(replay,parts,remap,args.batch_size,seed=2026)
        stress=score(y2,m2,threshold)
        result[name]={'nominal':current,'low_rate_stress':stress,'timing':{
            'processing_ms_per_message':processing,'detection_ms_per_message':detection,
            'inference_ms_per_message':processing+detection,'batch_size':args.batch_size,
            'timing_repeats':3,'deployment_rss_mib':memory[name],
            'inference_peak_allocated_vram_mib':peak_vram,
            'pruning_ratio':1-scans/len(y),
        }}
        print(name,result[name], 'seconds',round(perf_counter()-started,2),flush=True)
        file=name.replace(' ','_')+'.json'
        (args.output/file).write_text(json.dumps(result[name],indent=2)+'\n')
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
