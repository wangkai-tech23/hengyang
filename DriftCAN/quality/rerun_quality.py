"""Recheck saved detectors and train a single model on all Car-Hacking captures."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from causal_quality import Segment, TimedIDS, run_classifier, validation_threshold
from main import set_seed
from vehicular_ids.data.dataset import CarHackingCANDataset
from vehicular_ids.models.model import DualStreamIDSConfig

ATTACKS = ('DoS', 'Fuzzy', 'RPM', 'gear')
SOURCES = ('normal_run_data.txt', *(f'{name}_dataset.csv' for name in ATTACKS))


def split_capture(source, normal, whole_capture):
    ts = source.timestamps.view(-1)
    if normal:
        left, right = 0, len(source)
    else:
        positives = torch.nonzero(source.labels == 1, as_tuple=True)[0]
        left = int(torch.searchsorted(ts, ts[positives[0]]))
        right = int(torch.searchsorted(ts, ts[positives[-1]], right=True))
    n = right - left
    train_end = left + int(n * .7)
    val_start = int(torch.searchsorted(ts, ts[train_end - 1] + 1., right=True))
    val_end = val_start + int(n * .1)
    test_start = int(torch.searchsorted(ts, ts[val_end - 1] + 1., right=True))
    slices = (
        slice(0 if whole_capture else left, train_end),
        slice(val_start, val_end),
        slice(test_start, len(source) if whole_capture else right),
    )
    assert 0 <= slices[0].start < train_end < val_start < val_end < test_start < slices[-1].stop
    assert float(ts[val_start] - ts[train_end - 1]) > 1
    assert float(ts[test_start] - ts[val_end - 1]) > 1
    audit = []
    for name, part in zip(('train','validation','test'), slices):
        labels = source.labels[part]
        attacks = int(labels.sum())
        assert normal or 0 < attacks < len(labels)
        audit.append({
            'split': name, 'first_row': part.start, 'last_row': part.stop-1,
            'first_timestamp': float(ts[part.start]), 'last_timestamp': float(ts[part.stop-1]),
            'normal': len(labels)-attacks, 'attack': attacks,
        })
    return slices, audit


def build_segment(source, part, remap, device):
    ids = remap[source.node_idx[part]]
    ts = source.timestamps[part].view(-1)
    order = ids.argsort(stable=True)
    sorted_ids = ids[order]
    ordered_ts = ts[order]
    dt = torch.zeros(len(ids))
    dt[order[1:]] = torch.where(
        sorted_ids[1:] == sorted_ids[:-1], ordered_ts[1:] - ordered_ts[:-1], 0.
    ).float()
    return Segment(ids.to(device), source.payload_raw[part].to(device),
                   dt[:,None].to(device), source.labels[part].to(device))


def prepare_splits(sources, names, whole_capture, device):
    used_ids = torch.unique(torch.cat([ds.node_idx.unique() for ds in sources]))
    remap = torch.full((sources[0].num_nodes,), -1, dtype=torch.long)
    remap[used_ids] = torch.arange(len(used_ids))
    all_splits = [[],[],[]]
    audit = {}
    test_preprocessing = 0.0
    for i,(name, source) in enumerate(zip(names, sources)):
        parts, audit[name] = split_capture(source, i == 0, whole_capture)
        for collection, part in zip(all_splits, parts):
            started = perf_counter()
            collection.append(build_segment(source, part, remap, device))
            if collection is all_splits[2]:
                test_preprocessing += perf_counter()-started
    return all_splits, len(used_ids), audit, test_preprocessing


def train_epoch(model, segments, nodes, batch_size, optimizer):
    model.train()
    steps = [math.ceil(len(s.y) / batch_size) for s in segments]
    schedule = sorted((k / count, i, k) for i, count in enumerate(steps) for k in range(count))
    state = [s.payload.new_zeros(nodes, model.config.hidden_dim) for s in segments]
    for _, i, batch_index in schedule:
        s = segments[i]
        part = slice(batch_index * batch_size, (batch_index + 1) * batch_size)
        optimizer.zero_grad(set_to_none=True)
        logits = model.causal_logits(s.node[part], s.payload[part], s.dt[part], state[i])
        loss = nn.functional.cross_entropy(logits, s.y[part])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()


def train_all(model, train, val, nodes, batch_size, epochs, out):
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    best = (-1., -1.)
    for epoch in range(epochs):
        start = perf_counter()
        train_epoch(model, train, nodes, batch_size, opt)
        labels, margins = run_classifier(model, val, nodes, batch_size)
        threshold = validation_threshold(labels, margins, .05)
        current = score(labels, margins, threshold)
        key = (current['f1'], current['auroc'])
        print('unified epoch', epoch+1, 'seconds', round(perf_counter()-start, 2), current, flush=True)
        if key > best:
            best = key
            torch.save(model.state_dict(), out/'checkpoint.pt')
            (out/'validation.json').write_text(json.dumps(current, indent=2)+'\n')
    model.load_state_dict(torch.load(out/'checkpoint.pt', weights_only=True))


def score(labels, margins, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score
    pos = labels == 1
    pred = margins >= threshold
    tp = int(np.count_nonzero(pos & pred))
    fp = int(np.count_nonzero(~pos & pred))
    fn = int(np.count_nonzero(pos & ~pred))
    tn = int(np.count_nonzero(~pos & ~pred))
    n = len(labels)
    div = lambda num, denom: num/denom if denom else 0.
    return dict(
        accuracy=(tp+tn)/n, precision=div(tp,tp+fp), auroc=float(roc_auc_score(labels,margins)),
        f1=div(2*tp,2*tp+fp+fn), recall=div(tp,tp+fn), fpr=div(fp,fp+tn),
        average_precision=float(average_precision_score(labels,margins)),
        mcc=div(tp*tn-fp*fn,math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),
        tp=tp,fp=fp,fn=fn,tn=tn,frames=n,threshold=threshold,
    )


def rpm_rank_audit(labels, margins, train_segment, test_segment):
    positive = margins[labels == 1]
    negative = np.sort(margins[labels == 0])
    lower = np.searchsorted(negative,positive,side='left')
    upper = np.searchsorted(negative,positive,side='right')

    def signatures(s):
        mask = s.y == 1
        payload = (s.payload[mask].cpu().numpy().reshape(-1,8)*255).round().astype(np.uint8)
        record = np.empty(len(payload), dtype=[('id','<i8'),('payload','<u8')])
        record['id'] = s.node[mask].cpu().numpy()
        record['payload'] = payload.copy(order='C').view('<u8').reshape(-1)
        return record

    known = np.isin(signatures(test_segment),np.unique(signatures(train_segment)))
    return dict(
        positive_negative_pairs=len(positive)*len(negative),
        reversed_pairs=int((len(negative)-upper).sum()),
        tied_pairs=int((upper-lower).sum()),
        attack_test_ids_and_payload_seen_in_train=int(known.sum()),
        attack_test_positive_frames=len(known),
    )


def read_rss_mib():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            return int(line.split()[1])/1024
    raise RuntimeError('Linux RSS unavailable')


def benchmark(model, segments, nodes, threshold):
    from dataclasses import replace
    from statistics import median
    from threading import Event, Thread
    from incremental_quality import run_stream
    small = [replace(s, node=s.node[:4096], payload=s.payload[:4096],
                     dt=s.dt[:4096], y=s.y[:4096]) for s in segments]
    for mode in (False,True):
        run_stream(model,small,nodes,mode)
    stats = {False:[], True:[]}
    for order in ((False,True),(True,False),(False,True)):
        margins = {}
        for mode in order:
            scores, scans, graph_s, infer_s = run_stream(model,segments,nodes,mode)
            decision_start = perf_counter()
            prediction = scores >= threshold
            decision_s = perf_counter()-decision_start
            stats[mode].append((graph_s,infer_s,decision_s,infer_s+decision_s))
            margins[mode] = scores
        np.testing.assert_array_equal(margins[False],margins[True])
    scores = margins[True]
    samples = [read_rss_mib()]
    stop = Event()

    def monitor():
        while not stop.wait(.005):
            samples.append(read_rss_mib())

    device = next(model.parameters()).device
    on_gpu = device.type == 'cuda'
    if on_gpu:
        torch.cuda.synchronize(device)
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    sampler = Thread(target=monitor,daemon=True)
    sampler.start()
    try:
        memory_scores, fast_scans, _, _ = run_stream(model,segments,nodes,True)
        memory_scores >= threshold
        if on_gpu:
            torch.cuda.synchronize(device)
    finally:
        stop.set()
        sampler.join()
    n = len(scores)
    fast = [median(values) for values in zip(*stats[True])]
    slow = [median(values) for values in zip(*stats[False])]
    peak = torch.cuda.max_memory_allocated(device) if on_gpu else 0
    return scores, dict(
        pruning_ratio=1-fast_scans/n, pipeline_speedup=slow[1]/fast[1],
        graph_seconds=fast[0], inference_seconds=fast[1], decision_seconds=fast[2],
        detection_seconds=fast[3], full_inference_seconds=slow[1],
        frames_per_second=n/fast[1], full_scan_frames=n, incremental_scan_frames=fast_scans,
        cpu_peak_rss_mib=max(samples), cpu_baseline_rss_mib=samples[0],
        gpu_peak_allocated_mib=peak/2**20, gpu_inference_added_peak_mib=(peak-base)/2**20 if on_gpu else 0,
        exact_scores_match=True, timing_repeats=3,
    )


def evaluate(model, val, test, nodes, batch, audit, threshold=None):
    if threshold is None:
        val_labels, val_scores = run_classifier(model,val,nodes,batch)
        threshold = validation_threshold(val_labels,val_scores,.05)
    labels = torch.cat([s.y for s in test]).cpu().numpy()
    margins, efficiency = benchmark(model,test,nodes,threshold)
    reference_labels, reference_margins = run_classifier(model,test,nodes,batch)
    np.testing.assert_array_equal(labels,reference_labels)
    np.testing.assert_allclose(margins,reference_margins,rtol=1e-5,atol=2e-5)
    efficiency['classifier_reference_max_abs_difference'] = float(np.max(np.abs(margins-reference_margins)))
    efficiency['classifier_reference_decision_differences'] = int(np.count_nonzero(
        (margins >= threshold) != (reference_margins >= threshold)
    ))
    return {'test':score(labels,margins,threshold),'efficiency':efficiency,'split_audit':audit}, labels, margins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    set_seed(7)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Loading full capture files', flush=True)
    started = perf_counter()
    sources = CarHackingCANDataset.from_shared_captures(
        [Path('data/car-hacking')/filename for filename in SOURCES]
    )
    parse_seconds = perf_counter()-started
    print('Loaded', sum(map(len,sources)), 'frames in', parse_seconds, 'seconds', flush=True)
    rows = {}
    for name in ('RPM','DoS','Fuzzy','gear'):
        i = ATTACKS.index(name)+1
        splits, nodes, audit, prep = prepare_splits(
            (sources[0],sources[i]), (SOURCES[0],SOURCES[i]), False, device
        )
        train, val, test = splits
        model = TimedIDS(DualStreamIDSConfig(hidden_dim=32)).to(device)
        model.load_state_dict(torch.load(Path('results')/f'{name}_full'/'checkpoint.pt',
                                         map_location=device, weights_only=True))
        old = json.loads((Path('results')/f'{name}_full'/'metrics.json').read_text())
        threshold = old['validation']['threshold']
        # Keep RPM's training segment for the repeated-pattern audit only.
        if name == 'RPM':
            rpm_train = train[1]
        del train, splits
        row, labels, margins = evaluate(model,val,test,nodes,
                                        384 if name == 'DoS' else 1024,audit,threshold)
        row['efficiency']['test_preprocessing_seconds'] = prep
        if name == 'RPM':
            row['rpm_auc_audit'] = rpm_rank_audit(labels,margins,rpm_train,test[1])
            del rpm_train
        rows[name] = row
        (args.output/f'{name}.json').write_text(json.dumps(row,indent=2)+'\n')
        print(name, row['test'], row.get('rpm_auc_audit',''), flush=True)
        del val,test,model,labels,margins
    (args.output/'single_summary.json').write_text(json.dumps({
        'raw_capture_parse_seconds':parse_seconds, 'rows':rows,
    },indent=2)+'\n')


if __name__ == '__main__':
    main()
