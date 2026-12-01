"""Add imbalance-aware and low-FPR metrics to the fixed low-rate evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from rerun_quality import ATTACKS, score
from timing_stress import Replay, open_model, reference_parts, test_stream
from unified_quality import load_captures


def adjusted_precision(recall, fpr, attack_fraction):
    true_alarm_rate = attack_fraction * recall
    false_alarm_rate = (1 - attack_fraction) * fpr
    alarms = true_alarm_rate + false_alarm_rate
    return true_alarm_rate / alarms if alarms else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    original_dir = Path('results/extended_metrics')
    original = json.loads((original_dir/'summary.json').read_text())['rows']
    low_rate = json.loads(Path('results/low_rate_complete/summary.json').read_text())
    checkpoints = {name:Path('results')/f'{name}_full'/'checkpoint.pt' for name in ATTACKS}
    checkpoints['Car-Hacking unified'] = original_dir/'checkpoint.pt'
    sources = load_captures(original_dir/'capture_arrays.pt')
    reports = {}
    for name, checkpoint in checkpoints.items():
        parts, remap, nodes = reference_parts(original[name], sources)
        replay = Replay(open_model(checkpoint, device), nodes, device)
        labels, margins, _, _ = test_stream(
            replay, parts, remap, low_rate['batch_size'], seed=low_rate['seed']
        )
        low_case = low_rate['cases'][name]
        prior = low_case['metrics']
        threshold = prior['threshold']
        metrics = score(labels,margins,threshold)
        for key in ('frames','tp','fp','tn','fn'):
            assert metrics[key]==prior[key], (name,key)
        assert np.isclose(metrics['auroc'],prior['auroc'],rtol=0,atol=1e-11)
        metrics['balanced_accuracy'] = float(balanced_accuracy_score(labels,margins>=threshold))
        metrics['standardized_partial_auc_fpr_0_001'] = float(roc_auc_score(labels,margins,max_fpr=.001))
        metrics['attack_fraction_test'] = (metrics['tp']+metrics['fn'])/len(labels)
        for fraction,key in ((.01,'estimated_precision_at_attack_fraction_0_01'),(.001,'estimated_precision_at_attack_fraction_0_001')):
            metrics[key] = adjusted_precision(metrics['recall'],metrics['fpr'],fraction)
        reports[name] = {'accuracy_metrics':metrics,'efficiency':low_case['efficiency']}
        print(name, {k:metrics[k] for k in (
            'balanced_accuracy','standardized_partial_auc_fpr_0_001',
            'estimated_precision_at_attack_fraction_0_01','attack_fraction_test'
        )},flush=True)
    result = {k:low_rate[k] for k in ('seed','attack_keep_probability','batch_size','repeats')}
    result['cases'] = reports
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
