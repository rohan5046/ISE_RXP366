import os
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon

from br_classification import run as run_baseline
from experiment import run as run_proposed

projects = ['tensorflow', 'pytorch', 'keras', 'incubator-mxnet', 'caffe']
REPEAT = 30
TEST_SIZE = 0.2

all_summary = []

for project in projects:

    print(f'\n===== {project} =====')

    path = os.path.join(os.path.dirname(__file__), 'datasets', f'{project}.csv')
    data = pd.read_csv(path)

    bl_precisions, bl_recalls, bl_f1_scores = run_baseline(data, repeat=REPEAT, test_size=TEST_SIZE)
    pr_precisions, pr_recalls, pr_f1_scores = run_proposed(data, repeat=REPEAT, test_size=TEST_SIZE)

    bl_avg_p  = np.mean(bl_precisions)
    bl_avg_r  = np.mean(bl_recalls)
    bl_avg_f1 = np.mean(bl_f1_scores)

    pr_avg_p  = np.mean(pr_precisions)
    pr_avg_r  = np.mean(pr_recalls)
    pr_avg_f1 = np.mean(pr_f1_scores)

    try:
        _, p_val = wilcoxon(pr_f1_scores, bl_f1_scores)
    except ValueError:
        p_val = float('nan')

    print(f'Baseline (GaussianNB)  -> Precision: {bl_avg_p:.4f}  Recall: {bl_avg_r:.4f}  F1: {bl_avg_f1:.4f}')
    print(f'Proposed (LinearSVC)   -> Precision: {pr_avg_p:.4f}  Recall: {pr_avg_r:.4f}  F1: {pr_avg_f1:.4f}')
    print(f'Wilcoxon p-value (F1): {p_val:.2e}')

    all_summary.append({
        'project': project, 'model': 'baseline_GaussianNB',
        'precision': bl_avg_p, 'recall': bl_avg_r, 'f1': bl_avg_f1, 'p_value': ''
    })
    all_summary.append({
        'project': project, 'model': 'proposed_LinearSVC',
        'precision': pr_avg_p, 'recall': pr_avg_r, 'f1': pr_avg_f1, 'p_value': p_val
    })

out_path = os.path.join(os.path.dirname(__file__), 'comparison_results.csv')
pd.DataFrame(all_summary).to_csv(out_path, index=False)
print(f'\nComparison results saved to: {out_path}')
