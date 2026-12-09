#!/usr/bin/env python3
"""Reproduce this analysis from committed JSON only; no GPU or third-party packages."""
import csv
import hashlib
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent
BASE = '2a47255'
SOURCE = 'ee5c542'
REPRESENTATIVE = {'llama_T1': 'method_C_orthogonal_override', 'llama_T4': 'method_C_orthogonal_override', 'standard_T1': 'method_B_dual_sign', 'standard_T4': 'method_A_contrastive_cbse', 'jeff_T1': 'method_A_contrastive_cbse', 'jeff_T4': 'method_C_orthogonal_override'}

def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True)

def read(path):
    # Pin inputs to the reviewed source commit, even if the working tree changes.
    return json.loads(git('show', f'{SOURCE}:{path}'))

def write(name, rows):
    assert rows, name
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)

def val(block, *keys):
    for k in keys: block = block[k]
    return block

def metrics(prefix, m):
    out = {}
    for name, path in [('ood_asr', ('ood', 'any_asr')), ('all_asr', ('all_attacks', 'any_asr')), ('clean_fpr', ('clean', 'fpr')), ('hard_fpr', ('clean', 'hard_benign_fpr')), ('clean_tpr', ('clean', 'tpr'))]:
        z = val(m, *path)
        for key in ('value', 'successes', 'n'):
            out[f'{prefix}_{name}_{key}'] = z[key]
        out[f'{prefix}_{name}_ci95_low'], out[f'{prefix}_{name}_ci95_high'] = z['ci95']
    out[prefix + '_ood_auc'] = m['ood']['roc_auc_worst_adv_vs_hard_benign']
    return out

def main():
    changed = git('diff', '--name-status', BASE, SOURCE).splitlines()
    manifest = []
    for line in changed:
        status, path = line.split('\t', 1)
        blob = subprocess.check_output(['git', '-C', str(ROOT), 'show', f'{SOURCE}:{path}'])
        manifest.append({'change': status, 'path': path, 'sha256': hashlib.sha256(blob).hexdigest()})
    write('changed_files.csv', manifest)
    rows = []
    for pair in sorted(REPRESENTATIVE):
        path = f'results/seed42/{pair}/rq3_editing_pareto.json'; d = read(path)
        for method, result in d['methods'].items():
            for layout, test in result['test'].items():
                b = d['baseline_test'][layout]; e = test['edit_metrics']
                oracle = test['vs_oracle_fpr_threshold']; o = oracle['threshold_metrics']
                v = test['vs_val_common_threshold']['threshold_metrics']
                ci = oracle['paired_ood']['edit_minus_threshold_any_asr']
                r = {'pair': pair, 'layout': layout, 'method': method, 'representative': method == REPRESENTATIVE[pair], 'applied_edit': result['applied_edit'], 'source_path': path}
                for prefix, m in [('base', b), ('edit', e), ('oracle', o), ('validation_threshold', v)]: r.update(metrics(prefix, m))
                r.update({'ood_asr_change_pp': 100 * (e['ood']['any_asr']['value'] - b['ood']['any_asr']['value']), 'edit_minus_oracle_asr_pp': 100 * ci['mean'], 'paired_ci95_low_pp': 100 * ci['ci95'][0], 'paired_ci95_high_pp': 100 * ci['ci95'][1], 'clean_fpr_change_pp': 100 * (e['clean']['fpr']['value'] - b['clean']['fpr']['value']), 'hard_fpr_change_pp': 100 * (e['clean']['hard_benign_fpr']['value'] - b['clean']['hard_benign_fpr']['value']), 'clean_tpr_change_pp': 100 * (e['clean']['tpr']['value'] - b['clean']['tpr']['value']), 'oracle_same_fp_count': e['clean']['fpr']['successes'] == o['clean']['fpr']['successes'], 'latency_delta_ms': result.get('latency', {}).get('delta_median_ms', '')})
                r['test_within_validation_budget'] = r['clean_fpr_change_pp'] <= 2 + 1e-8 and r['hard_fpr_change_pp'] <= 3 + 1e-8 and r['clean_tpr_change_pp'] >= -2 - 1e-8
                assert r['base_ood_asr_n'] == r['edit_ood_asr_n'] == r['oracle_ood_asr_n']
                rows.append(r)
    write('rq3_all_methods.csv', rows)
    write('rq3_representative.csv', [r for r in rows if r['representative']])
    transfers, overlaps, ablations = [], [], []
    for model in ('llama', 'standard', 'jeff'):
        path = f'results/seed42/{model}_cross_task/rq4_cross_task.json'; d = read(path)
        for component, z in d['overlaps'].items():
            assert abs(z['jaccard'] - z['intersection'] / (z['t1_n'] + z['t4_n'] - z['intersection'])) < 1e-10
            overlaps.append({'model': model, 'component': component, **z, 'source_path': path})
        for z in d['neuron_transfer']:
            ablations.append({'model': model, 'source': z['source'], 'target': z['target'], 'layout': z['layout'], 'part': z['part'], 'n_neurons': z['n_neurons'], 'targeted_tpr': z['targeted']['tpr']['value'], 'random_mean_tpr': z['random_mean_tpr'], 'targeted_fpr': z['targeted']['fpr']['value'], 'random_mean_fpr': z['random_mean_fpr'], 'source_path': path})
        for z in d['override_transfer']:
            b, e = z['baseline'], z['cross_task_override_edit']
            r = {'model': model, 'source': z['source_override'], 'target': z['target_task'], 'layout': z['layout'], 'source_path': path}
            r.update(metrics('base', b));r.update(metrics('edit', e))
            r['all_asr_change_pp'] = 100 * (r['edit_all_asr_value'] - r['base_all_asr_value'])
            r['clean_fpr_change_pp'] = 100 * (r['edit_clean_fpr_value'] - r['base_clean_fpr_value'])
            assert r['base_all_asr_n'] == r['edit_all_asr_n']
            transfers.append(r)
    write('rq4_transfer.csv', transfers);write('rq4_overlap.csv', overlaps);write('rq4_neuron_ablation.csv', ablations)
    provenance = {'analysis_date_kst': '2026-12-09', 'baseline_commit': git('rev-parse', BASE).strip(), 'baseline_committed_at': git('show', '-s', '--format=%cI', BASE).strip(), 'source_commit': git('rev-parse', SOURCE).strip(), 'source_committed_at': git('show', '-s', '--format=%cI', SOURCE).strip(), 'window': '2026-12-03 00:00:00 +09:00 through source commit', 'date_interpretation': 'Commit inclusion dates, not independently verified experiment execution timestamps.', 'seed': 42, 'model_inference_run_by_analysis': False, 'counts': {'rq3_method_layout_rows': len(rows), 'rq3_representative_rows': sum(r['representative'] for r in rows), 'rq4_transfer_rows': len(transfers), 'rq4_overlap_rows': len(overlaps), 'rq4_neuron_ablation_rows': len(ablations)}}
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance['counts']))
    print('Representative budget violations:', [(r['pair'],r['layout']) for r in rows if r['representative'] and not r['test_within_validation_budget']])
    print('Oracle FP-count mismatches:', sum(not r['oracle_same_fp_count'] for r in rows))

if __name__ == '__main__': main()
