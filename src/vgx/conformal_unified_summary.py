"""Summaries of conformal_unified runs: per condition arrays over replications, means and paired comparisons.

  python -m vgx.conformal_unified_summary RESULTS_DIR [OUT_CSV]
"""
from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

KEYS = ('ds', 'gen', 'risk', 'alpha', 'budget', 'method', 'rule')
FIELDS = ('rel', 'risk', 'cost_pool', 'cost_test', 'zero')


def result_files(res_dir):
    """Per-pair result files: NAME.json, or NAME.json.gz where only the compressed copy exists (as in the repository)."""
    d = Path(res_dir)
    plain = {f.name: f for f in d.glob('*_*.json')}
    gz = {f.name[:-3]: f for f in d.glob('*_*.json.gz')}
    return [plain.get(k) or gz[k] for k in sorted(set(plain) | set(gz))]


def load_json(f):
    f = Path(f)
    return json.loads(gzip.decompress(f.read_bytes()) if f.suffix == '.gz' else f.read_text())


def collect(res_dir):
    """{key: {field: array over replications (rep order)}} plus per (ds, gen) facts."""
    acc = defaultdict(lambda: defaultdict(list))
    facts = {}
    for f in result_files(res_dir):
        j = load_json(f)
        for r in sorted(j['res'], key=lambda r: r['rep']):
            fk = (r['ds'], r['gen'])
            fx = facts.setdefault(fk, {'n': [], 'n_wrong_cal': [], 'n_wrong_test': [], 'ctwo_over_cref': [], 'cref': []})
            fx['n'].append(r['n']); fx['n_wrong_cal'].append(r['n_wrong_cal']); fx['n_wrong_test'].append(r['n_wrong_test'])
            fx['ctwo_over_cref'].append(r['ctwo']/r['cref']); fx['cref'].append(r['cref'])
            for x in r['rows']:
                k = (r['ds'], r['gen'], x['risk'], x['alpha'], x['budget'], x['method'], x['rule'])
                a = acc[k]
                a['rel'].append(x['rel'])
                a['risk'].append(x['fdp'] if x['risk'] == 'fdr' else (x['fpr'] if x['fpr'] is not None else 0.0))
                a['cost_pool'].append(x['cost_pool']/x['B'] if x['B'] > 0 else 0.0)
                a['cost_test'].append(x['cost_test']/x['B'] if x['B'] > 0 else 0.0)
                a['zero'].append(float(x['zero']))
    return {k: {f: np.asarray(v[f], float) for f in FIELDS} for k, v in acc.items()}, facts


def se(x):
    return float(x.std(ddof=1)/np.sqrt(len(x))) if len(x) > 1 else 0.0


def cell(a, alpha):
    return {'n': len(a['rel']), 'risk_mean': float(a['risk'].mean()), 'risk_se': se(a['risk']),
            'over_runs': float((a['risk'] > alpha+1e-12).mean()), 'rel_mean': float(a['rel'].mean()), 'rel_se': se(a['rel']),
            'zero_share': float(a['zero'].mean()), 'cost_pool_over_B': float(a['cost_pool'].mean()),
            'cost_test_over_B': float(a['cost_test'].mean()), 'test_over_budget_runs': float((a['cost_test'] > 1+1e-9).mean())}


def overrun(a, alpha):
    """Mean realized risk above alpha by more than two standard errors."""
    return a['risk'].mean() > alpha+2*se(a['risk'])


def paired(acc, k_a, k_b):
    """Mean difference in release share over the same replications and its 95% normal interval."""
    if k_a not in acc or k_b not in acc:
        return None
    d = acc[k_a]['rel']-acc[k_b]['rel']
    m = float(d.mean()); s = se(d)
    return m, m-1.96*s, m+1.96*s


def main(argv=None):
    argv = argv or sys.argv[1:]
    acc, _ = collect(argv[0])
    outp = Path(argv[1]) if len(argv) > 1 else Path(argv[0])/'summary.csv'
    rows = [dict(zip(KEYS, k), **cell(a, k[3])) for k, a in sorted(acc.items(), key=lambda kv: tuple(str(x) for x in kv[0]))]
    with open(outp, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    print('wrote', outp, len(rows), 'cells')


if __name__ == '__main__':
    main()
