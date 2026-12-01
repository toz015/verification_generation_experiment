"""Summary table of all runs: results/summary.csv, one row per dataset x method x Generator (or 'all') x alpha.
risk = FDR (mean over replications of the error rate among certified) on GPQA and Quantum Katas,
       FPR (certified incorrect / incorrect, pooled over replications) on MATH-500.
'all' averages the three Generators; its standard errors combine theirs."""
import os, json, csv, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), 'reports', 'conformal_certification_20261130')
DS = {'gpqa': 'fdr', 'qk': 'fdr', 'math': 'fpr'}
GENS = ['gptoss', 'sonnet55', 'qwen3']
METHODS = ['offline', 'online', 'at', 'weaver', 'ssv']
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25]


def load(ds):
    A, B = collections.defaultdict(list), None
    for f in (f'ours_{ds}.json', f'baselines_{ds}.json'):
        D = json.load(open(os.path.join(OUT, f)))
        B = D['B']
        for r in D['res']:
            for row in r['rows']:
                A[(row['method'], r['g'], row['alpha'])].append(row)
    return A, B


def per_gen(rows, risk, B):
    rel = np.array([x['rel'] for x in rows]); cost = np.array([x['cost'] for x in rows]) / B
    if risk == 'fdr':
        v = np.array([x['fdp'] for x in rows]); m, se, sd = v.mean(), v.std(ddof=1) / np.sqrt(len(v)), v.std(ddof=1)
    else:
        X = np.array([x['fp'] for x in rows], float); N = np.array([x['neg'] for x in rows], float)
        m = X.sum() / N.sum(); se = np.sqrt(np.sum((X - m * N) ** 2)) / N.sum()
        per = X[N > 0] / N[N > 0]; sd = per.std(ddof=1)
    return dict(risk=m, risk_se=se, risk_sd=sd, cert=rel.mean(), cert_se=rel.std(ddof=1) / np.sqrt(len(rel)),
                cost_over_B=cost.mean(), n=len(rows))


out = []
for ds, risk in DS.items():
    A, B = load(ds)
    for meth in METHODS:
        for a in ALPHAS:
            gs = {g: per_gen(A[(meth, g, a)], risk, B) for g in GENS}
            for g in GENS:
                out.append(dict(dataset=ds, risk_type=risk, method=meth, generator=g, alpha=a, **gs[g]))
            avg = {k: np.mean([gs[g][k] for g in GENS]) for k in ('risk', 'cert', 'cost_over_B', 'risk_sd')}
            out.append(dict(dataset=ds, risk_type=risk, method=meth, generator='all', alpha=a,
                            risk=avg['risk'], risk_se=np.sqrt(sum(gs[g]['risk_se'] ** 2 for g in GENS)) / 3,
                            risk_sd=avg['risk_sd'], cert=avg['cert'],
                            cert_se=np.sqrt(sum(gs[g]['cert_se'] ** 2 for g in GENS)) / 3,
                            cost_over_B=avg['cost_over_B'], n=sum(gs[g]['n'] for g in GENS)))
with open(os.path.join(OUT, 'summary.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator='\n')
    w.writeheader()
    for r in out:
        w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
print('wrote', len(out), 'rows')
