"""Re-run two replications per dataset with the current code and compare every number with the saved results.
Usage: RISK=fdr python checks/reproduce_check.py gpqa   (RISK=fpr for math)"""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import run_ours as R, run_baselines as RB
ds = sys.argv[1]
data = R.load(ds); allC = np.concatenate([data[g]['C'][data[g]['valid']] for g in R.GENS]); o = np.argsort(allC.mean(0))
for g in R.GENS: data[g]['S'] = data[g]['S'][..., o]; data[g]['C'] = data[g]['C'][..., o]
c = allC.mean(0)[o]; B = c[0] + c[1]
F = json.load(open(os.path.join(os.path.dirname(ROOT), 'reports', 'conformal_certification_20261130', f'ours_{ds}.json'))); FB = json.load(open(os.path.join(os.path.dirname(ROOT), 'reports', 'conformal_certification_20261130', f'baselines_{ds}.json')))
maxdiff = 0; n = 0
for gi, g, r in [(0, 'gptoss', 0), (2, 'qwen3', 7)]:
    seed = 9_000_000 + 100_000 * gi + r
    for new, ref in [(R.run_rep((g, data[g], seed, B, c, 0.05)), [x for x in F['res'] if x['seed'] == seed][0]),
                     (RB.run_rep((g, data[g], seed, B, c)), [x for x in FB['res'] if x['seed'] == seed][0])]:
        for a, b in zip(new['rows'], ref['rows']):
            assert a['method'] == b['method'] and a['alpha'] == b['alpha']
            for k in ('fdp', 'rel', 'cost', 'fp', 'neg'):
                if k in b and b[k] is not None:
                    maxdiff = max(maxdiff, abs(a[k] - b[k])); n += 1
print(ds, 'compared', n, 'values; max abs difference', maxdiff)
