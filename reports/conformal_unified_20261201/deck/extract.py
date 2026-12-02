"""Numbers for the deck, from the cached unified results (no model calls). Writes data.json next to this file.

  PYTHONPATH=src python reports/conformal_unified_20261201/deck/extract.py
"""
import json
from pathlib import Path

import numpy as np

import vgx.conformal_unified_summary as S
import vgx.conformal_unified_report as R
from vgx.conformal_unified_summary import collect, overrun, paired

RES = Path('results/conformal_unified_20261201')
AT = Path('results/conformal_unified_at_20261201')
ABL = Path('results/conformal_unified_ablation_20261201')
METHODS = ['Ours-VOI', 'All-5', 'Weaver', 'AT', 'SSV', 'Fixed-1', 'Fixed-3']
LOW, HIGH = R.LOW, R.HIGH

acc, facts = collect(RES)
acc.update(collect(AT)[0])
reps = S.load_json(S.result_files(RES)[0])['reps']

cells = {}
for k, a in acc.items():
    if k[5] in METHODS:
        cells['|'.join(map(str, k))] = [round(float(a['rel'].mean()), 4), round(float(a['risk'].mean()), 4), round(float(a['cost_test'].mean()), 4)]


def counts(o, ro, b, rb, risk, ds_only=None):
    out = {}
    for lab, buds in (('low', LOW), ('high', HIGH)):
        w = l_ = n = 0
        for ds, _ in R.DS:
            if ds_only and ds != ds_only:
                continue
            for g, _ in R.GEN:
                r = R.mean_diff(acc, ds, g, o, b, buds, ro, rb, risk)
                if r:
                    w += r[1]; l_ += r[2]; n += r[3]
        out[lab] = [w, l_, n]
    return out


cmp = {}
for risk in ('fdr', 'fpr'):
    c = {}
    for b in ('All-5', 'Weaver', 'AT', 'Fixed-1', 'Fixed-3'):
        c[b] = {'all': counts('Ours-VOI', 'conformal', b, 'conformal', risk), **{ds: counts('Ours-VOI', 'conformal', b, 'conformal', risk, ds) for ds, _ in R.DS}}
    c['SSV-point'] = {'all': counts('Ours-VOI', 'point', 'SSV', 'point', risk), **{ds: counts('Ours-VOI', 'point', 'SSV', 'point', risk, ds) for ds, _ in R.DS}}
    c['SSV-conf'] = {'all': counts('Ours-VOI', 'conformal', 'SSV', 'point', risk), **{ds: counts('Ours-VOI', 'conformal', 'SSV', 'point', risk, ds) for ds, _ in R.DS}}
    cmp[risk] = c

bud = {}
for risk in ('fdr', 'fpr'):
    bud[risk] = {}
    for bname in ('All-5', 'Weaver', 'AT', 'Fixed-1', 'SSV'):
        ro, rb = ('conformal', 'point') if bname == 'SSV' else ('conformal', 'conformal')
        bud[risk][bname] = {}
        for b in R.BUD:
            w = l_ = n = 0
            for ds, _ in R.DS:
                for g, _ in R.GEN:
                    r = R.mean_diff(acc, ds, g, 'Ours-VOI', bname, (b,), ro, rb, risk)
                    if r:
                        w += r[1]; l_ += r[2]; n += r[3]
            bud[risk][bname][b] = [w, l_, n]

over = {}
for risk in ('fdr', 'fpr'):
    over[risk] = {}
    for m in ['Ours-VOI', 'All-5', 'Weaver', 'AT', 'SSV']:
        o = {}
        for rule in ('point', 'conformal'):
            ks = [k for k in acc if k[2] == risk and k[5] == m and k[6] == rule]
            if ks:
                o[rule] = [int(sum(overrun(acc[k], k[3]) for k in ks)), len(ks), float(np.mean([(acc[k]['risk'] > k[3]+1e-12).mean() for k in ks]))]
        over[risk][m] = o

gcost = {}
for m in ['Ours-VOI', 'All-5', 'Weaver', 'AT']:
    gcost[m] = {}
    for ds, _ in R.DS:
        v = {}
        for rule in ('point', 'conformal'):
            ks = [k for k in acc if k[0] == ds and k[2] == 'fdr' and k[5] == m and k[6] == rule and k[3] in R.MAIN_ALPHA[ds]]
            v[rule] = float(np.mean([acc[k]['rel'].mean() for k in ks]))
        gcost[m][ds] = v

vf = R.verifier_facts(RES)
fixed = []
for ds, dname in R.DS:
    for g, gname in R.GEN:
        f = vf[(ds, g)]
        order = sorted(f['v'], key=lambda v: f['v'][v][1])
        best = max(f['v'], key=lambda v: f['v'][v][0])
        second = max((v for v in f['v'] if v != best), key=lambda v: f['v'][v][0])
        pos = order.index(best)
        reach = sum(f['v'][v][1] for v in order[:pos+1])
        top, ntop = f['pick'].most_common(1)[0]
        row = {'label': f'{dname} · {gname}', 'best': [R.VNAME[best], f['v'][best][0]], 'second': [R.VNAME[second], f['v'][second][0]],
               'pos': pos+1, 'reach': reach/f['v'][best][1], 'pick': [R.VNAME[top], ntop, sum(f['pick'].values())]}
        for b in ('Fixed-1', 'Fixed-3'):
            for lab, buds in (('low', LOW), ('high', HIGH)):
                r = R.mean_diff(acc, ds, g, 'Ours-VOI', b, buds)
                row[f'{b}|{lab}'] = [r[0], r[1], r[2]]
        fixed.append(row)
verifiers = {f'{ds}|{g}': {R.VNAME[v]: [round(a, 3), round(c*1e4, 2)] for v, (a, c) in vf[(ds, g)]['v'].items()} for ds, _ in R.DS for g, _ in R.GEN}

fx = []
for ds, dname in R.DS:
    for g, gname in R.GEN:
        f = facts[(ds, g)]
        n = np.array(f['n']).mean(0)
        fx.append([f'{dname} · {gname}', [round(x) for x in n], float(np.mean(f['n_wrong_cal'])), float(np.mean(f['n_wrong_test'])),
                   float(np.mean(f['cref'])*1e4), float(np.mean(f['ctwo_over_cref']))])

abl = []
names = {'indep': 'verifier 当作独立', 'raw_prior': '先验用原始 U', 'v3': '只用草稿的 3 个 verifier', 'cal25': '校准集只留 25%', 'cal50': '校准集只留 50%'}
for d in ('indep', 'raw_prior', 'v3', 'cal25', 'cal50'):
    a2, _ = collect(ABL/d)
    row = [names[d]]
    for ds, _ in R.DS[:2]:
        for buds in (('0.1', '0.25'), ('0.5', '1')):
            v = [R.mean_over_gens(a2, ds, 'fdr', al, b, 'Ours-VOI', 'conformal') for al in (0.05, 0.1) for b in buds]
            base = [R.mean_over_gens(acc, ds, 'fdr', al, b, 'Ours-VOI', 'conformal') for al in (0.05, 0.1) for b in buds]
            row.append([float(np.mean([x for x in v if x is not None])), float(np.mean([x for x in base if x is not None]))])
    abl.append(row)

out = {'reps': reps, 'alphas': {'fdr': list(R.ALPHAS['fdr']), 'fdr_math': list(R.ALPHAS_MATH_FDR), 'fpr': list(R.ALPHAS['fpr'])},
       'budgets': list(R.BUD), 'ds': [list(x) for x in R.DS], 'gen': [list(x) for x in R.GEN], 'cells': cells, 'cmp': cmp, 'bud': bud,
       'over': over, 'gcost': gcost, 'fixed': fixed, 'verifiers': verifiers, 'facts': fx, 'abl': abl}
Path(__file__).with_name('data.json').write_text(json.dumps(out))
print('cells', len(cells))
print(json.dumps(cmp['fdr']['AT']['all']), json.dumps(cmp['fdr']['SSV-conf']['all']))
