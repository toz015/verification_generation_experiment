"""AT (selective auditing's threshold update) as a baseline on the unified splits, cache only.

AT uses only the generator's raw self-reported confidence C and asks no verifier, so its cost is 0 at every budget.
  A (its own rule): the paper's threshold update, eq. (1)-(2), run over Fit for the 40 (alpha_at, eta) configurations
    x 20 seeds of the earlier offline comparison (vgx.offline_frozen; gamma_fit = 0.1, tau_1 = 0.5), then frozen; the
    candidate threshold with the most Cal releases whose Cal risk point estimate meets alpha is applied to Test
    (release iff C >= tau). No guarantee.
  B (conformal): conformal p-values + BH (FDR) or the class-conditional rule (FPR) on the score C, the same rule as
    every other method.
Splits, alphas and budget labels are those of vgx.conformal_unified (same seeds, same redraws), so rows pair with it.

  python -m vgx.conformal_unified_at run OUT_DIR [--reps 200] [--workers 7]
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import vgx.conformal_unified as U
import vgx.offline_frozen as F
import vgx.offline_multirisk as OM

NSEEDS = 20


def at_taus(conf, err, seed0):
    cands = F.at_candidates()
    alpha = np.array([a for a, _ in cands]); eta = np.array([e for _, e in cands])
    return np.concatenate([F.at_fit(conf, err, alpha, eta, F.SETTINGS['gamma_fit'], seed0+s)[0] for s in range(NSEEDS)])


def pick_tau(taus, s_cal, y_cal, alpha, risk):
    """Most Cal releases among candidates whose Cal risk point estimate meets alpha (ties: the larger threshold)."""
    best, best_rel = None, -1
    n_wrong = int((y_cal == 0).sum())
    for t in np.unique(taus)[::-1]:
        a = s_cal >= t
        rel = int(a.sum()); wrong = int((a & (y_cal == 0)).sum())
        r = (wrong/rel if rel else 0.0) if risk == 'fdr' else (wrong/n_wrong if n_wrong else 0.0)
        if r <= alpha+1e-12 and rel > best_rel:
            best, best_rel = float(t), rel
    return best


def run_rep(args):
    ds, gen, rep, raw_rows, groups = args
    fit, cal, test, resplits = U.split_rep(ds, gen, rep, raw_rows, groups)
    rows, _ = OM.fold_rows(raw_rows, list(fit), 'calibrated')
    P = U.Pool_(rows, raw_rows, fit, cal, test)
    s = np.where(P.valid, P.raw, U.FAIL)
    sc, st = s[:P.ncal], s[P.ncal:]
    yc, yt = P.y[:P.ncal], P.y[P.ncal:]
    fv = [i for i in fit if raw_rows[i]['valid']]
    conf = np.array([raw_rows[i]['prior'] for i in fv], float)
    err = 1-np.array([int(raw_rows[i]['outcome']) for i in fv])
    taus = at_taus(conf, err, U.SEED0+31+rep)
    zero = np.zeros(len(s))
    out = []
    alphas = {'fdr': U.ALPHAS_MATH_FDR if ds == 'math500' else U.ALPHAS['fdr'], 'fpr': U.ALPHAS['fpr']}
    for risk in ('fdr', 'fpr'):
        for alpha in alphas[risk]:
            t = pick_tau(taus, sc, yc, alpha, risk)
            a_point = (st >= t) & (st > U.FAIL) if t is not None else np.zeros(len(st), bool)
            a_conf = U.certify('conformal', risk, sc, yc, st, alpha)
            for bname, budget in P.budgets():
                for rule, a in (('point', a_point), ('conformal', a_conf)):
                    m = U.metrics(a, yt, zero[P.ncal:], zero, budget)
                    out.append(dict(method='AT', rule=rule, risk=risk, alpha=alpha, budget=bname, **m))
    return {'ds': ds, 'gen': gen, 'rep': rep, 'n': [len(fit), len(cal), len(test)], 'n_wrong_cal': int((1-yc).sum()),
            'n_wrong_test': int((1-yt).sum()), 'cref': P.cref, 'ctwo': P.ctwo, 'resplits': resplits, 'rows': out}


def run(out_dir, reps=200, workers=7):
    OM.block_network()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for ds in U.DATASETS:
        data, groups = U.load(ds)
        for gen in U.GENS:
            t0 = time.time()
            with Pool(workers) as p:
                res = p.map(run_rep, [(ds, gen, r, data[gen], groups) for r in range(reps)], chunksize=4)
            (out_dir/f'{ds}_{gen}.json').write_text(json.dumps({'ds': ds, 'gen': gen, 'methods': ['AT'], 'reps': reps,
                                                                'nseeds': NSEEDS, 'git_head': OM.git_head(), 'res': res}))
            print(ds, gen, 'done', round(time.time()-t0, 1), 's', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('out')
    ap.add_argument('--reps', type=int, default=200)
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args(argv)
    run(a.out, a.reps, a.workers)


if __name__ == '__main__':
    main()
