"""Baselines on the same splits as run_two.py (same seeds): AT-Frozen (Gibbs, Tibshirani, Han, Zrnic),
Weaver (binned EM label model over the same three Verifiers), SSV-Frozen (Kiyani et al.; weak = cheapest
Verifier, strong = better Fit AUROC of the other two). Rules are fit on Fit; the working point is chosen on
Cal by the collaborators' validation rule (max certified s.t. sum_cal a(e - alpha) <= 0 and mean cost <= B);
rules that cost more than B are mixed with certify-all / certify-none (expected decisions).
All methods are charged the same per-call costs as run_two.py.

Usage: RISK=fdr python run_baselines.py {gpqa|qk} OUT.json REPS [WORKERS]
       RISK=fpr python run_baselines.py math     OUT.json REPS [WORKERS]
"""
import sys, json, time
import numpy as np
from multiprocessing import Pool
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (at_fit, weaver_binned_posterior, SSVRunner, mix, select, auroc, iso_fit, evaluate,
                                AT_ALPHA, AT_ETA, AT_GAMMA, SSV_ALPHA, SSV_BETA, EQ5)
from run_ours import load, GENS, TRIPLE, ALPHAS, FRAC
RISK = os.environ.get('RISK', 'fdr')


def select_risk(A, Cc, err, alpha, budget):
    """FDR: the collaborators' rule. FPR: max certified s.t. sum a e <= alpha sum e on Cal and mean cost <= B."""
    if RISK == 'fdr':
        return select(A, Cc, err, alpha, budget)
    A, Cc = np.atleast_2d(A), np.atleast_2d(Cc)
    rel = A.sum(1); risk = (A * err[None, :]).sum(1) - alpha * err.sum(); cost = Cc.mean(1)
    ok = (rel > 1e-9) & (risk <= 1e-9) & (cost <= budget + 1e-12)
    if not ok.any():
        return None
    idx = np.flatnonzero(ok)
    o = np.lexsort((idx, cost[idx], -rel[idx]))
    return int(idx[o[0]])


def ev(a, cost, err):
    m = evaluate(a, cost, err)
    m.update(fp=float((a * err).sum()), neg=int(err.sum()), fpr=float((a * err).sum() / err.sum()) if err.sum() else None)
    return m


def run_rep(args):
    g, d, seed, B, c = args
    rng = np.random.default_rng(seed)                 # same draws as run_two.run_rep up to the split
    n = d['n']; q = np.arange(n)
    sidx = rng.integers(0, d['ns'], n)
    valid = d['valid'][sidx, q]; Y = d['Y'][sidx, q]; U = d['U'][sidx, q]; S = d['S'][sidx, q]
    perm = rng.permutation(n)
    nf, nc = int(FRAC[0] * n), int(FRAC[1] * n)
    fit, cal, test = perm[:nf], perm[nf:nf + nc], perm[nf + nc:]
    brng = np.random.default_rng(seed + 424242)
    fv = fit[valid[fit]]
    err_cal = np.where(valid[cal], 1 - Y[cal], 1); err_test = np.where(valid[test], 1 - Y[test], 1)
    out = []

    # ---------------- AT-Frozen: threshold on the Generator's confidence, trained online on Fit, frozen
    cfg = [(a, e) for a in AT_ALPHA for e in AT_ETA if AT_GAMMA <= 1 - a + 1e-12]
    tau = at_fit(U[fv], 1 - Y[fv], np.array([x[0] for x in cfg]), np.array([x[1] for x in cfg]), AT_GAMMA,
                 int(brng.integers(1 << 30)))
    Av = ((U[cal][None, :] >= tau[:, None]) & valid[cal][None, :]).astype(float)
    At = ((U[test][None, :] >= tau[:, None]) & valid[test][None, :]).astype(float)
    for alpha in ALPHAS:
        j = select_risk(Av, np.zeros_like(Av), err_cal, alpha, np.inf)
        a = np.zeros(len(test)) if j is None else At[j]
        m = ev(a, np.zeros(len(test)), err_test); m.update(method='at', alpha=alpha); out.append(m)

    # ---------------- Weaver over the same three Verifiers (prior = isotonic-calibrated confidence)
    iso = iso_fit(U[fv], Y[fv]); phat = np.clip(iso(U), 0.01, 0.99)
    items = np.concatenate([fit, cal, test]); items = items[valid[items]]
    Sb = S[items]
    bins = np.where(np.isnan(Sb), -1, np.clip(np.searchsorted(EQ5, np.nan_to_num(Sb), side='right') - 1, 0, 4))
    qpost = weaver_binned_posterior(bins, phat[items], 5)
    post_all = np.full(n, -np.inf); post_all[items] = qpost
    sv_, st_ = post_all[cal], post_all[test]
    full = float(np.sum(c))
    uv = np.where(valid[cal], full, 0.); ut = np.where(valid[test], full, 0.)
    taus = list(np.unique(sv_[valid[cal]])) + [np.inf]
    rules = [dict(av=((sv_ >= tt) & valid[cal]).astype(float), cv=uv, at=((st_ >= tt) & valid[test]).astype(float), ct=ut)
             for tt in taus]
    Av, Cv, At, Ct = mix(rules, valid[cal], valid[test])
    for alpha in ALPHAS:
        j = select_risk(Av, Cv, err_cal, alpha, B)
        a = np.zeros(len(test)) if j is None else At[j]; cc = np.zeros(len(test)) if j is None else Ct[j]
        m = ev(a, cc, err_test); m.update(method='weaver', alpha=alpha); out.append(m)

    # ---------------- SSV-Frozen: weak = cheapest Verifier, strong = better Fit AUROC of the other two
    weak = 0
    strong = 1 if auroc(S[fv, 1], Y[fv]) >= auroc(S[fv, 2], Y[fv]) else 2
    order = brng.permutation(fv)
    rules = []
    for a_ in SSV_ALPHA:
        for b_ in SSV_BETA:
            run = SSVRunner(alpha=a_, beta=b_, seed=int(brng.integers(1 << 30)))
            for i in order:
                w = None if np.isnan(S[i, weak]) else S[i, weak]
                run.step(w, lambda i=i: bool((0.0 if np.isnan(S[i, strong]) else S[i, strong]) >= 0.5))
            tA, tR = run.tau_A, run.tau_R

            def apply(idx):
                a = np.zeros(len(idx)); cc = np.zeros(len(idx))
                for jj, i in enumerate(idx):
                    if not valid[i]:
                        continue
                    w = S[i, weak]; cc[jj] = c[weak]
                    if not np.isnan(w) and w > tA:
                        a[jj] = 1
                    elif not np.isnan(w) and w <= tR:
                        a[jj] = 0
                    else:
                        cc[jj] += c[strong]
                        a[jj] = float(not np.isnan(S[i, strong]) and S[i, strong] >= 0.5)
                return a, cc
            av, cv = apply(cal); at, ct = apply(test)
            rules.append(dict(av=av, cv=cv, at=at, ct=ct))
    Av, Cv, At, Ct = mix(rules, valid[cal], valid[test])
    for alpha in ALPHAS:
        j = select_risk(Av, Cv, err_cal, alpha, B)
        a = np.zeros(len(test)) if j is None else At[j]; cc = np.zeros(len(test)) if j is None else Ct[j]
        m = ev(a, cc, err_test); m.update(method='ssv', alpha=alpha); out.append(m)
    return dict(g=g, seed=seed, strong=strong, rows=out)


if __name__ == '__main__':
    ds, outp, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    data = load(ds)
    allC = np.concatenate([data[g]['C'][data[g]['valid']] for g in GENS])
    o = np.argsort(allC.mean(0))
    for g in GENS:
        data[g]['S'] = data[g]['S'][..., o]; data[g]['C'] = data[g]['C'][..., o]
    c = allC.mean(0)[o]; B = c[0] + c[1]
    print(ds, 'order', [TRIPLE[k] for k in o], 'costs', np.round(c, 4), 'B', round(B, 4), flush=True)
    t0 = time.time(); res = []
    for gi, g in enumerate(GENS):
        args = [(g, data[g], 9_000_000 + 100_000 * gi + r, B, c) for r in range(reps)]
        with Pool(workers) as p:
            res += p.map(run_rep, args)
        print(g, 'done', round(time.time() - t0, 1), 's', flush=True)
    json.dump(dict(RISK=RISK, ds=ds, order=[TRIPLE[k] for k in o], costs=c.tolist(), B=float(B), res=res), open(outp, 'w'))
