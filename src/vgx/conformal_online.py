"""Online sequential verification (the draft's Algorithm 2) on the unified five-verifier setup, cache only.

Per replication: the offline run of Ours-VOI (vgx.conformal_unified) on Cal u Test gives the cutoff kappa_1, the
quantile scale Fhat of the pooled scores and the starting threshold t_1 (the offline certification threshold on that
scale). Then a stream of T tasks is processed one at a time: route with the current cutoff and the predicted
thresholds re-centred at Fhat^{-1}(t_r), certify iff Fhat(s_r) >= t_r, observe the label only when certified, and update
  t_{r+1} = t_r + gamma a_r (1 - Y_r - alpha),   kappa_{r+1} = max(0, kappa_r + eta (C_r - B)).
FDR only: the FPR update needs the label of every incorrect output, certified or not, which Algorithm 2 does not
observe.

Streams (tasks never come from Fit):
  stationary  T draws with replacement from the generator's Cal u Test outputs (the draft's stream);
  switch      the first T/2 from the generator, the rest from another generator's outputs on the same non-Fit
              questions (its confidence mapped by the first generator's Fit calibration): the routing model and the
              starting point no longer match the data;
  hard_late   the generator's Cal u Test outputs drawn with replacement, ordered by question difficulty (share of the
              three generators that are wrong), easy first.

  python -m vgx.conformal_online run OUT_DIR [--only gpqa:qwen3] [--reps 100] [--workers 7]
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import vgx.conformal_unified as U
import vgx.offline_multirisk as OM
from vgx.gpqa import fpr_routing as R

T = 2000
GAMMA = 0.05
ETA0 = 0.2
FRACS = (0.25, 1.0)
ALPHAS = (0.05, 0.1, 0.15, 0.2, 0.25)
ALPHAS_MATH = (0.02, 0.05, 0.1)
STREAMS = ('stationary', 'switch', 'hard_late')
OTHER = {'gptoss': 'qwen3', 'qwen3': 'sonnet55', 'sonnet55': 'gptoss'}


def stream_arrays(rows, items, prior_map):
    valid = np.array([bool(rows[i]['valid']) for i in items])
    y = np.array([int(rows[i]['outcome']) if rows[i]['valid'] else 0 for i in items])
    pr = np.array([float(prior_map(rows[i]['prior'])) if rows[i]['valid'] else 0.0 for i in items])
    S = np.array([[np.nan if rows[i]['signals'][v]['score'] is None else rows[i]['signals'][v]['score'] for v in U.V] for i in items], float)
    C = np.array([[rows[i]['signals'][v]['estimated_usd'] for v in U.V] for i in items], float)
    C[~valid] = 0.0
    return valid, y, pr, S, C


def run_rep(args):
    ds, gen, rep, data, groups, difficulty = args
    seed = U.SEED0+7+1000*U.DATASETS.index(ds)+100_000*U.GENS.index(gen)+rep
    rng = np.random.default_rng(seed)
    raw = data[gen]
    fit, cal, test = U.split(raw, groups, rng)
    rows, _ = OM.fold_rows(raw, list(fit), 'calibrated')
    fv = [i for i in fit if raw[i]['valid']]
    cmap = R.isotonic(np.array([raw[i]['prior'] for i in fv], float), np.array([raw[i]['outcome'] for i in fv], float))[0]
    P = U.Pool_(rows, raw, fit, cal, test)
    vs = U.VOIScorer(P, np.random.default_rng(seed+1))
    order = vs.order
    pool = P.idx
    alphas = ALPHAS_MATH if ds == 'math500' else ALPHAS
    # stream task lists: (generator, item index)
    draws = rng.choice(len(pool), T)
    streams = {'stationary': [(gen, int(pool[j])) for j in draws]}
    other = data[OTHER[gen]]
    h = T//2
    streams['switch'] = [(gen, int(pool[j])) for j in draws[:h]]+[(OTHER[gen], int(pool[j])) for j in rng.choice(len(pool), T-h)]
    d = np.array([difficulty[int(pool[j])] for j in draws])
    streams['hard_late'] = [(gen, int(pool[j])) for j in draws[np.argsort(d+1e-6*rng.random(T), kind='mergesort')]]
    arrays = {}
    for sname, lst in streams.items():
        parts = {}
        for g in {g for g, _ in lst}:
            items = [i for g_, i in lst if g_ == g]
            src = rows if g == gen else other
            pm = (lambda q: q) if g == gen else cmap
            parts[g] = stream_arrays(src, items, pm)
        # reassemble in stream order
        pos = {g: 0 for g in parts}
        cols = [[] for _ in range(5)]
        for g, _ in lst:
            for k in range(5):
                cols[k].append(parts[g][k][pos[g]])
            pos[g] += 1
        valid, y, pr, S, C = (np.array(c) for c in cols)
        tm = U.voi_path(vs.tabs, vs.binner, pr, S[:, order])
        arrays[sname] = (valid, y, C[:, order], tm)
    out = []
    for f in FRACS:
        budget = f*P.cref
        for alpha in alphas:
            sf = vs.fit_scores(budget)
            tvec = np.array([U.predict_t(sf[bi], P.yf[bi], P.ncal, alpha, 'fdr') for bi in vs.boot])
            cm = U.voi_breaks(vs.tm, vs.c, tvec)
            cm = np.where(P.valid[:, None], cm, 0.0)
            kap = U.choose_kappa(cm, vs.C, budget, len(pool))
            s_o, cost_o = U.voi_realize(vs.tm, cm, kap, vs.C)
            s_o = np.where(P.valid, s_o, U.FAIL)
            Rsel = U.bh_select(s_o[:P.ncal], P.y[:P.ncal], s_o[P.ncal:], alpha)
            s_star = float(s_o[P.ncal:][Rsel].min()) if Rsel.any() else np.inf
            ref = np.sort(s_o)
            Fhat = lambda x: np.searchsorted(ref, x, side='right')/len(ref)

            def Qhat(lev):
                if lev > 1:
                    return 1.0+(lev-1)
                return ref[max(0, int(np.ceil(lev*len(ref)))-1)] if lev > 0 else 0.0
            t1 = float(Fhat(s_star)) if np.isfinite(s_star) else 1.0+GAMMA
            dev = tvec-tvec.mean()
            allk = cm[cm > 0]
            kscale = kap if kap > 0 else (float(np.median(allk)) if len(allk) else 1.0)
            eta = ETA0*kscale/budget
            off = U.metrics(Rsel, P.y[P.ncal:], cost_o[P.ncal:], cost_o, budget)
            for sname, (valid, y, C, tm) in arrays.items():
                t, k_ = t1, float(kap)
                a_all = np.zeros(T, int); e_all = np.zeros(T, int); C_all = np.zeros(T)
                for i in range(T):
                    if not valid[i]:
                        k_ = max(0.0, k_+eta*(0.0-budget)); continue
                    row = {k: v[i:i+1] for k, v in tm.items()}
                    cmi = U.voi_breaks(row, vs.c, Qhat(t)+dev)
                    si, ci = U.voi_realize(row, cmi, k_, C[i:i+1])
                    si, ci = float(si[0]), float(ci[0])
                    a = int(si > U.FAIL and Fhat(si) >= t)
                    if a:
                        t = t+GAMMA*(1-y[i]-alpha)
                    k_ = max(0.0, k_+eta*(ci-budget))
                    a_all[i] = a; e_all[i] = int(a and y[i] == 0); C_all[i] = ci
                N = int(a_all.sum())
                half = T//2
                out.append(dict(stream=sname, budget=f'{f:g}', alpha=alpha, T=T, N=N, errs=int(e_all.sum()),
                                fdp=float(e_all.sum()/N) if N else 0.0, rel=float(N/T), cost_over_B=float(C_all.mean()/budget),
                                fdp_second_half=float(e_all[half:].sum()/max(1, a_all[half:].sum())),
                                rel_second_half=float(a_all[half:].mean()),
                                bound=float(alpha+((1-t1)/GAMMA+1)/N) if N else 1.0, t1=t1, t_end=float(t),
                                offline_fdp=off['fdp'], offline_rel=off['rel'], offline_cost_over_B=off['cost_pool']/budget,
                                run_fdp=np.round(np.cumsum(e_all)/np.maximum(1, np.cumsum(a_all)), 4)[99::100].tolist()))
    return {'ds': ds, 'gen': gen, 'rep': rep, 'seed': seed, 'rows': out}


def difficulty_of(data):
    """Share of the three generators that are wrong on each question (no answer = wrong)."""
    gens = list(data)
    n = len(data[gens[0]])
    ids = [r['item_id'] for r in data[gens[0]]]
    out = np.zeros(n)
    for g in gens:
        m = {r['item_id']: (int(r['outcome']) if r['valid'] else 0) for r in data[g]}
        out += np.array([1-m.get(i, 0) for i in ids])
    return out/len(gens)


def run(out_dir, only=None, reps=100, workers=7):
    OM.block_network()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for ds in U.DATASETS:
        data, groups = U.load(ds)
        ids0 = [r['item_id'] for r in data[U.GENS[0]]]
        for g in U.GENS:
            if [r['item_id'] for r in data[g]] != ids0:
                raise ValueError(f'{ds}: generators list questions in different orders')
        diff = difficulty_of(data)
        for gen in U.GENS:
            if only and not any(o in (ds, f'{ds}:{gen}') for o in only):
                continue
            t0 = time.time()
            with Pool(workers) as p:
                res = p.map(run_rep, [(ds, gen, r, data, groups, diff) for r in range(reps)], chunksize=1)
            (out_dir/f'{ds}_{gen}.json').write_text(json.dumps({'ds': ds, 'gen': gen, 'reps': reps, 'T': T, 'gamma': GAMMA,
                                                                'eta0': ETA0, 'git_head': OM.git_head(), 'res': res}))
            print(ds, gen, 'done', round(time.time()-t0, 1), 's', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('out')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--reps', type=int, default=100)
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args(argv)
    run(a.out, a.only, a.reps, a.workers)


if __name__ == '__main__':
    main()
