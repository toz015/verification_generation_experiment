"""Our two procedures: offline (Algorithm 1) and online (Algorithm 2), on GPQA, Qiskit QuantumKatas and MATH-500.
Cached outputs and Verifier scores only, no model calls.

Usage:  RISK=fdr python run_ours.py {gpqa|qk} OUT.json REPS [WORKERS] [GAMMA]
        RISK=fpr python run_ours.py math     OUT.json REPS [WORKERS] [GAMMA]
Env:    VX_DATA    path to the reports/ directory (default: this repo's reports/)
        STREAM_T   online stream length (default 2000; 0 = one pass over the non-Fit questions)
"""
import os, sys, json, gzip, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (bh_select, predict_t, Binner, fit_tables, post, logloss, perturb, uniform_alloc,
                    score_at_depth, LAM_GRID, NR)

GENS = ['gptoss', 'sonnet55', 'qwen3']
TRIPLE = ['mistral_small', 'gemini_flash', 'claude_haiku']
ALPHAS = [0.05, 0.10, 0.15, 0.20, 0.25]
ROOT = os.environ.get('VX_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reports'))
PATHS = {'gpqa': (ROOT + '/gpqa_online_20261110/rows/{k}_{g}_s{s}.jsonl.gz', 10),
         'qk': (ROOT + '/quantum_katas_online_20261109/rows/{k}_{g}.jsonl.gz', 1)}
FRAC = (0.3, 0.4)          # Fit, Cal; rest Test
NBOOT = 50
ETA0 = 0.2
RISK = os.environ.get('RISK', 'fdr')
STREAM_T = int(os.environ.get('STREAM_T', '2000'))


MATH_ROOT = ROOT + '/math500_{k}'


def load_math():
    sig = json.load(open(MATH_ROOT.format(k='full_verification_20261021') + '/signals.json'))['rows']
    usd = json.load(open(MATH_ROOT.format(k='crossfit_20261021') + '/analysis.json'))['generators']
    data = {}
    for g in GENS:
        fc = {r['item_id']: r for r in json.load(open(MATH_ROOT.format(k=f'full_{g}_20261021') + '/frozen_candidates.json'))['rows']}
        gr = {r['item_id']: r for r in json.load(open(MATH_ROOT.format(k=f'full_{g}_20261021') + '/graded.json'))['rows']}
        sg = {r['item_id']: r for r in sig if r['generator'] == g}
        ids = sorted(i for i in fc if i in sg and fc[i].get('p_correct') is not None and gr[i].get('correct') is not None)
        n = len(ids)
        percall = np.array([1000.0 * usd[g]['usd']['verifiers_all_calls'][v] / len(sg) for v in TRIPLE])   # m$ per call
        S = np.array([[np.nan if sg[i]['signals'][v]['score'] is None else sg[i]['signals'][v]['score'] for v in TRIPLE] for i in ids])
        data[g] = dict(valid=np.ones((1, n), bool), Y=np.array([[int(gr[i]['correct']) for i in ids]]),
                       U=np.array([[fc[i]['p_correct'] for i in ids]], float), S=S[None], C=np.tile(percall, (1, n, 1)), n=n, ns=1)
    return data


def load(ds):
    if ds == 'math':
        return load_math()
    pat, ns = PATHS[ds]
    data = {}
    for g in GENS:
        per = []
        for s in range(ns):
            lab = {json.loads(l)['task_id']: json.loads(l) for l in gzip.open(pat.format(k='labels', g=g, s=s), 'rt')}
            rows = {json.loads(l)['task_id']: json.loads(l) for l in gzip.open(pat.format(k='learner', g=g, s=s), 'rt')}
            per.append((lab, rows))
        tids = sorted(per[0][1]); n = len(tids)
        valid = np.zeros((ns, n), bool); Y = np.zeros((ns, n), int); U = np.zeros((ns, n))
        S = np.full((ns, n, 3), np.nan); C = np.zeros((ns, n, 3))
        for s, (lab, rows) in enumerate(per):
            for q, t in enumerate(tids):
                r = rows[t]; o = lab[t]['outcome']
                ok = bool(r['has_code']) and r['raw_r'] is not None and o is not None
                valid[s, q] = ok; Y[s, q] = int(o or 0) if ok else 0
                U[s, q] = r['raw_r'] if r['raw_r'] is not None else 0.0
                for j, v in enumerate(TRIPLE):
                    sc = r['signals'][v]['score']
                    S[s, q, j] = np.nan if sc is None else sc
                    C[s, q, j] = 1000.0 * r['signals'][v]['estimated_usd']      # m$
        data[g] = dict(valid=valid, Y=Y, U=U, S=S, C=C, n=n, ns=ns)
    return data


# ---------------------------------------------------------------- model with b0 = clip(U)
def prior(U):
    return np.clip(U, 0.01, 0.99)


def apply_model(tabs, binner, U, S):
    F1, F2, F3 = tabs
    b0 = prior(U)
    V, r = binner.bins(S, b0)
    fail = V < 0; Vz = np.where(fail, 0, V)
    n = len(U); idx = np.arange(n)
    f1 = F1[:, r, :]
    b1a = post(b0[:, None], f1[1], f1[0]); M1 = b0[:, None] * f1[1] + (1 - b0[:, None]) * f1[0]
    f2 = F2[:, :, r, :].transpose(0, 2, 1, 3)
    b2a = post(b1a[:, :, None], f2[1], f2[0]); M2 = b1a[:, :, None] * f2[1] + (1 - b1a[:, :, None]) * f2[0]
    f3 = F3[:, :, :, r, :].transpose(0, 3, 1, 2, 4)
    b3a = post(b2a[..., None], f3[1], f3[0]); M3 = b2a[..., None] * f3[1] + (1 - b2a[..., None]) * f3[0]
    v1, v2, v3 = Vz[:, 0], Vz[:, 1], Vz[:, 2]
    return dict(b0=b0, b1=b1a[idx, v1], b2=b2a[idx, v1, v2], b3=b3a[idx, v1, v2, v3], v1=v1, v2=v2,
                b1a=b1a, b2a=b2a, b3a=b3a, M1=M1, M2=M2, M3=M3, fail=fail)


def build(Y, U, S, tr, te, lam, binner):
    V, r = binner.bins(S[tr], prior(U[tr]))
    return apply_model(fit_tables(Y[tr], r, V, lam, binner.nb), binner, U[te], S[te])


def crossfit(Y, U, S, lam, binner, rng, K=5):
    n = len(Y); fl = np.array_split(rng.permutation(n), K)
    parts, orders = [], []
    for i in range(K):
        te = fl[i]; tr = np.concatenate([fl[j] for j in range(K) if j != i])
        parts.append(build(Y, U, S, tr, te, lam, binner)); orders.append(te)
    inv = np.argsort(np.concatenate(orders))
    return {k: np.concatenate([p[k] for p in parts], 0)[inv] for k in parts[0]}


def choose_lam(Y, U, S, binner, rng):
    n = len(Y); perm = rng.permutation(n); h = n // 2
    best, bl = None, np.inf
    for lam in LAM_GRID:
        L = 0.0
        for tr, te in [(perm[:h], perm[h:]), (perm[h:], perm[:h])]:
            tm = build(Y, U, S, tr, te, lam, binner); ok = ~tm['fail'].any(1)
            L += logloss(tm['b3'][ok], Y[te][ok])
        if L < bl - 1e-12:
            best, bl = lam, L
    return best


# ---------------------------------------------------------------- one-step VOI routing
def Gfun(t, tvec):
    if tvec is None:
        return lambda b: np.maximum(b - t, 0.0)
    tv = np.asarray(tvec, float)
    return lambda b: np.maximum(b[..., None] - tv, 0.0).mean(-1)


def breakpoints(tm, c, t=None, tvec=None, rows=None):
    """Myopic breakpoints: layer k+1 is queried iff kappa < VOI_k / d_{k+1} (and layers 1..k were)."""
    G = Gfun(t, tvec)
    sl = slice(None) if rows is None else rows
    b0, b1a, b2a, b3a = tm['b0'][sl], tm['b1a'][sl], tm['b2a'][sl], tm['b3a'][sl]
    M1, M2, M3 = tm['M1'][sl], tm['M2'][sl], tm['M3'][sl]
    v1, v2, f = tm['v1'][sl], tm['v2'][sl], tm['fail'][sl]
    n = len(b0); idx = np.arange(n)
    E0 = (M1 * G(b1a)).sum(-1) - G(b0)
    E1 = (M2[idx, v1] * G(b2a[idx, v1])).sum(-1) - G(b1a[idx, v1])
    E2 = (M3[idx, v1, v2] * G(b3a[idx, v1, v2])).sum(-1) - G(b2a[idx, v1, v2])
    k0 = np.maximum(E0, 0) / c[0]; k1 = np.maximum(E1, 0) / c[1]; k2 = np.maximum(E2, 0) / c[2]
    k1 = np.where(f[:, 0], 0.0, k1); k2 = np.where(f[:, 0] | f[:, 1], 0.0, k2)
    return k0, k1, k2


def realize(tm, ks, kap, c, rows=None):
    sl = slice(None) if rows is None else rows
    k0, k1, k2 = ks
    r0 = kap < k0; r1 = r0 & (kap < k1); r2 = r1 & (kap < k2)
    s = np.where(r2, tm['b3'][sl], np.where(r1, tm['b2'][sl], np.where(r0, tm['b1'][sl], tm['b0'][sl])))
    f = tm['fail'][sl]
    failed = (r0 & f[:, 0]) | (r1 & f[:, 1]) | (r2 & f[:, 2])
    return np.where(failed, -1.0, s), c[0] * r0 + c[1] * r1 + c[2] * r2


def choose_kappa(ks, c, B, n_total):
    k0, k1, k2 = ks
    cand = np.unique(np.concatenate([[0.0], k0, k1, k2]))
    def mc(k):
        r0 = k < k0; r1 = r0 & (k < k1); r2 = r1 & (k < k2)
        return (c[0] * r0 + c[1] * r1 + c[2] * r2).sum() / n_total
    if mc(cand[0]) <= B + 1e-12:
        return cand[0]
    lo, hi = 0, len(cand) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mc(cand[mid]) <= B + 1e-12:
            hi = mid
        else:
            lo = mid
    return cand[hi]


# ---------------------------------------------------------------- FPR helpers
def predict_t_fpr(s, Y, n_cal, alpha):
    """Predicted FPR threshold: the class-conditional conformal rule certifies s_j iff
    1 + #{Cal incorrect with score >= s_j} <= alpha (n0 + 1); n0 is predicted from the Fit error rate."""
    null = np.sort(s[Y == 0])[::-1]
    if len(null) == 0:
        return float(np.min(s))
    n0 = max(1, int(round(n_cal * len(null) / len(s))))
    k = int(np.floor(alpha * (n0 + 1) + 1e-9)) - 1          # calibration errors allowed at or above the threshold
    if k < 0:
        return 1.0 + 1e-6
    m = int(np.floor(k / n0 * len(null)))                    # Fit errors allowed at or above
    if m >= len(null):
        return float(np.min(s))
    return float(null[m] + 1e-9)


def fpr_select(s_cal, y_cal, s_test, alpha):
    null = np.sort(s_cal[y_cal == 0])
    cnt = len(null) - np.searchsorted(null, s_test, side='left')
    return (1 + cnt) / (len(null) + 1) <= alpha


# ---------------------------------------------------------------- one replication
def run_rep(args):
    g, d, seed, B, c, gamma = args
    rng = np.random.default_rng(seed)
    n = d['n']; q = np.arange(n)
    sidx = rng.integers(0, d['ns'], n)
    valid = d['valid'][sidx, q]; Y = d['Y'][sidx, q]; U = d['U'][sidx, q]; S = d['S'][sidx, q]
    perm = rng.permutation(n)
    nf, nc = int(FRAC[0] * n), int(FRAC[1] * n)
    fit, cal, test = perm[:nf], perm[nf:nf + nc], perm[nf + nc:]
    pool = np.concatenate([cal, test]); ncal = len(cal); npool = len(pool)
    keys = rng.random((3, n)); ukey = rng.random(n)
    fv = fit[valid[fit]]; pv = pool[valid[pool]]; isval = valid[pool]
    Yc = np.where(valid[cal], Y[cal], 0); err_test = np.where(valid[test], 1 - Y[test], 1)
    binner = Binner(S[fv], prior(U[fv]), 'quantile')
    lam = choose_lam(Y[fv], U[fv], S[fv], binner, rng)
    Vb, rb = binner.bins(S[fv], prior(U[fv]))
    tabs = fit_tables(Y[fv], rb, Vb, lam, binner.nb)
    tmp = apply_model(tabs, binner, U[pv], S[pv])             # rows of tmp follow pv
    # online stream
    if STREAM_T > 0:      # draw T tasks with replacement from the non-Fit questions (every generator sample)
        qs = rng.choice(pool, STREAM_T); ss = rng.integers(0, d['ns'], STREAM_T)
    else:                 # one pass over the non-Fit questions, same samples as the offline run
        qs = pool.copy(); ss = sidx[pool]
        o_ = rng.permutation(len(qs)); qs, ss = qs[o_], ss[o_]
    st_valid = d['valid'][ss, qs]; st_Y = d['Y'][ss, qs]
    st_rows = np.cumsum(st_valid) - 1
    tms = apply_model(tabs, binner, d['U'][ss, qs][st_valid], d['S'][ss, qs][st_valid])
    st_keys = rng.random((3, len(qs)))
    tmf = crossfit(Y[fv], U[fv], S[fv], lam, binner, rng)
    Yf = Y[fv]
    loc = {i: j for j, i in enumerate(pv)}
    depth_f = uniform_alloc(len(fv), len(fit), c, B, ukey[fv])
    s_init = score_at_depth(tmf, depth_f)
    out = []
    for alpha in ALPHAS:
        # ------------------------- offline (Algorithm 1)
        brng = np.random.default_rng(seed + 17)
        pt = predict_t if RISK == 'fdr' else predict_t_fpr
        tvec = [pt(s_init[bi], Yf[bi], ncal, alpha)
                for bi in (brng.integers(0, len(s_init), len(s_init)) for _ in range(NBOOT))]
        ks = perturb(breakpoints(tmp, c, tvec=tvec), keys[:, pv])
        kap = choose_kappa(ks, c, B, npool)
        sv, cv = realize(tmp, ks, kap, c)
        s_o = np.full(npool, -1.0); cost_o = np.zeros(npool)
        rows = np.array([loc.get(i, -1) for i in pool]); m = rows >= 0
        s_o[m] = sv[rows[m]]; cost_o[m] = cv[rows[m]]
        if RISK == 'fdr':
            R = bh_select(s_o[:ncal], Yc, s_o[ncal:], alpha) & isval[ncal:]
        else:
            R = fpr_select(s_o[:ncal], Yc, s_o[ncal:], alpha) & isval[ncal:]
        nr = R.sum()
        s_star = float(s_o[ncal:][R].min()) if nr else np.inf     # offline certification threshold (score scale)
        out.append(dict(method='offline', alpha=alpha, fdp=float((R * err_test).sum() / nr) if nr else 0.0,
                        rel=float(nr / len(test)), cost=float(cost_o[ncal:].mean()), pcost=float(cost_o.mean()),
                        B=float(B), kappa=float(kap), fp=int((R * err_test).sum()), neg=int(err_test.sum()),
                        fpr=float((R * err_test).sum() / err_test.sum()) if err_test.sum() else None))
        # ------------------------- online (Algorithm 2)
        # warm start = the offline solution: cutoff kappa_hat, conformal threshold s_star; the threshold moves on
        # the quantile scale of the initial batch's scores (Cal u Test, unlabeled): certify iff Fhat(s) >= t
        kap_o = float(kap)
        ref = np.sort(s_o)
        Fhat = lambda x: np.searchsorted(ref, x, side='right') / len(ref)
        def Qhat(lev):
            if lev > 1:
                return 1.0 + (lev - 1)                      # above every attainable score
            return ref[max(0, int(np.ceil(lev * len(ref))) - 1)] if lev > 0 else 0.0
        # empty offline selection -> threshold above every score (no certification, hence no feedback)
        t = float(Fhat(s_star)) if np.isfinite(s_star) else 1.0 + gamma
        t1 = t
        dev = np.asarray(tvec) - np.mean(tvec)            # spread of the predicted thresholds, re-centred at Qhat(t)
        allk = np.concatenate([x[x > 0] for x in ks])
        kscale = kap_o if kap_o > 0 else (np.median(allk) if len(allk) else 1.0)
        eta = ETA0 * kscale / B
        a_all, e_all, C_all, ts = [], [], [], []
        for i in range(len(qs)):
            ts.append(t)
            if not st_valid[i]:
                a_all.append(0); e_all.append(0); C_all.append(0.0)
                kap_o = max(0.0, kap_o + eta * (0.0 - B)); continue
            j = np.array([st_rows[i]])
            kk = breakpoints(tms, c, tvec=Qhat(t) + dev, rows=j)
            kk = tuple(x * (1 + 1e-9 * st_keys[k, i]) for k, x in enumerate(kk))
            si, Ci = realize(tms, kk, kap_o, c, rows=j)
            si, Ci = float(si[0]), float(Ci[0])
            a = int(si >= 0 and Fhat(si) >= t)
            if RISK == 'fdr':
                if a:
                    t = t + gamma * (1 - st_Y[i] - alpha)
            elif st_Y[i] == 0:                                 # FPR: every incorrect output moves the threshold
                t = t + gamma * (a - alpha)
            kap_o = max(0.0, kap_o + eta * (Ci - B))
            a_all.append(a); e_all.append(int(a and st_Y[i] == 0)); C_all.append(Ci)
        a_all, e_all, C_all = np.array(a_all), np.array(e_all), np.array(C_all)
        N = a_all.sum(); negs = int((st_Y[st_valid] == 0).sum()) + int((~st_valid).sum())
        out.append(dict(method='online', alpha=alpha, fp=int(e_all.sum()), neg=negs,
                        fpr=float(e_all.sum() / negs) if negs else None,
                        fpr_bound=float(alpha + (max(t1, 1 + gamma * (1 - alpha)) - t1) / gamma / negs) if negs else None, fdp=float(e_all.sum() / N) if N else 0.0,
                        rel=float(N / len(qs)), cost=float(C_all.mean()), B=float(B), t1=t1, T=int(len(qs)), tend=float(t),
                        tmax=float(max(ts)), N=int(N), errs=int(e_all.sum()),
                        bound=float(alpha + ((1 - t1) / gamma + 1) / N) if N else 1.0,
                        run_fdp=(np.cumsum(e_all) / np.maximum(1, np.cumsum(a_all))).round(4).tolist(),
                        run_cost=(np.cumsum(C_all) / np.arange(1, len(C_all) + 1)).round(4).tolist()))
    return dict(g=g, seed=seed, lam=float(lam) if np.isfinite(lam) else 'inf', rows=out)


if __name__ == '__main__':
    ds, outp, reps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    gamma = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
    data = load(ds)
    allC = np.concatenate([data[g]['C'][data[g]['valid']] for g in GENS])
    o = np.argsort(allC.mean(0))                      # verifiers from cheap to expensive
    for g in GENS:
        data[g]['S'] = data[g]['S'][..., o]; data[g]['C'] = data[g]['C'][..., o]
    c = allC.mean(0)[o]
    print('order:', [TRIPLE[k] for k in o])
    B = c[0] + c[1]
    print(ds, 'costs (m$):', np.round(c, 4), 'B =', round(B, 4), 'gamma', gamma, flush=True)
    t0 = time.time(); res = []
    for gi, g in enumerate(GENS):
        args = [(g, data[g], 9_000_000 + 100_000 * gi + r, B, c, gamma) for r in range(reps)]
        with Pool(workers) as p:
            res += p.map(run_rep, args)
        print(g, 'done', round(time.time() - t0, 1), 's', flush=True)
    json.dump(dict(RISK=RISK, STREAM_T=STREAM_T, ds=ds, order=[TRIPLE[k] for k in o], costs=c.tolist(), B=float(B), gamma=gamma, res=res), open(outp, 'w'))
