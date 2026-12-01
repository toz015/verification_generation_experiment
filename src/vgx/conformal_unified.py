"""Unified offline experiment: conformal certification on the offline multi-risk setup (cache only).

Every method is split into two steps.
  1. Score: within an average verification budget B per task, each method decides which verifiers to ask on each
     task of the pool (Cal u Test) and returns one score per task. The budget is met without labels, symmetrically
     over the pool, so calibration and test tasks stay exchangeable.
  2. Release: two rules on the same scores.
     A ("point"): the score threshold with the most Cal releases whose Cal point estimate meets the target.
     B ("conformal"): conformal p-values on Cal, Benjamini-Hochberg for FDR (Jin & Candes 2023), or the
       class-conditional rule p0 <= alpha for FPR. Finite-sample guarantee under exchangeability.

Scorers: Ours-Bellman (Bellman rule from offline_multirisk on the shortlisted order; release payoff set by the
label-free predicted threshold, cost price set to meet B), Ours-VOI (the draft's one-step value of information with
likelihood tables conditional on earlier verifier bins, generalised to five verifiers), Fixed-1 / Fixed-3 / All-5
(ask a fixed panel on a random share of tasks), Weaver (EM label model over all five), U-raw / U-cal (the generator's
confidence only). SSV is a decision rule without a score: rule A only, chosen on Cal like the other baselines.

Data and labels: vgx.baselines.load (five verifiers; no answer counts wrong). Splits: 30% Fit / 40% Cal / 30% Test at
random per replication (Quantum Katas: by merged kata group). Usage:
  python -m vgx.conformal_unified run OUT_DIR [--only gpqa:qwen3] [--reps 200] [--workers 7]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import vgx.baselines as B
import vgx.offline_frozen as O
import vgx.offline_multirisk as OM
from vgx.gpqa import fpr_routing as R
from vgx.gpqa.dependence_triples import all_orders, bin_of

DATASETS = ('gpqa', 'qkatas', 'math500')
GENS = ('gptoss', 'sonnet55', 'qwen3')
V = tuple(B.VERIFIERS)
ALL5 = tuple(B.VERIFIERS)
ABLATIONS = {
    'indep': {'voi_lam': float('inf'), 'methods': ['Ours-VOI']},
    'raw_prior': {'prior_mode': 'raw', 'methods': ['Ours-VOI', 'Ours-Bellman']},
    'v3': {'verifiers': ['mistral_small', 'gemini_flash', 'claude_haiku'], 'methods': ['Ours-VOI', 'Ours-Bellman', 'Fixed-1', 'Fixed-3']},
    'cal25': {'cal_keep': 0.25, 'methods': ['Ours-VOI', 'Ours-Bellman', 'Fixed-3']},
    'cal50': {'cal_keep': 0.5, 'methods': ['Ours-VOI', 'Ours-Bellman', 'Fixed-3']},
}
FRAC = (0.3, 0.4)
FRACS = (0.1, 0.25, 0.5, 0.75, 1.0)
ALPHAS = {'fdr': (0.02, 0.05, 0.1, 0.15, 0.2, 0.25), 'fpr': (0.05, 0.1, 0.15, 0.2, 0.25)}
ALPHAS_MATH_FDR = (0.01, 0.02, 0.05, 0.1)
ALPHA_PLAN = {'fdr': [0.005, 0.01, 0.02, 0.05, 0.1, 0.2], 'fpr': [0.025, 0.05, 0.1, 0.2, 0.3, 0.4]}
SSV_GRID = ([0.005, 0.01, 0.02, 0.05, 0.1, 0.2], [0.05, 0.1, 0.2])
NB, NR = 5, 3
LAM_GRID = (np.inf, 32.0, 8.0, 2.0, 0.5)
NBOOT = 50
MU_GRID = np.r_[0.0, np.logspace(-1, 7, 49)]
SEED0 = 20261201
FORCE_LAM = None
FAIL = -1.0


# ----------------------------------------------------------------------------- release rules

def bh_select(s_cal, y_cal, s_test, alpha):
    """Conformal p-values (Jin & Candes 2023) and BH at level alpha; True = certified."""
    null = np.sort(s_cal[y_cal == 0])
    cnt = len(null)-np.searchsorted(null, s_test, side='left')
    p = (1+cnt)/(len(s_cal)+1)
    m = len(s_test)
    ok = np.sort(p) <= alpha*np.arange(1, m+1)/m
    if not ok.any():
        return np.zeros(m, bool)
    k = np.max(np.flatnonzero(ok))+1
    return (p <= alpha*k/m) & (s_test > FAIL)


def fpr_select(s_cal, y_cal, s_test, alpha):
    """Class-conditional conformal rule: certify iff (1 + #{Cal wrong scoring >= s}) / (n0 + 1) <= alpha."""
    null = np.sort(s_cal[y_cal == 0])
    cnt = len(null)-np.searchsorted(null, s_test, side='left')
    return ((1+cnt)/(len(null)+1) <= alpha) & (s_test > FAIL)


def point_threshold(s_cal, y_cal, alpha, risk):
    """Rule A: the threshold with the most Cal releases whose Cal point estimate meets alpha; None = release nothing."""
    ok = s_cal > FAIL
    s, y = s_cal[ok], y_cal[ok]
    if not len(s):
        return None
    o = np.argsort(-s, kind='mergesort')
    s, e = s[o], 1-y[o]
    last = np.r_[s[1:] != s[:-1], True]          # release everything scoring >= s[i]; only at the end of a tie run
    k = np.arange(1, len(s)+1)
    E = np.cumsum(e)
    feas = (E-alpha*k <= 1e-12) if risk == 'fdr' else (E <= alpha*(1-y_cal).sum()+1e-12)
    feas &= last
    if not feas.any():
        return None
    return float(s[np.max(np.flatnonzero(feas))])


def certify(rule, risk, s_cal, y_cal, s_test, alpha):
    if rule == 'conformal':
        return bh_select(s_cal, y_cal, s_test, alpha) if risk == 'fdr' else fpr_select(s_cal, y_cal, s_test, alpha)
    t = point_threshold(s_cal, y_cal, alpha, risk)
    return np.zeros(len(s_test), bool) if t is None else (s_test >= t) & (s_test > FAIL)


def metrics(a, y, cost_test, cost_pool, B_usd):
    a = np.asarray(a, float)
    e = 1-y
    rel = a.sum()
    return {'rel': float(rel/len(a)), 'fdp': float((a*e).sum()/rel) if rel > 1e-12 else 0.0,
            'fpr': float((a*e).sum()/e.sum()) if e.sum() else None, 'n_rel': float(rel), 'n_wrong_rel': float((a*e).sum()),
            'n_wrong': int(e.sum()), 'cost_test': float(np.mean(cost_test)), 'cost_pool': float(np.mean(cost_pool)),
            'B': float(B_usd), 'zero': bool(rel < 1e-12)}


# ----------------------------------------------------------------------------- data and splits

def load(ds):
    data, _ = B.load(ds)
    groups = O.qk_groups() if ds == 'qkatas' else None
    return data, groups


def split(rows, groups, rng):
    n = len(rows)
    units = {}
    for i, r in enumerate(rows):
        units.setdefault(groups.get(r['item_id'], r['item_id']) if groups else i, []).append(i)
    keys = list(units)
    rng.shuffle(keys)
    fit, cal, test = [], [], []
    for k in keys:
        tgt = fit if len(fit) < FRAC[0]*n else cal if len(fit)+len(cal) < (FRAC[0]+FRAC[1])*n else test
        tgt.extend(units[k])
    return np.array(sorted(fit)), np.array(sorted(cal)), np.array(sorted(test))


class Pool_:
    """Per replication arrays on the pool (Cal then Test)."""

    def __init__(self, rows, raw_rows, fit, cal, test):
        self.rows, self.fit, self.cal, self.test = rows, fit, cal, test
        self.idx = np.r_[cal, test]
        self.ncal = len(cal)
        self.valid = np.array([bool(rows[i]['valid']) for i in self.idx])
        self.y = np.array([int(rows[i]['outcome']) if rows[i]['valid'] else 0 for i in self.idx])
        self.prior = np.array([rows[i]['prior'] if rows[i]['valid'] else 0.0 for i in self.idx], float)
        self.raw = np.array([raw_rows[i]['prior'] if raw_rows[i]['valid'] else 0.0 for i in self.idx], float)
        self.S = np.array([[np.nan if rows[i]['signals'][v]['score'] is None else rows[i]['signals'][v]['score'] for v in V]
                           for i in self.idx], float)
        self.C = np.array([[rows[i]['signals'][v]['estimated_usd'] for v in V] for i in self.idx], float)
        self.C[~self.valid] = 0.0
        fv = [i for i in fit if rows[i]['valid']]
        self.fv = np.array(fv)
        self.yf = np.array([int(rows[i]['outcome']) for i in fv])
        self.priorf = np.array([rows[i]['prior'] for i in fv], float)
        self.Sf = np.array([[np.nan if rows[i]['signals'][v]['score'] is None else rows[i]['signals'][v]['score'] for v in V]
                            for i in fv], float)
        self.cbar = np.array([np.mean([rows[i]['signals'][v]['estimated_usd'] for i in fv]) for v in V])
        self.cref = float(np.mean([sum(rows[i]['signals'][v]['estimated_usd'] for v in ALL5) for i in fv]))   # always the five-verifier reference
        cheap = np.argsort(self.cbar, kind='mergesort')[:2]
        self.ctwo = float(self.cbar[cheap].sum())

    def budgets(self):
        return [(f'{f:g}', f*self.cref) for f in FRACS]+[('two', self.ctwo)]


def random_share(P, full_cost, budget, rng):
    """Ask on a random subset of valid pool tasks so that the pool's average cost is at most the budget."""
    order = rng.permutation(np.flatnonzero(P.valid))
    cum = np.cumsum(full_cost[order])
    m = int(np.searchsorted(cum, budget*len(P.idx)+1e-15, side='right'))
    asked = np.zeros(len(P.idx), bool)
    asked[order[:m]] = True
    return asked


# ----------------------------------------------------------------------------- simple scorers

def bins_of(S):
    return np.where(np.isnan(S), -1, np.array([[bin_of(x, R.EDGES) if not np.isnan(x) else 0 for x in row] for row in S]))


def panel_posterior(P, lk, panel, prior):
    """Conditionally independent posterior after asking every member of the panel; a failed call scores FAIL."""
    b = np.clip(prior, 1e-6, 1-1e-6)
    lr = np.zeros(len(b))
    failed = np.zeros(len(b), bool)
    bins = bins_of(P.S)
    for j in panel:
        x = bins[:, j]
        failed |= x < 0
        p1, p0 = np.array(lk[V[j]]['p_bin_if_correct']), np.array(lk[V[j]]['p_bin_if_incorrect'])
        xx = np.where(x < 0, 0, x)
        lr += np.log(p1[xx])-np.log(p0[xx])
    s = 1/(1+np.exp(-(np.log(b)-np.log1p(-b)+lr)))
    return np.where(failed, FAIL, s)


def fit_panel_auroc(P, lk, panel):
    """In-sample Fit AUROC of the panel posterior (used only to pick Fixed-k panels)."""
    b = np.clip(P.priorf, 1e-6, 1-1e-6)
    lr = np.zeros(len(b))
    ok = np.ones(len(b), bool)
    bins = bins_of(P.Sf)
    for j in panel:
        x = bins[:, j]
        ok &= x >= 0
        p1, p0 = np.array(lk[V[j]]['p_bin_if_correct']), np.array(lk[V[j]]['p_bin_if_incorrect'])
        xx = np.where(x < 0, 0, x)
        lr += np.log(p1[xx])-np.log(p0[xx])
    s = (np.log(b)-np.log1p(-b)+lr)[ok]
    yy = P.yf[ok]
    return auroc(s, yy)


def auroc(s, y):
    from scipy.stats import rankdata
    n1, n0 = y.sum(), (1-y).sum()
    if n1 == 0 or n0 == 0:
        return 0.5
    r = rankdata(s)
    return float((r[y == 1].sum()-n1*(n1+1)/2)/(n1*n0))


class PanelScorer:
    """Fixed-k: the k-verifier panel with the best in-sample Fit AUROC of its posterior; All-5: every verifier.
    Each asked task gets every member; tasks left out by the budget keep the calibrated prior as their score."""

    def __init__(self, P, model, k, rng):
        from itertools import combinations
        self.P, self.lk, self.rng = P, model.fitted['likelihoods'], rng
        cands = [tuple(range(len(V)))] if k == len(V) else list(combinations(range(len(V)), k))
        self.panel = max(cands, key=lambda p: (fit_panel_auroc(P, self.lk, p), tuple(-x for x in p)))
        self.post = panel_posterior(P, self.lk, self.panel, P.prior)
        self.full = P.C[:, list(self.panel)].sum(1)
        self.keys = rng.random(len(P.idx))

    def score(self, budget, risk, alpha):
        P = self.P
        asked = random_share(P, self.full, budget, np.random.default_rng(int(self.keys[0]*1e9)))
        s = np.where(asked, self.post, P.prior)
        s = np.where(P.valid, s, FAIL)
        return s, np.where(asked, self.full, 0.0), {'panel': [V[j] for j in self.panel], 'share': float(asked[P.valid].mean())}


class WeaverScorer:
    """Weaver's EM label model over all five verifiers (binned), prior = calibrated confidence, fit without labels on
    Fit plus the asked pool tasks; tasks left out by the budget keep the prior."""

    def __init__(self, P, rng):
        self.P, self.rng = P, rng
        self.full = P.C.sum(1)
        self.key = int(rng.integers(1 << 30))
        self.cache = {}

    def score(self, budget, risk, alpha):
        P = self.P
        if budget in self.cache:
            return self.cache[budget]
        asked = random_share(P, self.full, budget, np.random.default_rng(self.key))
        s = P.prior.copy()
        if asked.any():
            bins = np.r_[bins_of(P.Sf), bins_of(P.S[asked])].tolist()
            pri = np.r_[P.priorf, P.prior[asked]].tolist()
            q, *_ = B.weaver_binned_posterior(bins, pri, len(R.EDGES)-1)
            s[asked] = np.asarray(q)[len(P.priorf):]
        s = np.where(P.valid, s, FAIL)
        out = (s, np.where(asked, self.full, 0.0), {'share': float(asked[P.valid].mean())})
        self.cache[budget] = out
        return out


# ----------------------------------------------------------------------------- Ours-VOI (draft, five verifiers)

class Binner:
    def __init__(self, S_fit, b_fit):
        q = np.linspace(0, 1, NB+1)[1:-1]
        self.cuts = [np.unique(np.nanquantile(S_fit[:, k], q)) for k in range(S_fit.shape[1])]
        self.cr = np.quantile(b_fit, [1/3, 2/3])

    def bins(self, S, b):
        out = np.full(S.shape, -1, int)
        for k in range(S.shape[1]):
            m = ~np.isnan(S[:, k])
            out[m, k] = np.searchsorted(self.cuts[k], S[m, k], side='right')
        return out, np.searchsorted(self.cr, b, side='right')


def shrink(n, parent, lam):
    if np.isinf(lam):
        return np.broadcast_to(parent, n.shape).copy()
    return (n+lam*parent)/(n.sum(-1, keepdims=True)+lam)


def fit_tables(Y, r, Vb, lam, L):
    """Layer k: P(v_k | y, v_{k-2}, v_{k-1}, confidence tercile), backing off to fewer conditions (the draft's three-layer
    tables, continued as an order-2 chain for layers 4 and 5)."""
    tabs = []
    for k in range(L):
        T = np.zeros((2,)+(NB,)*min(k, 2)+(NR, NB))
        for y in (0, 1):
            m = Y == y
            mk = m & (Vb[:, k] >= 0)
            base = (np.bincount(Vb[mk, k], minlength=NB)+1.0)/(mk.sum()+NB)
            obs = m & np.all(Vb[:, :k+1] >= 0, axis=1)
            if k == 0:
                n = np.zeros((NR, NB)); np.add.at(n, (r[obs], Vb[obs, 0]), 1)
                T[y] = shrink(n, base[None, :], lam)
            elif k == 1:
                n = np.zeros((NB, NB)); np.add.at(n, (Vb[obs, 0], Vb[obs, 1]), 1)
                fa = shrink(n, base[None, :], lam)
                n = np.zeros((NB, NR, NB)); np.add.at(n, (Vb[obs, 0], r[obs], Vb[obs, 1]), 1)
                T[y] = shrink(n, fa[:, None, :], lam)
            else:
                a, b = k-2, k-1
                n = np.zeros((NB, NB)); np.add.at(n, (Vb[obs, b], Vb[obs, k]), 1)
                fa = shrink(n, base[None, :], lam)
                n = np.zeros((NB, NB, NB)); np.add.at(n, (Vb[obs, a], Vb[obs, b], Vb[obs, k]), 1)
                fb = shrink(n, fa[None, :, :], lam)
                n = np.zeros((NB, NB, NR, NB)); np.add.at(n, (Vb[obs, a], Vb[obs, b], r[obs], Vb[obs, k]), 1)
                T[y] = shrink(n, fb[:, :, None, :], lam)
        tabs.append(T)
    return tabs


def voi_path(tabs, binner, b0, S):
    """Beliefs along the realized path, and for each layer the predictive bin mass and the posterior per bin."""
    L = len(tabs)
    b0 = np.clip(b0, 0.01, 0.99)
    Vb, r = binner.bins(S, b0)
    fail = Vb < 0
    Vz = np.where(fail, 0, Vb)
    n = len(b0)
    idx = np.arange(n)
    b = np.zeros((n, L+1)); b[:, 0] = b0
    M = np.zeros((n, L, NB)); Pst = np.zeros((n, L, NB))
    for k in range(L):
        T = tabs[k]
        f = T[:, r, :] if k == 0 else T[:, Vz[:, 0], r, :] if k == 1 else T[:, Vz[:, k-2], Vz[:, k-1], r, :]
        bp = b[:, k][:, None]
        M[:, k] = bp*f[1]+(1-bp)*f[0]
        Pst[:, k] = bp*f[1]/M[:, k]
        b[:, k+1] = Pst[idx, k, Vz[:, k]]
    return {'b': b, 'M': M, 'P': Pst, 'fail': fail}


def voi_breaks(tm, c, tvec):
    tv = np.asarray(tvec, float)
    G = lambda x: np.maximum(x[..., None]-tv, 0.0).mean(-1)
    E = (tm['M']*G(tm['P'])).sum(-1)-G(tm['b'][:, :-1])
    kk = np.maximum(E, 0)/c[None, :]
    failed_before = np.cumsum(tm['fail'], axis=1) > 0
    kk[:, 1:] = np.where(failed_before[:, :-1], 0.0, kk[:, 1:])
    return np.minimum.accumulate(kk, axis=1)            # layer k is asked iff kappa < this


def voi_realize(tm, cm, kap, C):
    asked = kap < cm
    depth = asked.sum(1)
    s = tm['b'][np.arange(len(depth)), depth]
    failed = (asked & tm['fail']).any(1)
    return np.where(failed, FAIL, s), (C*asked).sum(1)


def choose_kappa(cm, C, budget, n_total):
    cand = np.unique(np.r_[0.0, cm.ravel()])
    cost = lambda k: (C*(k < cm)).sum()/n_total
    if cost(cand[0]) <= budget+1e-15:
        return float(cand[0])
    lo, hi = 0, len(cand)-1
    while hi-lo > 1:
        mid = (lo+hi)//2
        if cost(cand[mid]) <= budget+1e-15:
            hi = mid
        else:
            lo = mid
    return float(cand[hi])


def predict_t(s, Y, n_cal, alpha, risk):
    """Threshold the conformal rule would pick if Fit were the calibration set (scaled to the Cal size)."""
    if risk == 'fpr':
        null = np.sort(s[Y == 0])[::-1]
        if not len(null):
            return float(np.min(s))
        n0 = max(1, int(round(n_cal*len(null)/len(s))))
        k = int(np.floor(alpha*(n0+1)+1e-9))-1
        if k < 0:
            return 1.0+1e-6
        m = int(np.floor(k/n0*len(null)))
        return float(np.min(s)) if m >= len(null) else float(null[m]+1e-9)
    o = np.argsort(-s); ss = s[o]; yy = Y[o]; n = len(s)
    cnt = np.searchsorted(-ss, -ss, side='right')
    Q0 = np.cumsum(1-yy)[cnt-1]/n
    ok = (1+n_cal*Q0)/(n_cal+1) <= alpha*cnt/n
    return float(ss[0]) if not ok.any() else float(ss[np.max(np.flatnonzero(ok))])


class VOIScorer:
    def __init__(self, P, rng):
        self.P = P
        self.order = np.argsort(P.cbar, kind='mergesort')            # cheap to expensive
        self.c = P.cbar[self.order]
        Sf, S = P.Sf[:, self.order], P.S[:, self.order]
        self.binner = Binner(Sf, np.clip(P.priorf, .01, .99))
        self.lam = self.choose_lam(Sf, rng) if FORCE_LAM is None else FORCE_LAM
        Vb, r = self.binner.bins(Sf, np.clip(P.priorf, .01, .99))
        self.tabs = fit_tables(P.yf, r, Vb, self.lam, len(V))
        self.tm = voi_path(self.tabs, self.binner, P.prior, S)
        self.C = P.C[:, self.order]
        self.tmf = self.crossfit(Sf, rng)
        self.boot = [np.random.default_rng(int(rng.integers(1 << 30))).integers(0, len(P.yf), len(P.yf)) for _ in range(NBOOT)]
        self.ukey = rng.random(len(P.yf))

    def build(self, Sf, tr, te):
        P = self.P
        Vb, r = self.binner.bins(Sf[tr], np.clip(P.priorf[tr], .01, .99))
        return voi_path(fit_tables(P.yf[tr], r, Vb, self.lam, len(V)), self.binner, P.priorf[te], Sf[te])

    def choose_lam(self, Sf, rng):
        P = self.P
        n = len(P.yf); perm = rng.permutation(n); h = n//2
        best, bl = None, np.inf
        for lam in LAM_GRID:
            self.lam = lam
            L_ = 0.0
            for tr, te in ((perm[:h], perm[h:]), (perm[h:], perm[:h])):
                tm = self.build(Sf, tr, te)
                ok = ~tm['fail'].any(1)
                p = np.clip(tm['b'][ok, -1], 1e-6, 1-1e-6); yy = P.yf[te][ok]
                L_ += -np.mean(yy*np.log(p)+(1-yy)*np.log(1-p))
            if L_ < bl-1e-12:
                best, bl = lam, L_
        return best

    def crossfit(self, Sf, rng, K=5):
        n = len(self.P.yf)
        fl = np.array_split(rng.permutation(n), K)
        parts, orders = [], []
        for i in range(K):
            te = fl[i]; tr = np.concatenate([fl[j] for j in range(K) if j != i])
            parts.append(self.build(Sf, tr, te)); orders.append(te)
        inv = np.argsort(np.concatenate(orders))
        return {k: np.concatenate([p[k] for p in parts], 0)[inv] for k in parts[0]}

    def fit_scores(self, budget):
        """Fit scores under the same-cost uniform allocation (layers in order to a random share), for predicting t."""
        n = len(self.P.yf)
        left = budget*n
        depth = np.zeros(n, int)
        order = np.argsort(self.ukey)
        for k in range(len(V)):
            m = int(min(n, np.floor(left/self.c[k]+1e-9)))
            if m <= 0:
                break
            sel = order[:m]; sel = sel[depth[sel] == k]
            depth[sel] = k+1; left -= self.c[k]*len(sel)
            if m < n:
                break
        s = self.tmf['b'][np.arange(n), depth]
        failed = np.array([self.tmf['fail'][i, :depth[i]].any() for i in range(n)])
        return np.where(failed, FAIL, s)

    def score(self, budget, risk, alpha):
        P = self.P
        sf = self.fit_scores(budget)
        tvec = [predict_t(sf[bi], P.yf[bi], P.ncal, alpha, risk) for bi in self.boot]
        cm = voi_breaks(self.tm, self.c, tvec)
        cm = np.where(P.valid[:, None], cm, 0.0)
        kap = choose_kappa(cm, self.C, budget, len(P.idx))
        s, cost = voi_realize(self.tm, cm, kap, self.C)
        s = np.where(P.valid, s, FAIL)
        return s, cost, {'kappa': kap, 't_mean': float(np.mean(tvec)), 'lam': float(self.lam) if np.isfinite(self.lam) else 'inf'}


# ----------------------------------------------------------------------------- Ours-Bellman (offline multi-risk)

class BellmanScorer:
    """Offline multi-risk machinery: conditionally independent likelihoods (5 bins), orders of up to three verifiers
    ranked by the label-free LP objective of the thin rule grid on the pool (as in ours_candidates), and the Bellman
    rule ('bellman', kappa, mu). kappa sets the release payoff at the predicted threshold t (kappa = t / (1 - t)): t is
    the mean of the thresholds the conformal rule would pick on bootstrap resamples of Fit, with cross-fitted Fit
    beliefs under the same-cost uniform allocation (the draft's prediction, applied to this model). mu, the price of a
    verifier call, is the smallest value whose pool cost meets the budget (grid, then bisection). Score = final belief."""

    def __init__(self, P, model, rows, fit, rng):
        self.P, self.m = P, model
        self.vc = OM.ValueCache(model)
        self.q = float(model.prior.mean())
        self.thin = list(OM.BASE_RULES)+[('bellman', k, u) for k in OM.KAPPAS[::3] for u in OM.MUS[::3]]
        self.orders = all_orders(V)
        self.best = {}
        fv = [i for i in fit if rows[i]['valid']]
        self.yf = np.array([int(rows[i]['outcome']) for i in fv])
        fl = np.array_split(rng.permutation(len(fv)), 5)
        if any(len(set(np.delete(self.yf, f_))) < 2 for f_ in fl):
            # a training complement with one class only (MATH, few wrong outputs): deal the wrong ones out round-robin
            per = np.r_[np.flatnonzero(self.yf == 0), np.flatnonzero(self.yf == 1)]
            per = np.r_[rng.permutation(per[:int((self.yf == 0).sum())]), rng.permutation(per[int((self.yf == 0).sum()):])]
            fl = [per[k::5] for k in range(5)]
        self.parts = [(R.Model(rows, [fv[j] for k_ in range(5) if k_ != i for j in fl[k_]], [fv[j] for j in fl[i]], {}, False), fl[i])
                      for i in range(5)]
        self.boot = [np.random.default_rng(int(rng.integers(1 << 30))).integers(0, len(fv), len(fv)) for _ in range(NBOOT)]
        self.ukey = rng.random(len(fv))
        self.cbar = dict(zip(V, P.cbar))

    def order_for(self, risk, budget):
        key = (risk, budget)
        if key not in self.best:
            rk = OM.Risk('selective_error' if risk == 'fdr' else 'fpr')
            aps = ALPHA_PLAN[risk]
            scored = []
            for order in self.orders:
                vals = [self.vc.get(order, r) for r in self.thin]
                sc = float(np.mean([OM.plan_objective(rk, rk.lp(vals, a, budget, self.q)) for a in aps]))
                scored.append((sc, order))
            scored.sort(key=lambda s: (-s[0], s[1]))
            self.best[key] = scored[0][1]
        return self.best[key]

    def run(self, order, kappa, mu):
        a, cost, asked, b = OM.run_rule(self.m, tuple(order), ('bellman', float(kappa), float(mu)))
        failed = np.zeros(len(b), bool)
        for k, v in enumerate(order):
            failed |= asked[:, k] & (self.m.bins[v] < 0)
        return np.where(failed | ~self.m.valid, FAIL, b), cost

    def fit_scores(self, order, budget):
        n = len(self.yf)
        bpath = np.zeros((n, len(order)+1)); fail = np.zeros((n, len(order)), bool)
        for m, te in self.parts:
            b = m.prior.copy(); bpath[te, 0] = b
            for k, v in enumerate(order):
                x = m.bins[v]; ok = x >= 0
                lk = m.fitted['likelihoods'][v]
                p1, p0 = np.array(lk['p_bin_if_correct']), np.array(lk['p_bin_if_incorrect'])
                xx = np.where(ok, x, 0)
                nb = b*p1[xx]/(b*p1[xx]+(1-b)*p0[xx])
                b = np.where(ok, nb, b)
                bpath[te, k+1] = b; fail[te, k] = ~ok
        c = np.array([self.cbar[v] for v in order])
        left, depth, o = budget*n, np.zeros(n, int), np.argsort(self.ukey)
        for k in range(len(order)):
            m_ = int(min(n, np.floor(left/c[k]+1e-9)))
            if m_ <= 0:
                break
            sel = o[:m_]; sel = sel[depth[sel] == k]
            depth[sel] = k+1; left -= c[k]*len(sel)
            if m_ < n:
                break
        s = bpath[np.arange(n), depth]
        failed = np.array([fail[i, :depth[i]].any() for i in range(n)])
        return np.where(failed, FAIL, s)

    def score(self, budget, risk, alpha):
        order = self.order_for(risk, budget)
        n = len(self.P.idx)
        sf = self.fit_scores(order, budget)
        t = float(np.clip(np.mean([predict_t(sf[bi], self.yf[bi], self.P.ncal, alpha, risk) for bi in self.boot]), 0.01, 0.999))
        kappa = t/(1-t)
        cost_of = lambda u: self.run(order, kappa, u)
        prev = None
        found = None
        for u in MU_GRID:
            s_, c_ = cost_of(u)
            if c_.sum()/n <= budget+1e-15:
                found = (u, s_, c_)
                break
            prev = u
        if found is None:
            return np.where(self.m.valid, self.m.prior, FAIL), np.zeros(n), {'order': list(order), 'kappa': kappa, 'mu': 'inf', 't': t}
        u, s, cost = found
        if prev is not None:
            lo, hi = prev, u
            for _ in range(12):
                mid = np.sqrt(lo*hi) if lo > 0 else hi/2
                s_, c_ = cost_of(mid)
                if c_.sum()/n <= budget+1e-15:
                    hi, s, cost = mid, s_, c_
                else:
                    lo = mid
            u = hi
        return s, cost, {'order': list(order), 'kappa': float(kappa), 'mu': float(u), 't': t}


# ----------------------------------------------------------------------------- SSV (rule A only)

def ssv_point(rows, fit, cal, test, P, budget, risk, alpha):
    rules = OM.ssv_rules(rows, fit, cal, test, *SSV_GRID)
    ev, et = P.valid[:P.ncal], P.valid[P.ncal:]
    mx = OM.mix_candidates(rules, ev, et)
    yc = P.y[:P.ncal]; ec = 1-yc
    Av, Cv, At, Ct = mx['Av'], mx['Cv'], mx['At'], mx['Ct']
    rel = Av.sum(1)
    risk_ok = ((Av*(ec-alpha)).sum(1) <= 1e-9) if risk == 'fdr' else ((Av*ec).sum(1) <= alpha*ec.sum()+1e-9)
    ok = (rel > 1e-9) & risk_ok & (Cv.mean(1) <= budget+1e-15)
    if not ok.any():
        return np.zeros(len(test)), np.zeros(len(test)), np.zeros(P.ncal)
    idx = np.flatnonzero(ok)
    j = int(idx[np.lexsort((idx, Cv.mean(1)[idx], -rel[idx]))[0]])
    return At[j], Ct[j], Cv[j]


# ----------------------------------------------------------------------------- one replication

SCORERS = ('Ours-Bellman', 'Ours-VOI', 'Fixed-1', 'Fixed-3', 'All-5', 'Weaver', 'U-cal', 'U-raw')


def split_rep(ds, gen, rep, raw_rows, groups):
    """The replication's split. A Fit set with fewer than two wrong (or right) valid outputs cannot fit the isotonic
    prior map (rare on MATH): the split is redrawn with a derived seed, and the number of redraws returned."""
    seed = SEED0+1000*DATASETS.index(ds)+100_000*GENS.index(gen)+rep
    resplits = 0
    while True:
        fit, cal, test = split(raw_rows, groups, np.random.default_rng(seed+10_000_000*resplits))
        yfit = [int(raw_rows[i]['outcome']) for i in fit if raw_rows[i]['valid']]
        if min(sum(yfit), len(yfit)-sum(yfit)) >= 2 or resplits >= 20:
            return fit, cal, test, resplits
        resplits += 1


def run_rep(args):
    ds, gen, rep, raw_rows, groups, methods = args[:6]
    abl = args[6] if len(args) > 6 else {}
    global V, FORCE_LAM
    V = tuple(abl.get('verifiers', ALL5)); B.VERIFIERS = list(V)
    FORCE_LAM = abl.get('voi_lam')
    seed = SEED0+1000*DATASETS.index(ds)+100_000*GENS.index(gen)+rep
    fit, cal, test, resplits = split_rep(ds, gen, rep, raw_rows, groups)
    if abl.get('cal_keep'):
        keep = np.random.default_rng(seed+77).permutation(len(cal))[:max(1, int(round(abl['cal_keep']*len(cal))))]
        cal = np.sort(cal[keep])
    rows, _ = OM.fold_rows(raw_rows, list(fit), abl.get('prior_mode', 'calibrated'))
    P = Pool_(rows, raw_rows, fit, cal, test)
    yc, yt = P.y[:P.ncal], P.y[P.ncal:]
    risks = ['fdr', 'fpr']
    alphas = {'fdr': ALPHAS_MATH_FDR if ds == 'math500' else ALPHAS['fdr'], 'fpr': ALPHAS['fpr']}
    t0 = time.perf_counter()
    model = R.Model(rows, list(fit), list(P.idx), {}, False)
    sc = {}
    if 'Ours-Bellman' in methods:
        sc['Ours-Bellman'] = BellmanScorer(P, model, rows, list(fit), np.random.default_rng(seed+11))
    if 'Ours-VOI' in methods:
        sc['Ours-VOI'] = VOIScorer(P, np.random.default_rng(seed+1))
    for name, k in (('Fixed-1', 1), ('Fixed-3', 3), ('All-5', 5)):
        if name in methods:
            sc[name] = PanelScorer(P, model, k, np.random.default_rng(seed+2+k))
    if 'Weaver' in methods:
        sc['Weaver'] = WeaverScorer(P, np.random.default_rng(seed+9))
    out = []
    info = {}
    for bname, budget in P.budgets():
        for risk in risks:
            for alpha in alphas[risk]:
                for name in methods:
                    tm = time.perf_counter()
                    if name == 'SSV':
                        at, ct, cv = ssv_point(rows, list(fit), list(cal), list(test), P, budget, risk, alpha)
                        m = metrics(at, yt, ct, np.r_[cv, ct], budget)
                        out.append(dict(method=name, rule='point', risk=risk, alpha=alpha, budget=bname, **m))
                        continue
                    if name in ('U-cal', 'U-raw'):
                        s = np.where(P.valid, P.prior if name == 'U-cal' else P.raw, FAIL); cost = np.zeros(len(s)); extra = {}
                    else:
                        s, cost, extra = sc[name].score(budget, risk, alpha)
                    info.setdefault(name, {})[f'{bname}|{risk}|{alpha}'] = extra
                    for rule in ('point', 'conformal'):
                        a = certify(rule, risk, s[:P.ncal], yc, s[P.ncal:], alpha)
                        m = metrics(a, yt, cost[P.ncal:], cost, budget)
                        out.append(dict(method=name, rule=rule, risk=risk, alpha=alpha, budget=bname,
                                        secs=time.perf_counter()-tm, **m))
    return {'ds': ds, 'gen': gen, 'rep': rep, 'seed': seed, 'n': [len(fit), len(cal), len(test)],
            'n_wrong_cal': int((1-yc).sum()), 'n_wrong_test': int((1-yt).sum()), 'cref': P.cref, 'ctwo': P.ctwo,
            'secs': time.perf_counter()-t0, 'resplits': resplits, 'rows': out, 'info': info}


def run(out_dir, only=None, reps=200, workers=7, methods=None, first=0, ablation=None):
    OM.block_network()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    abl = dict(ABLATIONS[ablation]) if ablation else {}
    methods = tuple(methods or abl.get('methods') or (*SCORERS, 'SSV'))
    for ds in DATASETS:
        data, groups = load(ds)
        for gen in GENS:
            if only and not any(o in (ds, f'{ds}:{gen}') for o in only):
                continue
            path = out_dir/f'{ds}_{gen}.json'
            t0 = time.time()
            args = [(ds, gen, r, data[gen], groups, methods, abl) for r in range(first, first+reps)]
            with Pool(workers) as p:
                res = p.map(run_rep, args, chunksize=1)
            path.write_text(json.dumps({'ds': ds, 'gen': gen, 'methods': list(methods), 'reps': reps,
                                        'budget_fractions': FRACS, 'alphas': ALPHAS, 'alphas_math_fdr': ALPHAS_MATH_FDR,
                                        'ablation': ablation, 'ablation_cfg': abl, 'git_head': OM.git_head(), 'res': res}))
            print(ds, gen, 'done', round(time.time()-t0, 1), 's', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run'])
    ap.add_argument('out')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--reps', type=int, default=200)
    ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--methods', nargs='*')
    ap.add_argument('--ablation', choices=sorted(ABLATIONS))
    a = ap.parse_args(argv)
    run(a.out, a.only, a.reps, a.workers, a.methods, a.first, a.ablation)


if __name__ == '__main__':
    main()
