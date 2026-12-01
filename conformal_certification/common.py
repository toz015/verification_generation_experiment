"""Shared helpers: binned nested likelihood model, conformal selection, and the three baselines.
Extracted unchanged from the earlier GPQA comparison script (gpqa_compare.py, 2026-11-29); the baselines
follow src/vgx/offline_frozen.py, offline_multirisk.py and baselines.py on branch claude/project-thread-m8td13."""
import numpy as np

NBIN, NR = 5, 3

LAM_GRID = [np.inf, 32.0, 8.0, 2.0, 0.5]

WGRID = [round(0.1 * i, 1) for i in range(1, 11)]

AT_ALPHA = [0.01, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.90]

AT_ETA = [0.001, 0.003, 0.01, 0.03, 0.10]

AT_GAMMA = 0.10

SSV_ALPHA = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]

SSV_BETA = [0.05, 0.1, 0.2]

EQ5 = np.linspace(0, 1, 6)

def iso_fit(x, y):
    """Isotonic (PAV) regression of y on x; returns a step function (clipped outside the range)."""
    o = np.argsort(x, kind='mergesort'); xs, ys = x[o], y[o].astype(float)
    ux, inv = np.unique(xs, return_inverse=True)
    sw = np.bincount(inv, minlength=len(ux)).astype(float); sy = np.bincount(inv, weights=ys, minlength=len(ux))
    vals, wts, cnt = [], [], []
    for v, w in zip(sy / sw, sw):
        vals.append(v); wts.append(w); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w2 = wts[-2] + wts[-1]; v2 = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w2
            c2 = cnt[-2] + cnt[-1]; vals[-2:] = [v2]; wts[-2:] = [w2]; cnt[-2:] = [c2]
    fitted = np.repeat(vals, cnt)

    def f(z):
        idx = np.clip(np.searchsorted(ux, z, side='right') - 1, 0, len(ux) - 1)
        return fitted[idx]
    return f


def auroc(s, y):
    m = ~np.isnan(s); s, y = s[m], y[m]
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return 0.5
    from scipy.stats import rankdata
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def bh_select(s_cal, y_cal, s_test, alpha):
    null = np.sort(s_cal[y_cal == 0])
    cnt = len(null) - np.searchsorted(null, s_test, side='left')
    p = (1 + cnt) / (len(s_cal) + 1)
    m = len(s_test); ps = np.sort(p)
    ok = ps <= alpha * np.arange(1, m + 1) / m
    if not ok.any():
        return np.zeros(m, bool)
    k = np.max(np.where(ok)[0]) + 1
    return p <= alpha * k / m


def predict_t(s, Y, n_cal, alpha):
    o = np.argsort(-s); ss = s[o]; yy = Y[o]; n = len(s)
    cnt = np.searchsorted(-ss, -ss, side='right')
    Q0 = np.cumsum(1 - yy)[cnt - 1] / n
    ok = (1 + n_cal * Q0) / (n_cal + 1) <= alpha * cnt / n
    if not ok.any():
        return ss[0]
    return ss[np.max(np.where(ok)[0])]


def select(A, Cc, err, alpha, budget, simple=None):
    """Collaborators' Validation rule: max released s.t. sum a (e - alpha) <= 0, mean cost <= budget."""
    A, Cc = np.atleast_2d(A), np.atleast_2d(Cc)
    rel = A.sum(1); risk = (A * (err[None, :] - alpha)).sum(1); cost = Cc.mean(1)
    ok = (rel > 1e-9) & (risk <= 1e-9) & (cost <= budget + 1e-12)
    if not ok.any():
        return None
    simple = np.zeros(len(A)) if simple is None else np.asarray(simple, float)
    idx = np.flatnonzero(ok)
    o = np.lexsort((idx, simple[idx], cost[idx], -rel[idx]))
    return int(idx[o[0]])


class Binner:
    def __init__(self, S_fit, phat_fit, mode):
        self.mode = mode
        if mode == 'quantile':
            q = np.linspace(0, 1, NBIN + 1)[1:-1]
            self.cuts = [np.unique(np.nanquantile(S_fit[:, k], q)) for k in range(S_fit.shape[1])]
            self.nb = NBIN
        else:  # 'eq3' equal-width 3 bins (pipeline check)
            self.cuts = [np.array([1 / 3, 2 / 3])] * S_fit.shape[1]
            self.nb = 3
        self.cr = np.quantile(phat_fit, [1 / 3, 2 / 3])

    def bins(self, S, phat):
        B = np.full(S.shape, -1, int)
        for k in range(S.shape[1]):
            m = ~np.isnan(S[:, k])
            B[m, k] = np.searchsorted(self.cuts[k], S[m, k], side='right')
        return B, np.searchsorted(self.cr, phat, side='right')


def shrink(n, parent, lam):
    if np.isinf(lam):
        return np.broadcast_to(parent, n.shape).copy()
    return (n + lam * parent) / (n.sum(-1, keepdims=True) + lam)


def fit_tables(Y, r, V, lam, nb):
    """F1[y,r,v1]; F2[y,v1,r,v2]; F3[y,v1,v2,r,v3]. Back-off: drop r, then the older verifier, then marginal."""
    F1 = np.zeros((2, NR, nb)); F2 = np.zeros((2, nb, NR, nb)); F3 = np.zeros((2, nb, nb, NR, nb))
    for y in (0, 1):
        m = Y == y
        def base(k):
            mm = m & (V[:, k] >= 0)
            return (np.bincount(V[mm, k], minlength=nb) + 1.0) / (mm.sum() + nb)
        m1 = m & (V[:, 0] >= 0); m2 = m1 & (V[:, 1] >= 0); m3 = m2 & (V[:, 2] >= 0)
        n = np.zeros((NR, nb)); np.add.at(n, (r[m1], V[m1, 0]), 1)
        F1[y] = shrink(n, base(0)[None, :], lam)
        n = np.zeros((nb, nb)); np.add.at(n, (V[m2, 0], V[m2, 1]), 1)
        f2a = shrink(n, base(1)[None, :], lam)
        n = np.zeros((nb, NR, nb)); np.add.at(n, (V[m2, 0], r[m2], V[m2, 1]), 1)
        F2[y] = shrink(n, f2a[:, None, :], lam)
        n = np.zeros((nb, nb)); np.add.at(n, (V[m3, 1], V[m3, 2]), 1)
        f3a = shrink(n, base(2)[None, :], lam)
        n = np.zeros((nb, nb, nb)); np.add.at(n, (V[m3, 0], V[m3, 1], V[m3, 2]), 1)
        f3b = shrink(n, f3a[None, :, :], lam)
        n = np.zeros((nb, nb, NR, nb)); np.add.at(n, (V[m3, 0], V[m3, 1], r[m3], V[m3, 2]), 1)
        F3[y] = shrink(n, f3b[:, :, None, :], lam)
    return F1, F2, F3


def post(b, l1, l0):
    num = b * l1
    return num / (num + (1 - b) * l0)


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def perturb(ks, keys):
    return tuple(k * (1 + 1e-9 * kk) for k, kk in zip(ks, keys))


def uniform_alloc(n_valid, n_total, c, B, key, maxdepth=3):
    """Same-cost uniform allocation: layers in order, each to a random subset of valid tasks if the budget
    does not cover all of them. Returns the number of layers each valid task gets (0..3)."""
    left = B * n_total; depth = np.zeros(n_valid, int); order = np.argsort(key)
    for k in range(maxdepth):
        m = int(min(n_valid, np.floor(left / c[k] + 1e-9)))
        if m <= 0:
            break
        sel = order[:m]; sel = sel[depth[sel] == k]
        depth[sel] = k + 1; left -= c[k] * len(sel)
        if m < n_valid:
            break
    return depth


def score_at_depth(tm, depth):
    s = np.where(depth >= 3, tm['b3'], np.where(depth == 2, tm['b2'], np.where(depth == 1, tm['b1'], tm['b0'])))
    f = tm['fail']
    failed = ((depth >= 1) & f[:, 0]) | ((depth >= 2) & f[:, 1]) | ((depth >= 3) & f[:, 2])
    return np.where(failed, -1.0, s)


def at_fit(conf, errors, alpha, eta, gamma, seed):
    perm = np.random.default_rng(seed).permutation(len(conf))
    u = np.random.default_rng(10_000 + seed).random(len(conf))
    tau = np.full(len(alpha), 0.5)
    for t, j in enumerate(perm):
        pi = np.where(conf[j] < tau, 1.0, gamma)
        H = u[t] < pi
        e = errors[j]
        tau = tau + np.where(H, eta * (1 - pi - alpha) * e / pi, 0.0)
    return tau


def weaver_binned_posterior(bins, prior, k, iters=500):
    x = np.asarray(bins, int); n, m = x.shape
    onehot = np.stack([(x == b) for b in range(k)], -1).astype(float)
    ramp = np.linspace(1, 2, k)
    p1 = np.tile(ramp / ramp.sum(), (m, 1)); p0 = np.tile(ramp[::-1] / ramp.sum(), (m, 1))
    pi = np.clip(np.broadcast_to(np.asarray(prior, float), (n,)), 1e-3, 1 - 1e-3)
    for _ in range(iters):
        l1 = np.log(pi) + (onehot * np.log(p1)).sum((1, 2))
        l0 = np.log(1 - pi) + (onehot * np.log(p0)).sum((1, 2))
        q = 1 / (1 + np.exp(l0 - l1))
        new1 = (q[:, None, None] * onehot).sum(0) + 1e-2; new1 /= new1.sum(1, keepdims=True)
        new0 = ((1 - q)[:, None, None] * onehot).sum(0) + 1e-2; new0 /= new0.sum(1, keepdims=True)
        if np.allclose(new1, p1, atol=1e-8) and np.allclose(new0, p0, atol=1e-8):
            break
        p1, p0 = new1, new0
    return q


class SSVRunner:
    def __init__(self, alpha, beta=0.10, eta=0.1, eta_R=0.1, P_a_init=0.3, P_r_init=0.3, P_min=0.05, seed=0):
        self.alpha, self.beta, self.eta, self.eta_R = alpha, beta, eta, eta_R
        self.tau_A, self.tau_R = 1 - alpha, beta
        self.P_a_init, self.P_r_init, self.P_min = P_a_init, P_r_init, P_min
        self.t = 0; self.rng = np.random.default_rng(seed)

    def P_a(self, t):
        return max(self.P_min, self.P_a_init / np.sqrt(t + 1))

    def P_r(self, t):
        return max(self.P_min, self.P_r_init / np.sqrt(t + 1))

    def update(self, w, H):
        t = self.t; bad, good = (0 if H else 1), (1 if H else 0)
        if w > self.tau_A:
            g, gb = bad * (1 - self.alpha) / self.P_a(t), good * self.beta / self.P_a(t)
        elif w > self.tau_R:
            g, gb = bad * (-self.alpha), good * self.beta
        else:
            g, gb = bad * (-self.alpha) / self.P_r(t), good * (-(1 - self.beta)) / self.P_r(t)
        self.tau_A = max(self.tau_R + 0.05, min(1.0, self.tau_A + self.eta * g))
        self.tau_R = max(0.0, min(self.tau_A - 0.05, self.tau_R + self.eta_R * gb))

    def step(self, w, strong):
        self.t += 1
        if w is None:
            return strong(), True
        if w > self.tau_A:
            accept, queried = True, self.rng.random() < self.P_a(self.t)
        elif w > self.tau_R:
            H = strong(); self.update(w, H)
            return H, True
        else:
            accept, queried = False, self.rng.random() < self.P_r(self.t)
        if queried:
            self.update(w, strong())
        return accept, queried


def mix(rules, ev, et):
    """Costly rules mixed with release-all / abstain-all at weights WGRID (expected decisions)."""
    zv, zt = np.zeros(len(ev)), np.zeros(len(et))
    base = {'release': (ev.astype(float), et.astype(float)), 'abstain': (zv, zt)}
    Av, Cv, At, Ct = [], [], [], []
    for bv, bt in base.values():
        Av.append(bv); Cv.append(zv); At.append(bt); Ct.append(zt)
    for r in rules:
        for w in WGRID:
            for name, (bv, bt) in base.items():
                if w == 1.0 and name == 'abstain':
                    continue
                Av.append(w * r['av'] + (1 - w) * bv); Cv.append(w * r['cv'])
                At.append(w * r['at'] + (1 - w) * bt); Ct.append(w * r['ct'])
    return np.stack(Av), np.stack(Cv), np.stack(At), np.stack(Ct)


def evaluate(a, cost, e):
    rel = a.sum()
    return dict(rel=float(rel / len(a)), fdp=float((a * e).sum() / rel) if rel > 1e-9 else 0.0, cost=float(cost.mean()))
